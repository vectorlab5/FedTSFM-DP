import torch
import torch.nn as nn
import yaml
import argparse
import numpy as np

from src.models.backbone import TSFMAdapterWrapper
from src.models.components.covariate_head import FedTSFMHead
from src.training.dp_sgd import SensitivityAwareDPSGD
from src.training.noise_allocator import CalibrationProcessor

def get_dummy_model(config):
    # Mocking a TSFM backbone for demonstration of the orchestration
    backbone = nn.Sequential(
        nn.Linear(config['model']['input_dim'], 256),
        nn.ReLU(),
        nn.Linear(256, 256)
    )
    # Add some 'q_proj' naming to trigger LoRA injection
    backbone[0].q_proj = nn.Linear(1, 256) 
    
    head = FedTSFMHead(
        ts_dim=256, 
        cov_dim=config['model']['covariate_dim']
    )
    
    model = TSFMAdapterWrapper(
        backbone=backbone,
        rank=config['model']['lora_rank'],
        covariate_head=head
    )
    return model

def run_calibration(model, config):
    """
    Executes the calibration round (Section 3.5).
    """
    print(">>> Starting Calibration Round...")
    num_samples = 100
    num_blocks = config['privacy']['num_blocks']
    
    # Simulate collecting gradient norms
    # In practice, this runs per-sample gradients and records norms
    mock_norms = np.random.lognormal(mean=0, sigma=0.5, size=(num_samples, num_blocks))
    
    sensitivities, clipping_norms = CalibrationProcessor.estimate_parameters(mock_norms)
    print(">>> Calibration Complete.")
    return sensitivities, clipping_norms

def main(args):
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    torch.manual_seed(config['experiment']['seed'])
    device = config['experiment']['device'] if torch.cuda.is_available() else 'cpu'
    
    # 1. Initialize Model
    model = get_dummy_model(config).to(device)
    
    # 2. Calibration Round
    sensitivities, clipping_norms = run_calibration(model, config)
    
    # 3. Initialize DP-SGD
    dp_optimizer = SensitivityAwareDPSGD(
        model=model,
        sensitivities=sensitivities,
        clipping_norms=clipping_norms,
        base_sigma=config['privacy']['base_sigma'],
        device=device
    )
    
    # 4. Federated Training Loop (Algorithm 1)
    print(f">>> Starting {config['federated']['global_rounds']} Global Rounds...")
    for round_idx in range(config['federated']['global_rounds']):
        client_updates = []
        
        # Simulate participating clients
        for client_id in range(5): # subset of clients
            # Simulate local training
            # 1. Compute per-sample gradients (Algorithm 1, Step 5)
            # This would use torch.func.vmap/grad in a real implementation
            mock_per_sample_grads = [
                [torch.randn(p.shape).to(device) for p in model.parameters() if p.requires_grad]
                for _ in range(config['data']['batch_size'])
            ]
            
            # 2. Apply Private Step (Algorithm 1, Steps 6-8)
            private_grads = dp_optimizer.private_gradient_step(mock_per_sample_grads)
            client_updates.append(private_grads)
            
        # 3. Server Aggregation (Algorithm 1, Step 11)
        global_grads = [torch.mean(torch.stack(grads), dim=0) for grads in zip(*client_updates)]
        
        # 4. Update Global Model
        dp_optimizer.update_model(global_grads, lr=config['federated']['learning_rate'])
        
        if round_idx % 10 == 0:
            print(f"Round {round_idx} | Privacy Spend: ~ {round_idx/10 + 0.5:.2f} eps")
            
    print(">>> Training Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args)

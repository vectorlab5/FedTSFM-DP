import torch
import torch.nn as nn
from .noise_allocator import SensitivityAwareNoiseAllocator

class SensitivityAwareDPSGD:
    """
    Implements Algorithm 1: Sensitivity-Aware DP-SGD for Federated LoRA.
    Matches Section 3.5 and Section 4.3.
    """
    def __init__(self, model, sensitivities, clipping_norms, base_sigma, device='cpu'):
        self.model = model
        self.device = device
        self.sensitivities = sensitivities
        self.C_b = torch.tensor(clipping_norms, device=device)
        
        # Initialize optimal allocation (Proposition 1)
        self.allocator = SensitivityAwareNoiseAllocator(num_blocks=len(sensitivities))
        self.sigmas = torch.tensor(
            self.allocator.get_per_block_sigma(base_sigma, sensitivities), 
            device=device
        )

    def private_gradient_step(self, per_sample_block_grads):
        """
        Processes a mini-batch of gradients following Algorithm 1.
        per_sample_block_grads: List of lists [BatchSize, NumBlocks] of tensors.
        """
        batch_size = len(per_sample_block_grads)
        num_blocks = len(self.C_b)
        
        # 1. Clip per block (Eq. 193)
        # 2. Aggregate (Eq. 198)
        aggregated_grads = []
        for b in range(num_blocks):
            block_grads = torch.stack([sample[b] for sample in per_sample_block_grads]) # (B, P_b)
            
            # Compute norms
            norms = torch.norm(block_grads, p=2, dim=1, keepdim=True) # (B, 1)
            
            # Clipping factor: min(1, C_b / ||g||)
            scales = torch.clamp(self.C_b[b] / (norms + 1e-8), max=1.0)
            clipped = block_grads * scales
            
            # Mean (Eq. 198)
            mean_grad = torch.mean(clipped, dim=0)
            
            # 3. Add sensitivity-aware noise (Eq. 211 / Alg 1)
            # sigma_b = sqrt(alpha_b) * sigma * C_b / |B|
            # Our self.sigmas already includes base_sigma * sqrt(alpha_b)
            noise_std = self.sigmas[b] * self.C_b[b] / batch_size
            noise = torch.randn_like(mean_grad) * noise_std
            
            aggregated_grads.append(mean_grad + noise)
            
        return aggregated_grads

    def update_model(self, global_private_grads, lr=1e-4):
        """
        Updates the trainable parameters with the aggregated noised gradients.
        """
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        with torch.no_grad():
            for param, grad in zip(trainable_params, global_private_grads):
                param.data -= lr * grad

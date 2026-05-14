import torch
import torch.nn as nn
from .components.lora import LoRALinear

class TSFMAdapterWrapper(nn.Module):
    """
    Wraps a TSFM backbone with LoRA adapters and a covariate head.
    Matches Section 3.2 and Section 3.3.
    """
    def __init__(self, backbone, rank=8, covariate_head=None):
        super().__init__()
        self.backbone = backbone
        self.covariate_head = covariate_head
        
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self._inject_lora(rank)

    def _inject_lora(self, rank):
        """
        Injects LoRA into every Attention and MLP projection (Section 3.3).
        """
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Linear):
                # Identify if it's an attention or MLP projection
                # Simplified check for general transformer naming
                if any(k in name for k in ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'fc1', 'fc2']):
                    # Replace with LoRALinear
                    parent_name = '.'.join(name.split('.')[:-1])
                    child_name = name.split('.')[-1]
                    parent = self.backbone.get_submodule(parent_name)
                    
                    new_layer = LoRALinear(module, rank=rank)
                    setattr(parent, child_name, new_layer)

    def forward(self, x, covariates=None):
        # Forward through adapted backbone
        features = self.backbone(x)
        
        # If covariate head exists, refine features
        if self.covariate_head is not None and covariates is not None:
            return self.covariate_head(features, covariates)
        
        return features

import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    """
    Low-Rank Adaptation (LoRA) layer as described in Hu et al. (2021).
    Maps to Section 3.3 of the manuscript.
    """
    def __init__(self, in_features, out_features, rank=8, alpha=16, dropout=0.05):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = self.alpha / self.rank
        
        # LoRA matrices
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(p=dropout)
        
        # Initialize A with Kaiming uniform and B with zeros (to start with zero delta)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # Result: (B, T, out_features)
        lora_out = (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return lora_out

class LoRALinear(nn.Module):
    """
    Wrapper for a linear layer with a LoRA branch.
    """
    def __init__(self, original_layer, rank=8, alpha=16, dropout=0.05):
        super().__init__()
        self.original_layer = original_layer
        # Freeze original weights
        for param in self.original_layer.parameters():
            param.requires_grad = False
            
        self.lora = LoRALayer(
            original_layer.in_features, 
            original_layer.out_features, 
            rank=rank, 
            alpha=alpha, 
            dropout=dropout
        )

    def forward(self, x):
        return self.original_layer(x) + self.lora(x)

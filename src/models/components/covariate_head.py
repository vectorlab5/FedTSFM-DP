import torch
import torch.nn as nn
import torch.nn.functional as F

class CovariateCrossAttention(nn.Module):
    """
    Cross-attention mechanism for integrating exogenous covariates.
    Matches Eq. 142-143 in Section 3.4.
    """
    def __init__(self, ts_dim, cov_dim, hidden_dim=None):
        super().__init__()
        self.D = ts_dim
        self.hidden_dim = hidden_dim or ts_dim
        
        # MLP_psi: R^{L x d_c} -> R^{L x D} (Eq. 152)
        self.mlp_psi = nn.Sequential(
            nn.Linear(cov_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.D)
        )
        
        # Projections (Eq. 143)
        self.W_Q = nn.Linear(self.D, self.D, bias=False)
        self.W_K = nn.Linear(self.D, self.D, bias=False)
        self.W_V = nn.Linear(self.D, self.D, bias=False)
        
        self.norm = nn.LayerNorm(self.D)
        self.dropout = nn.Dropout(0.1)

    def forward(self, Z, covariates):
        """
        Z: (B, L, D) - Backbone token embeddings
        covariates: (B, L, d_c) - Exogenous features
        """
        # Eq. 143: (K_c, V_c) = (W_K, W_V) * MLP(c)
        c_emb = self.mlp_psi(covariates) # (B, L, D)
        K_c = self.W_K(c_emb)
        V_c = self.W_V(c_emb)
        
        # Eq. 143: Q_z = Z * W_Q
        Q_z = self.W_Q(Z)
        
        # Eq. 142: Attention map (B, L, L)
        # scaling by sqrt(D)
        attn_weights = torch.matmul(Q_z, K_c.transpose(-2, -1)) / (self.D**0.5)
        attn_probs = F.softmax(attn_weights, dim=-1)
        
        # Eq. 142: Z_tilde = Z + attn(Q_z, K_c, V_c)
        context = torch.matmul(attn_probs, V_c)
        Z_tilde = self.norm(Z + self.dropout(context))
        
        return Z_tilde

class FedTSFMHead(nn.Module):
    """
    Final forecast head combining TSFM features and covariates.
    """
    def __init__(self, ts_dim, cov_dim, output_dim=1):
        super().__init__()
        self.cross_attn = CovariateCrossAttention(ts_dim, cov_dim)
        # Final linear head (Section 3.4)
        self.fc = nn.Linear(ts_dim, output_dim)

    def forward(self, ts_features, covariates):
        refined = self.cross_attn(ts_features, covariates)
        # Aggregate or per-token forecast
        return self.fc(refined)

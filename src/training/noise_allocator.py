import torch
import numpy as np

class SensitivityAwareNoiseAllocator:
    """
    Implements the optimal noise allocation strategy defined in Proposition 1.
    Matches Eq. 275: alpha_b^* = M * (1/s_b^2) / sum(1/s_j^2).
    """
    def __init__(self, num_blocks):
        self.M = num_blocks

    def compute_optimal_allocation(self, sensitivities):
        """
        Calculates the per-block allocation coefficients alpha_b.
        sensitivities: Mean block gradient norms s_b = E[||g_b||_2].
        """
        s = np.array(sensitivities, dtype=np.float64)
        # Numerical stability: handle extremely small sensitivities
        s = np.clip(s, 1e-10, None)
        
        # Eq. 275 logic: inverse squared sensitivity weighting
        inv_s2 = 1.0 / (s**2)
        sum_inv_s2 = np.sum(inv_s2)
        
        # Normalized coefficients satisfying sum(1/alpha_b) = M (Eq. 218)
        # Note: beta_b = 1/alpha_b = (1/s_b^2) / sum(1/s_j^2) * M
        # Thus alpha_b = 1/beta_b
        beta = self.M * (inv_s2 / sum_inv_s2)
        alpha = 1.0 / (beta + 1e-12)
        
        return alpha

    def get_per_block_sigma(self, base_sigma, sensitivities):
        """
        Computes sigma_b = sqrt(alpha_b) * base_sigma.
        Note: The paper defines sigma_b^2 = alpha_b * sigma^2 * C_b^2.
        We return the standard deviation for the Gaussian sampler.
        """
        alphas = self.compute_optimal_allocation(sensitivities)
        # Standard deviation scales with sqrt of variance coefficient
        return np.sqrt(alphas) * base_sigma

class CalibrationProcessor:
    """
    Processes the calibration round to estimate sensitivities s_b 
    and clipping norms C_b (Section 3.5).
    """
    @staticmethod
    def estimate_parameters(grad_norms_history, percentile=95):
        """
        grad_norms_history: List of lists, where each sublist contains block norms for one sample.
        Returns: sensitivities (means), clipping_norms (percentiles).
        """
        history = np.array(grad_norms_history) # (NumSamples, NumBlocks)
        
        # s_b = E[||g_b||_2]
        sensitivities = np.mean(history, axis=0)
        
        # C_b = empirical percentile of block-gradient norms
        clipping_norms = np.percentile(history, percentile, axis=0)
        
        return sensitivities, clipping_norms

import torch
import torch.nn.functional as F

class LoadCurveAuditor:
    """
    Implements the empirical privacy audit via gradient inversion for 1D load curves.
    Matches Section 3.7 and Section 4.1.
    """
    def __init__(self, model, prior_load, lambda_energy=0.1):
        self.model = model
        self.prior_load = prior_load # kWh_prior (aggregate prior)
        self.lambda_energy = lambda_energy

    def reconstruction_loss(self, dummy_grads, target_grads, dummy_input):
        """
        Computes the reconstruction loss: Cosine Distance + Energy Regularization.
        Matches Section 3.7 description.
        """
        # 1. Cosine Distance between gradients
        total_cosine = 0
        for dg, tg in zip(dummy_grads, target_grads):
            # Flatten and compute cosine similarity
            dg_f = dg.view(-1)
            tg_f = tg.view(-1)
            cos_sim = F.cosine_similarity(dg_f, tg_f, dim=0)
            total_cosine += (1 - cos_sim)
            
        # 2. Load-Energy Regularizer (Eq. in Sec 3.7)
        # lambda_E * |sum(x_hat) - kWh_prior|
        energy_loss = self.lambda_energy * torch.abs(dummy_input.sum() - self.prior_load)
        
        return total_cosine + energy_loss

    def audit(self, target_gradients, input_shape, iterations=2000, lr=0.01):
        """
        Attempts to invert gradients to recover the 1D load curve.
        """
        # Initialize from AR-prior (initialized here as a noisy version of the prior for demo)
        dummy_input = self.prior_load.clone().detach().requires_grad_(True)
        
        optimizer = torch.optim.Adam([dummy_input], lr=lr)
        
        for i in range(iterations):
            optimizer.zero_grad()
            
            # Compute dummy gradients
            self.model.zero_grad()
            output = self.model(dummy_input)
            loss = F.mse_loss(output, torch.zeros_like(output)) # Target irrelevant for grad-matching
            dummy_grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=True)
            
            # Match gradients
            rec_loss = self.reconstruction_loss(dummy_grads, target_gradients, dummy_input)
            rec_loss.backward()
            optimizer.step()
            
            if i % 500 == 0:
                print(f"Audit iteration {i}, Loss: {rec_loss.item():.4f}")
                
        return dummy_input.detach()

def load_psnr(original, reconstructed):
    """
    Computes Load-PSNR as defined in Section 3.7.
    """
    mse = F.mse_loss(original, reconstructed)
    max_val = original.max()
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse + 1e-10))
    return psnr.item()

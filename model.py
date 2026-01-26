import torch

from dataset import MoGDataset


class ScoreNetwork:
    """
    Base abstract class for score network.
    """
    def __init__(self, device: str = "cpu"):
        self.device = device

    def forward(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """
        Forward pass to predict the score ∇_x log p_t(x).
        
        Args:
            x: Input samples of shape (num_samples, dim).
            t: Time step (continuous time in [0, 1]).
        
        Returns:
            Score of shape (num_samples, dim).
        """
        raise NotImplementedError()


class MoGScoreNetwork(ScoreNetwork):
    """
    Score network for MoG distribution (Use an analytic score).
    
    For VP-SDE, the noisy distribution at time t is:
        p_t(x) = Σ_k w_k * N(x; √ᾱ_t * μ_k, ᾱ_t * Σ + (1-ᾱ_t) * I)
    
    where ᾱ_t = exp(-∫_0^t β(s) ds)
    """
    def __init__(self, dataset: MoGDataset, noise_scheduler, device: str = "cpu"):
        """
        Initialize the score network for MoG distribution.

        Args:
            dataset: MoG dataset
            noise_scheduler: NoiseScheduler for computing α_bar(t)
            device: Device to use for computation
        """
        super().__init__(device)
        self.dataset = dataset
        self.noise_scheduler = noise_scheduler
        
        # Cache dataset parameters
        self.means = dataset.means  # (K, D)
        self.cov_scale = dataset.cov_scale
        self.weights = dataset.weights  # (K,)
        self.dim = dataset.dim
    
    def _get_alpha_bar(self, t: float) -> float:
        """
        Compute ᾱ(t) = exp(-∫_0^t β(s) ds) for VP-SDE.
        
        For linear schedule β(t) = β_1 + t*(β_T - β_1):
        ∫_0^t β(s) ds = β_1*t + 0.5*(β_T - β_1)*t²
        
        Forward process: x_t = √ᾱ_t * x_0 + √(1 - ᾱ_t) * ε
        """
        beta_1 = self.noise_scheduler.beta_min
        beta_T = self.noise_scheduler.beta_max
        
        integral = beta_1 * t + 0.5 * (beta_T - beta_1) * (t ** 2)
        alpha_bar = torch.exp(torch.tensor(-integral, device=self.device))
        return alpha_bar
    
    def forward(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """
        Compute the analytic score ∇_x log p_t(x) for noisy MoG.
        
        At time t, each component k has:
            - Mean: √ᾱ_t * μ_k
            - Covariance: ᾱ_t * Σ + (1-ᾱ_t) * I = (ᾱ_t * cov_scale + (1-ᾱ_t)) * I
        
        Score = Σ_k posterior_weight_k * score_k
        where score_k = -Σ_t^{-1} * (x - √ᾱ_t * μ_k)

        Args:
            x: Input samples of shape (num_samples, dim).
            t: Time step (continuous time in [0, 1]).

        Returns:
            Score of shape (num_samples, dim).
        """
        alpha_bar = self._get_alpha_bar(t)
        
        # Noisy component parameters
        sqrt_alpha_bar = torch.sqrt(alpha_bar)
        noisy_means = sqrt_alpha_bar * self.means  # (K, D)
        noisy_var = alpha_bar * self.cov_scale + (1 - alpha_bar)  # scalar (isotropic)
        
        # Compute log probabilities for each component: log N(x; noisy_mean_k, noisy_var * I)
        # x: (N, D), noisy_means: (K, D)
        diff = x[:, None, :] - noisy_means[None, :, :]  # (N, K, D)
        sq_dist = torch.sum(diff ** 2, dim=2)  # (N, K)
        
        log_norm_const = -0.5 * self.dim * torch.log(2 * torch.pi * noisy_var)
        log_probs = log_norm_const - 0.5 * sq_dist / noisy_var  # (N, K)
        
        # Add log weights
        log_weights = torch.log(self.weights)  # (K,)
        log_weighted_probs = log_probs + log_weights  # (N, K)
        
        # Posterior weights: softmax over components
        log_posterior = log_weighted_probs - torch.logsumexp(log_weighted_probs, dim=1, keepdim=True)
        posterior_weights = torch.exp(log_posterior)  # (N, K)
        
        # Score for each component: -1/noisy_var * (x - noisy_mean_k)
        # diff is (x - noisy_mean_k), so score_k = -diff / noisy_var
        component_scores = -diff / noisy_var  # (N, K, D)
        
        # Weighted sum of component scores
        score = torch.sum(posterior_weights[:, :, None] * component_scores, dim=1)  # (N, D)
        
        return score

import torch

from reward import RewardModel


class Dataset:
    """
    Base abstract class for dataset.
    """
    def __init__(self, samples: torch.Tensor = None, device: str = "cpu"):
        self.device = device
        self.samples = samples if samples is not None else torch.tensor([], device=device)

    def get_samples(self) -> torch.Tensor:
        """
        Return generated samples.

        Returns:
            Samples from the dataset.
        """
        return self.samples


class MoGDataset(Dataset):
    """
    Mixture of Gaussians dataset.
    """
    def __init__(
        self,
        num_gaussians=40,
        dim=30,
        mean_range=(-40, 40),
        cov_scale=50,
        num_samples=8192,  # 2^13
        device: str = "cpu"
    ):
        super().__init__(device=device)

        self.num_gaussians = num_gaussians
        self.dim = dim
        self.cov_scale = cov_scale

        self.means = torch.rand(num_gaussians, dim, device=device) * (mean_range[1] - mean_range[0]) + mean_range[0]
        self.cov = cov_scale * torch.eye(dim, device=device)
        self.weights = torch.ones(num_gaussians, device=device) / num_gaussians
        
        self.num_samples = num_samples
        self.samples = self._generate_samples()
    
    def _generate_samples(self) -> torch.Tensor:
        """
        Generate samples from the mixture of Gaussians.
        """
        # Select component indices based on weights
        component_indices = torch.multinomial(self.weights, self.num_samples, replacement=True)

        # Generate samples using reparameterization
        selected_means = self.means[component_indices]  # (num_samples, dim)
        noise = torch.randn(self.num_samples, self.dim, device=self.device)
        samples = selected_means + (self.cov_scale ** 0.5) * noise
        
        return samples
    
    def get_score(self) -> torch.Tensor:
        """
        Compute the analytic score ∇_x log p(x) of the MoG distribution for self.samples.
        
        score = Σ_k posterior_weight_k(x) * score_k(x)
        
        where:
            - posterior_weight_k(x) ∝ w_k * N(x|μ_k, Σ)
            - score_k(x) = -Σ^{-1} * (x - μ_k) = -(x - μ_k) / cov_scale

        Returns:
            Score of shape (num_samples, dim).
        """
        x = self.samples
        
        diff = x[:, None, :] - self.means[None, :, :]  # (N, K, D)
        sq_dist = torch.sum(diff ** 2, dim=2)  # (N, K)
        
        # Log probability for each component (up to constant)
        log_probs = -0.5 * sq_dist / self.cov_scale
        
        # Add log weights
        log_weights = torch.log(self.weights)
        log_weighted_probs = log_probs + log_weights
        
        # Posterior weights: softmax over components
        log_posterior = log_weighted_probs - torch.logsumexp(log_weighted_probs, dim=1, keepdim=True)
        posterior_weights = torch.exp(log_posterior)
        
        # Score for each component: -(x - μ_k) / cov_scale
        component_scores = -diff / self.cov_scale
        
        # Weighted sum of component scores
        score = torch.sum(posterior_weights[:, :, None] * component_scores, dim=1)
        
        return score


class RewardTiltedMoGDataset(MoGDataset):
    """
    Reward-tilted Mixture of Gaussians dataset.
    """
    def __init__(
        self,
        prior_dataset: MoGDataset,
        reward_model: RewardModel
    ):
        self.device = prior_dataset.device
        self.num_gaussians = prior_dataset.num_gaussians
        self.dim = prior_dataset.dim
        self.cov_scale = prior_dataset.cov_scale

        self.num_samples = prior_dataset.num_samples

        self.reward_model = reward_model

        # Posterior covariance
        prior_cov_inv = torch.linalg.inv(prior_dataset.cov)
        reward_cov_inv = torch.linalg.inv(reward_model.target_cov)
        self.cov = torch.linalg.inv(reward_cov_inv + prior_cov_inv)

        # Posterior means
        reward_term = reward_cov_inv @ reward_model.target_mean

        self.means = (prior_dataset.means @ prior_cov_inv.T + reward_term) @ self.cov.T

        # Reweighted mixture weights
        diffs = prior_dataset.means - reward_model.target_mean
        cov_sum_inv = torch.linalg.inv(prior_dataset.cov + reward_model.target_cov)
        log_weights = -0.5 * torch.sum(diffs @ cov_sum_inv * diffs, dim=1)

        log_weights = log_weights - torch.max(log_weights)  # Log-sum-exp trick
        self.weights = torch.exp(log_weights)
        self.weights = self.weights / torch.sum(self.weights)

        # Generate new samples from this posterior (with full covariance)
        self.samples = self._generate_samples_full_cov()
    
    def _generate_samples_full_cov(self) -> torch.Tensor:
        """
        Generate samples from the mixture with full covariance matrix.
        """
        # Select component indices based on weights
        component_indices = torch.multinomial(self.weights, self.num_samples, replacement=True)

        # Cholesky decomposition for sampling
        L = torch.linalg.cholesky(self.cov)  # (D, D)
        
        # Generate samples using reparameterization
        selected_means = self.means[component_indices]  # (num_samples, dim)
        noise = torch.randn(self.num_samples, self.dim, device=self.device)
        samples = selected_means + noise @ L.T
        
        return samples

import numpy as np
from scipy.special import logsumexp

from reward import RewardModel


class Dataset:
    """
    Base abstract class for dataset.
    """
    def __init__(self, samples: np.ndarray = None):
        self.samples = samples if samples is not None else np.array([])

    def get_samples(self) -> np.ndarray:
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
    ):
        super().__init__()

        self.num_gaussians = num_gaussians
        self.dim = dim
        self.cov_scale = cov_scale

        self.means = np.random.uniform(
            low=mean_range[0], 
            high=mean_range[1], 
            size=(num_gaussians, dim)
        )
        self.cov = cov_scale * np.eye(dim)
        self.weights = np.ones(num_gaussians) / num_gaussians
        
        self.num_samples = num_samples
        self.samples = self._generate_samples()
    
    def _generate_samples(self):
        """
        Generate samples from the mixture of Gaussians.
        """
        # Select component indices based on weights
        component_indices = np.random.choice(
            self.num_gaussians,
            size=self.num_samples,
            p=self.weights
        )

        samples = np.array([
            np.random.multivariate_normal(
                mean=self.means[idx],
                cov=self.cov
            )
            for idx in component_indices
        ])
        return samples
    
    def get_score(self) -> np.ndarray:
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
        
        diff = x[:, np.newaxis, :] - self.means[np.newaxis, :, :]
        sq_dist = np.sum(diff ** 2, axis=2)
        
        # Log probability for each component (up to constant)
        log_probs = -0.5 * sq_dist / self.cov_scale
        
        # Add log weights
        log_weights = np.log(self.weights)
        log_weighted_probs = log_probs + log_weights
        
        # Posterior weights: softmax over components
        log_posterior = log_weighted_probs - logsumexp(log_weighted_probs, axis=1, keepdims=True)
        posterior_weights = np.exp(log_posterior)
        
        # Score for each component: -(x - μ_k) / cov_scale
        component_scores = -diff / self.cov_scale
        
        # Weighted sum of component scores
        score = np.sum(posterior_weights[:, :, np.newaxis] * component_scores, axis=1)
        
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
        self.num_gaussians = prior_dataset.num_gaussians
        self.dim = prior_dataset.dim
        self.cov_scale = prior_dataset.cov_scale

        self.num_samples = prior_dataset.num_samples

        self.reward_model = reward_model

        # Posterior covariance
        self.cov = np.linalg.inv(
            np.linalg.inv(reward_model.target_cov) + \
            np.linalg.inv(prior_dataset.cov)
        )

        # Posterior means
        prior_cov_inv = np.linalg.inv(prior_dataset.cov)
        reward_cov_inv = np.linalg.inv(reward_model.target_cov)
        reward_term = reward_cov_inv @ reward_model.target_mean

        self.means = (prior_dataset.means @ prior_cov_inv.T + reward_term) @ self.cov.T

        # Reweighted mixture weights
        diffs = prior_dataset.means - reward_model.target_mean
        cov_sum_inv = np.linalg.inv(prior_dataset.cov + reward_model.target_cov)
        log_weights = -0.5 * np.sum(diffs @ cov_sum_inv * diffs, axis=1)

        log_weights -= np.max(log_weights)  # Log-sum-exp trick
        self.weights = np.exp(log_weights)
        self.weights /= np.sum(self.weights)

        # Generate new samples from this posterior
        self.samples = self._generate_samples()

import numpy as np
from scipy.sparse import dia_matrix

from reward import RewardModel


class Dataset:
    """
    Base abstract class for dataset.
    """
    def __init__(self):
        self.samples = np.array([])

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
    
    def get_log_prob(self):
        """
        Compute and return the log probability of the samples.
        """
        pass  # TODO: Implement log probability computation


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
        self.means = np.array([
            self.cov @ \
            (np.linalg.inv(prior_dataset.cov) @ prior_dataset.means[idx] + \
            np.linalg.inv(reward_model.target_cov) @ reward_model.target_mean)
            for idx in range(self.num_gaussians)
        ])

        # Reweighted mixture weights
        diffs = prior_dataset.means - reward_model.target_mean
        self.weights = np.array([
            np.exp(-0.5 * ((diffs[idx].T @ np.linalg.inv(prior_dataset.cov + reward_model.target_cov)) @ diffs[idx])) \
            for idx in range(self.num_gaussians)
        ])
        self.weights = self.weights / np.sum(self.weights)

        # Generate new samples from this posterior
        self.samples = self._generate_samples()

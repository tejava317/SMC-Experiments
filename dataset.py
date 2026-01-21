import numpy as np


class Dataset:
    """
    Base abstract class for dataset.
    """
    def __init__(self):
        pass

    def get_samples(self):
        pass


class MoGDataset(Dataset):
    """
    Mixture of Gaussians dataset.
    """
    def __init__(
        self,
        num_gaussians=40,
        dim=30,
        mean_range=(-40, 40),
        covariance_scale=50,
        num_samples=8192,  # 2^13
    ):
        super().__init__()

        self.num_gaussians = num_gaussians
        self.dim = dim

        self.means = np.random.uniform(
            low=mean_range[0], 
            high=mean_range[1], 
            size=(num_gaussians, dim)
        )
        self.covariances = np.array([
            covariance_scale * np.eye(dim) for _ in range(num_gaussians)
        ])
        
        self.num_samples = num_samples
        self.samples = self._generate_samples()
    
    def _generate_samples(self):
        """
        Generate samples from the mixture of Gaussians by uniform weights.
        """
        component_indices = np.random.randint(0, self.num_gaussians, size=self.num_samples)

        samples = np.array([
            np.random.multivariate_normal(
                mean=self.means[idx],
                cov=self.covariances[idx]
            )
            for idx in component_indices
        ])
        
        return samples

    def get_samples(self):
        """
        Return generated samples.
        """
        return self.samples
    
    def get_log_prob(self):
        """
        Compute and return the log probability of the samples.
        """
        pass

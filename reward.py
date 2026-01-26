import torch


class RewardModel:
    """
    Base abstract class for reward model.
    """
    def __init__(self, device: str = "cpu"):
        self.device = device

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the reward for the given sample.

        Args:
            x: The sample to compute the reward for
        
        Returns:
            The reward for the given sample.
        """
        raise NotImplementedError()

    def compute_grad(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the gradient of the reward for the given sample.

        Args:
            x: The sample to compute the gradient of the reward for.

        Returns:
            The gradient of the reward for the given sample.
        """
        raise NotImplementedError()


class ToyRewardModel(RewardModel):
    """
    Toy reward model.

    Quadratic reward model (Ren et al., 2025): r(x) = -0.5 * (x - mu)^T Sigma^-1 (x - mu),
    where mu is the target mean and Sigma is sigma * I.
    """
    def __init__(
        self,
        dim=30,
        target_mean_scale=100,
        target_cov_scale=400,
        device: str = "cpu"
    ):
        super().__init__(device)

        self.dim = dim
        self.target_cov_scale = target_cov_scale

        self.target_mean = torch.randn(dim, device=device) * (target_mean_scale ** 0.5)
        self.target_cov = target_cov_scale * torch.eye(dim, device=device)

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the quadratic reward for the given sample.

        Args:
            x: The sample to compute the quadratic reward for.

        Returns:
            The quadratic reward for the given sample.
        """
        diff = x - self.target_mean
        return -0.5 * torch.sum(diff ** 2, dim=-1) / self.target_cov_scale

    def compute_grad(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the gradient of the quadratic reward for the given sample.

        Args:
            x: The sample to compute the gradient of the quadratic reward for.

        Returns:
            The gradient of the quadratic reward for the given sample.
        """
        diff = x - self.target_mean
        return -diff / self.target_cov_scale

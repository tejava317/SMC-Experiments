import numpy as np


class RewardModel:
    """
    Base abstract class for reward model.
    """
    def __init__(self):
        pass

    def compute(self):
        raise NotImplementedError()

    def compute_grad(self):
        raise NotImplementedError()


class ToyRewardModel(RewardModel):
    """
    Toy reward model.

    Quadratic reward model (Ren et al., 2025): r(x) = -0.5 * (x - mu)^T Sigma^-1 (x - mu),
    where mu is the target mean and Sigma is sigma * I.
    """
    def __init__(self):
        self.target_mean = 0
        self.target_covariance = 1

    def compute(self):
        pass

    def compute_grad(self):
        pass

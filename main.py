import os
import torch
from datetime import datetime

from dataset import Dataset, MoGDataset, RewardTiltedMoGDataset
from reward import ToyRewardModel
from model import MoGScoreNetwork
from sampler import SMCConfig, NoiseScheduler, RewardScheduler, SDESampler, SMCSampler
from utils import set_seed, visualize_dataset_2d

# Output directory
TIMESTAMP = datetime.now().strftime("%Y%m%d%H%M%S")
OUTPUT_DIR = f"outputs/{TIMESTAMP}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Seed
SEED = 42
set_seed(SEED)

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")


def main():
    # MoG Setup
    dataset = MoGDataset(device=DEVICE)
    visualize_dataset_2d(
        dataset,
        desc='Pretrained Distribution',
        save_path=f'{OUTPUT_DIR}/pretrained_distribution_2d.png'
    )
    
    # Toy reward model
    reward = ToyRewardModel(dim=dataset.dim, device=DEVICE)

    # Ground truth of reward-tilted distribution
    reward_tilted_dataset = RewardTiltedMoGDataset(
        prior_dataset=dataset,
        reward_model=reward
    )
    visualize_dataset_2d(
        reward_tilted_dataset,
        desc='Reward-Tilted Distribution',
        save_path=f'{OUTPUT_DIR}/reward_tilted_distribution_2d.png'
    )

    # Common setup
    smc_config = SMCConfig(dim=dataset.dim, device=DEVICE)
    noise_scheduler = NoiseScheduler(smc_config=smc_config)
    score_network = MoGScoreNetwork(dataset=dataset, noise_scheduler=noise_scheduler, device=DEVICE)

    # 1. Pure SDE sampler (no reward) - should recover pretrained distribution
    sde_sampler = SDESampler(
        noise_scheduler=noise_scheduler,
        score_network=score_network,
        smc_config=smc_config
    )
    sde_particles = sde_sampler.sample()
    visualize_dataset_2d(
        Dataset(samples=sde_particles, device=DEVICE),
        desc='SDE Distribution (should match Pretrained)',
        save_path=f'{OUTPUT_DIR}/sde_distribution_2d.png'
    )

    # 2. SMC sampler (with reward) - should recover reward-tilted distribution
    reward_scheduler = RewardScheduler(beta_end=2.0)
    smc_sampler = SMCSampler(
        noise_scheduler=noise_scheduler,
        score_network=score_network,
        reward_model=reward,
        reward_scheduler=reward_scheduler,
        smc_config=smc_config
    )
    smc_particles, _ = smc_sampler.sample()
    visualize_dataset_2d(
        Dataset(samples=smc_particles, device=DEVICE),
        desc='SMC Distribution (should match Reward-Tilted)',
        save_path=f'{OUTPUT_DIR}/smc_distribution_2d.png'
    )

    return


if __name__ == "__main__":
    main()

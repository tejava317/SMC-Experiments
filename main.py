import os
from datetime import datetime

from dataset import Dataset, MoGDataset, RewardTiltedMoGDataset
from reward import ToyRewardModel
from model import MoGScoreNetwork
from sampler import SMCConfig, NoiseScheduler, RewardScheduler, SMCSampler
from utils import set_seed, visualize_dataset_2d

# Output directory
TIMESTAMP = datetime.now().strftime("%Y%m%d%H%M%S")
OUTPUT_DIR = f"outputs/{TIMESTAMP}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Seed
SEED = 42
set_seed(SEED)


def main():
    # MoG Setup
    dataset = MoGDataset()
    visualize_dataset_2d(
        dataset,
        desc='Pretrained Distribution',
        save_path=f'{OUTPUT_DIR}/pretrained_distribution_2d.png'
    )
    
    # Toy reward model
    reward = ToyRewardModel(dim=dataset.dim)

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

    # SMC implementation
    smc_config = SMCConfig(dim=dataset.dim)
    noise_scheduler = NoiseScheduler(smc_config=smc_config)
    score_network = MoGScoreNetwork(dataset=dataset, noise_scheduler=noise_scheduler)
    reward_scheduler = RewardScheduler()
    sampler = SMCSampler(
        noise_scheduler=noise_scheduler,
        score_network=score_network,
        reward_model=reward,
        reward_scheduler=reward_scheduler,
        smc_config=smc_config
    )
    particles, _ = sampler.sample()
    visualize_dataset_2d(
        Dataset(samples=particles),
        desc='SMC Distribution',
        save_path=f'{OUTPUT_DIR}/smc_distribution_2d.png'
    )

    return


if __name__ == "__main__":
    main()

import os
from datetime import datetime

from dataset import MoGDataset, RewardTiltedMoGDataset
from reward import ToyRewardModel
from sampler import SMCSampler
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
    reward = ToyRewardModel()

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

    return
    
    sampler = SMCSampler()

    samples = sampler.sample(dataset, reward)


if __name__ == "__main__":
    main()

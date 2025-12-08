# import lerobot.datasets.lerobot_dataset as lerobot_dataset
# from rich import print
# import numpy as np

# repo_id = "hidream/franka_teleop"
# root = "/mnt/franka_data/robot_data_3"
# action_horizon = 15
# tolerance_s = 1e-4

# dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, root=root)
# dataset = lerobot_dataset.LeRobotDataset(
#         repo_id=repo_id,
#         root=root,
#         # episodes=[0]
#     )

# x = dataset[3000]

from datasets import load_dataset

path = "/mnt/franka_data/robot_data/data"
hf_dataset = load_dataset("parquet", data_dir=path, split="train")
import gc
import logging
import einops
import argparse
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

import lerobot.datasets.lerobot_dataset as lerobot_dataset

from rich.progress import Console, Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.logging import RichHandler
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(markup=True)]
)
log = logging.getLogger(__name__)


def _parse_image(image):
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image

def modification_logic(frame: Dict[str, Any]) -> Dict[str, Any]:
    
    frame = {
        "observation.images.left_wrist": np.array(_parse_image(frame["observation.images.left_wrist"])),
        "observation.images.right_wrist": np.array(_parse_image(frame["observation.images.right_wrist"])),
        "observation.images.base_1": np.array(_parse_image(frame["observation.images.base_1"])),
        "observation.images.base_2": np.array(_parse_image(frame["observation.images.base_2"])),
        "observation.state.joint_positions": np.array(frame["observation.state.joint_positions"], dtype=np.float64),
        "observation.state.joint_velocities": np.array(frame["observation.state.joint_velocities"], dtype=np.float64),
        "observation.state.ee_pos_quat": np.array(frame["observation.state.ee_pos_quat"], dtype=np.float64),
        "observation.state.gripper_position": np.array(frame["observation.state.gripper_position"], dtype=np.float64),
        "observation.state.control": np.array(frame["observation.state.control"], dtype=np.float64),
        "action": np.array(frame["action"], dtype=np.float64), # LeRobot action = next state target
    }
    
    return frame

# ########################################################################## #
# #                           核心合并与处理逻辑                             # #
# ########################################################################## #
def process_and_merge_datasets(input_root_ids: List[str], repo_ids: List[str], output_root: str, console: Console):
    """加载、修改并物理合并多个 LeRobot 数据集。"""
    
    # 使用第一个数据集的元数据来初始化合并后的数据集
    first_repo_id = repo_ids[0]
    first_input_root = input_root_ids[0]
    
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(first_repo_id, root=first_input_root)
    features = dataset_meta.features
    keys_to_remove = {
        'timestamp',
        'frame_index',
        'episode_index',
        'index',
        'task_index'
    }
    keys_to_keep = set(features.keys()) - keys_to_remove
    features = {key: features[key] for key in keys_to_keep}
    dataset_merge = lerobot_dataset.LeRobotDataset.create(repo_id=output_root, fps=dataset_meta.fps, features=features, robot_type="Franka", image_writer_processes=2, image_writer_threads=8)
    
    try:
        with Progress(
            SpinnerColumn("dots"),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            TimeElapsedColumn(),
            console=console) as progress:
            # zip函数将输入路径和repo_id一一对应
            total_datasets = len(input_root_ids)
            main_task = progress.add_task("[cyan]处理并合并数据集...", total=total_datasets)

            for i, (input_root, repo_id) in enumerate(zip(input_root_ids, repo_ids)):
                progress.update(main_task, description=f"[cyan]正在加载 '{repo_id}' from '{input_root}' ({i+1}/{total_datasets})...")
                dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, root=input_root)
                sub_task = progress.add_task(f"[green]处理数据集 '{input_root}'", total=len(dataset_meta.episodes))
                
                for episode_id in dataset_meta.episodes:
                    progress.update(sub_task, description=f"[green]正在处理数据集 '{input_root}' 中的第 {episode_id} 个任务...")
                    dataset = lerobot_dataset.LeRobotDataset(
                        repo_id,
                        root=input_root,
                        episodes=[episode_id]
                    )
                    sub_task_frame = progress.add_task(f"[yellow]处理任务 {input_root}-{episode_id} 中的帧...", total=dataset.num_frames)
                    for frame_idx in range(dataset.num_frames):
                        frame = dataset[frame_idx]
                        task = frame["task"]
                        frame = {key: frame[key] for key in keys_to_keep}
                        dataset_merge.add_frame(frame=modification_logic(frame), task=task)
                        progress.advance(sub_task_frame)
                        
                    progress.remove_task(sub_task_frame)
                    dataset_merge.save_episode(save_iamge_bit=False)
                    progress.advance(sub_task)
                    
                progress.remove_task(sub_task)
                progress.advance(main_task)
                
    except Exception as e:
        log.error(f"处理并合并数据集时发生错误: {e}")
        raise e
    finally:
        log.info(f"所有数据集处理并合并完成，输出路径: {output_root}")

def main():
    parser = argparse.ArgumentParser(
        description="加载、修改并合并多个 LeRobot 数据集。",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--input_root_ids",
        nargs="+",
        default=["/mnt/franka_data/stack_the_cubes", "/mnt/franka_data/Pour_water_from_the_bottle_into_the_cup_of_different_colors1"],
        help="一个或多个要合并的 LeRobot 数据集的路径列表"
    )
    parser.add_argument(
        "--output_root",
        "-o",
        default="/mnt/franka_data/stack_the_cubes_and_pour_water",
        help="合并后新数据集的输出路径。"
    )
    parser.add_argument(
        "--repo_ids",
        "-r",
        nargs="+", # 接收一个或多个参数
        default=["hidream/franka_teleop", "hidream/franka_teleop"],
        help="与 'input_root_ids' 一一对应的 LeRobot 仓库ID列表。"
    )
    args = parser.parse_args()
    
    # 校验输入数量是否匹配
    if len(args.input_root_ids) != len(args.repo_ids):
        log.error("错误: --input_root_ids 和 --repo_ids 的数量必须相同。")
        log.error(f"提供了 {len(args.input_root_ids)} 个输入路径，但有 {len(args.repo_ids)} 个仓库ID。")
        sys.exit(1) # 退出程序

    console = Console()
    process_and_merge_datasets(
        input_root_ids=args.input_root_ids, 
        repo_ids=args.repo_ids, 
        output_root=args.output_root, 
        console=console
    )

if __name__ == "__main__":
    main()
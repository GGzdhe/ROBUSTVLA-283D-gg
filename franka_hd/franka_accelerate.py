import os
import signal
import time
import datetime
import pickle
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import multiprocessing as mp

import logging
from rich.logging import RichHandler
from tools.pi0_infer import Pi0Inference

logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(markup=True)]
)
log = logging.getLogger("franka_inference")


import numpy as np
import tyro

from teleop.env import RobotEnv
from teleop.zmq_core.robot_node import ZMQClientRobot
from teleop.cameras.realsense_camera import RealSenseCamera
from teleop.cameras.orbbec_camera import OrbbecCamera
from tools.view_camera import MultiViewDisplayPygame


import dataclasses
import jax
from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi_client import action_chunk_broker, image_tools
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing


shutdown_requested = False

def graceful_shutdown_handler(signum, frame):
    """
    捕获到信号时，设置全局变量shutdown_requested为True，并打印捕获到的信号名称和编号。
    """
    global shutdown_requested
    
    log.warning(f"\n捕获到信号 {signal.Signals(signum).name} ({signum})")

    shutdown_requested = True
    
    exit(0)

def _preprocess_observation(self, observation, *, train=True):
    """Helper method to preprocess observation."""
    observation = _preprocessing.preprocess_observation_pytorch(observation, train=train)
    return (
        list(observation.images.values()),
        list(observation.image_masks.values()),
        observation.tokenized_prompt,
        observation.tokenized_prompt_mask,
        observation.state,
    )
    
def sample_noise(self, shape, device):
    return torch.normal(
        mean=0.0,
        std=1.0,
        size=shape,
        dtype=torch.float32,
        device=device,
    )

@dataclass
class Args:
    """Arguments for the Franka HD environment."""
    # robot args
    port: int = 6001
    hostname: str = "127.0.0.1"
    hz: int = 90
    # camera args
    wrist_camera: Tuple[str, ...] = ('317422072984','317422073394')
    base_camera: Tuple[str, ...] = ('CL8R35300W0',)
    # base_camera: Tuple[str, ...] = ('CL8R353003R',)
    
    # policy args
    action_horizon = 10
    action_dim = 10 # 新加
    control_hz = 15
    
    # data args
    save_to_disk: bool = False
    save_dir: str = "~/openpi/tmp_data"
    
    # inference args
    is_accelerate: bool = True
    number_of_images = 2
    length_of_trajectory = 10
    prompt: str = "Pour water from the bottle into the green cup."
    config_name: str = "pi0_hidream_franka_lora"
    checkpoint_dir: str = "/home/ls/openpi/checkpoints/pi0_hidream_franka_lora/11.10/60000"
    converted_checkpoint_dir: str = "/home/ls/openpi/checkpoints/pi0_hidream_franka_lora/11.10/converted_checkpoint"

    
def main(args: Args) -> None:
    
    global shutdown_requested
    
    display = MultiViewDisplayPygame(2140, 680, [1, 3])
    time.sleep(1)
    
    if args.save_to_disk:
        save_dir = Path(os.path.expanduser(args.save_dir))
        save_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"Data will be saved to {save_dir}")
    
    log.info("[green]Starting...[/green]")
    log.info(f"Connecting to cameras...")
    camera_clients = {
        "wrist_camera": RealSenseCamera(list(args.wrist_camera)),
        "base_all": OrbbecCamera(list(args.base_camera)),
    }
    
    log.info(f"Connecting to robot at {args.hostname}:{args.port}...")
    robot_client = ZMQClientRobot(port=args.port, host=args.hostname)
    env = RobotEnv(robot_client, control_rate_hz=args.hz, camera_dict=camera_clients)
    log.info(f"[green]Robot env init finish.[/green]")
    
    log.info(f"Loading policy...")
    config = _config.get_config(args.config_name)
    # 是否选择加速推理
    if args.is_accelerate:
        checkpoint_dir = pickle.load(open("/home/ls/lerobot/outputs/converted_checkpoint.pkl", "rb"))
        infer = Pi0Inference(checkpoint_dir, args.number_of_images, args.length_of_trajectory)
    else:
        checkpoint_dir = download.maybe_download(args.checkpoint_dir)
        policy_base = _policy_config.create_trained_policy(config, checkpoint_dir)
        policy = action_chunk_broker.ActionChunkBroker(
            policy=policy_base,
            action_horizon=args.action_horizon,
        )
    log.info(f"[green]Policy load finish.[/green]")
        
    time.sleep(1)
    control_period = 1.0 / args.control_hz
    
    while not shutdown_requested:
        try:
            start_time = time.time()
            
            curr_obs = env.get_obs()
            if args.save_to_disk:
                recorded_file = save_dir / f"{datetime.datetime.now().isoformat()}.pkl"
                with open(recorded_file, "wb") as f:
                    pickle.dump(curr_obs, f)
                log.info(f"Saved observation to {recorded_file}")
            log.info(f"[green]Observation get finish.[/green]")
            request_data = {
                    "observation/base_image": curr_obs["base_all"][args.base_camera[0]][0],
                    "observation/left_image": curr_obs["wrist_camera"][args.wrist_camera[0]][0],
                    "observation/right_image": curr_obs["wrist_camera"][args.wrist_camera[1]][0],
                    "state": curr_obs["joint_positions"],
                    "observation/joint_velocities": curr_obs["joint_velocities"],
                    # "observation/gripper_position": "observation.state.gripper_position",
                    # "actions": "action",
                    "prompt": args.prompt,
            }
            display.update([curr_obs["base_all"][args.base_camera[0]][0], curr_obs["wrist_camera"][args.wrist_camera[0]][0], curr_obs["wrist_camera"][args.wrist_camera[1]][0]], ["BASE", "LEFT", "RIGHT", ])
            
            if args.is_accelerate:
                # prepare normalized_observation_image_bfloat16
                images, img_masks, lang_tokens, lang_masks, state = _preprocess_observation(request_data, train=False)
                images = images[:args.number_of_images]
                images_converted = []
                for img in images:
                    img = img[0]
                    img = img.permute(1, 2, 0)  # Convert to (H, W, C)
                    images_converted.append(img)
                
                images_stacked = torch.stack(images_converted, dim=0)  # (num_views, H, W, C)
                images_bf16 = images_stacked.to(dtype=torch.bfloat16, device='cuda')
                # prepare observation_state_bfloat16
                state_bf16 = state[0].to(dtype=torch.bfloat16, device='cuda')
                # prepare diffusion_input_noise_bfloat16
                bsize = request_data["state"].shape[0]
                if noise is None:
                    actions_shape = (bsize, args.action_horizon, args.action_dim)
                    noise = sample_noise(actions_shape, device='cuda')
                noise_input = noise[0].to(dtype=torch.bfloat16, device='cuda')

                action_from_policy = infer.forward(
                    images_bf16, # (number_of_images, 224, 224, 3)
                    state_bf16, # (32,)
                    noise_input, # (length_of_trajectory, 32)
                    )
            else:  
                log.info(f"[green]Policy infer start.[/green]")
                action_from_policy = policy.infer(request_data)
                log.info(f"[green]Policy infer finish.[/green]")

                action_from_policy[7] = 1 - action_from_policy[7]
                action_from_policy[15] = 1 - action_from_policy[15]
            
            log.info(f"[green]Current joint positions: {robot_client.get_joint_state()}[/green]")
            log.info(f"[green]Action for env: {action_from_policy}[/green]")
            
            env.step(action_from_policy)
            
            # 计算循环耗时并休眠
            # # 每次推理大概0.02左右，大概可以保持50HZ（5090显卡比较快）            
            print("Infer time: ", elapsed_time) 
            elapsed_time = time.time() - start_time
            sleep_time = control_period - elapsed_time
            
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                # 如果循环处理时间已经超过了期望的周期，打印一个警告
                log.warning(f"Loop took {elapsed_time:.4f}s, which is longer than the desired control period of {control_period:.4f}s. Cannot maintain desired frequency.")
            
        except Exception as e:
            log.error(f"Exception occurred: {e}")
            import traceback
            traceback.print_exc()
        finally:
            pass
    

if __name__ == "__main__":
    signal.signal(signal.SIGINT, graceful_shutdown_handler)
    signal.signal(signal.SIGTERM, graceful_shutdown_handler)
    main(tyro.cli(Args))
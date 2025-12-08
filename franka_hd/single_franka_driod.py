import os
import multiprocessing as mp
import signal
import time
import datetime
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import multiprocessing as mp

import logging
from rich.logging import RichHandler

import logging
from rich.logging import RichHandler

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

shutdown_requested = False

def graceful_shutdown_handler(signum, frame):
    """
    捕获到信号时，设置全局变量shutdown_requested为True，并打印捕获到的信号名称和编号。
    """
    global shutdown_requested
    
    log.warning(f"\n捕获到信号 {signal.Signals(signum).name} ({signum})")

    shutdown_requested = True
    
    exit(0)


@dataclass
class Args:
    """Arguments for the Franka HD environment."""
    # robot args
    port: int = 6001
    hostname: str = "127.0.0.1"
    hz: int = 100
    # camera args
    wrist_camera: Tuple[str, ...] = ('317422072984',)
    base_camera: Tuple[str, ...] = ('CL8R35300W0',)
    
    action_horizon = 8
    control_hz = 15
    
    save_to_disk: bool = False
    save_die: str = "~/openpi/tmp_data"
    
    prompt: str = "Pick up the yellow block on the desktop, then put it down."
    
def main(args: Args) -> None:
    
    global shutdown_requested
    
    display = MultiViewDisplayPygame(720, 360, [1, 2])
    time.sleep(1)
    
    if args.save_to_disk:
        save_dir = Path(os.path.expanduser(args.save_die))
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
    config = _config.get_config("pi0_droid")
    checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi0_droid/")
    policy_base = _policy_config.create_trained_policy(config, checkpoint_dir)
    policy = action_chunk_broker.ActionChunkBroker(
        policy=policy_base,
        action_horizon=args.action_horizon,
    )
    log.info(f"[green]Policy load finish.[/green]")
    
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
                "observation/wrist_image_left": image_tools.resize_with_pad(
                    curr_obs["base_all"][args.base_camera[0]][0], 224, 224
                ),
                "observation/exterior_image_1_left": image_tools.resize_with_pad(curr_obs["wrist_camera"][args.wrist_camera[0]][0], 224, 224),
                "observation/gripper_position": curr_obs["gripper_position"],
                "observation/joint_position": curr_obs["joint_positions"],
                "prompt": args.prompt,
            }
            display.update([curr_obs["base_all"][args.base_camera[0]][0], curr_obs["wrist_camera"][args.wrist_camera[0]][0]], ["BASE", "WRIST"])
            log.info(f"[green]Policy infer start.[/green]")
            action_from_policy = policy.infer(request_data)
            log.info(f"[green]Policy infer finish.[/green]")
            # ==================== 速度到位置的转换 START ====================

            # 1. 从观测中获取机器人当前的关节角度 (当前位置)
            current_joint_positions = curr_obs["joint_positions"]

            # # 2. 根据控制频率计算时间步长 (dt)
            # dt = 1.0 / args.control_hz

            # 3. 将策略输出的速度进行裁剪，防止速度过大导致目标位置突变
            clipped_velocity_action = np.clip(action_from_policy, -1.0, 1.0)
            
            # 4. 通过积分计算目标关节角度：目标位置 = 当前位置 + 速度 * 时间步长
            target_joint_positions = current_joint_positions + clipped_velocity_action / args.control_hz

            # 5. 处理夹爪指令 (这部分已经是位置指令，保持不变)
            # gripper_action = action_from_policy[7]
            # if gripper_action.item() > 0.5:
            #     target_gripper_position = np.zeros((1,))
            # else:
            #     target_gripper_position = np.ones((1,))
                
            # target_joint_positions[7] = target_gripper_position[0]
            target_joint_positions[7] = 1 - target_joint_positions[7]
            
            # log.info(f"[green]target_gripper_position: {target_joint_positions[7]} [/green]")
            log.info(f"[green]Current joint positions: {current_joint_positions}[/green]")
            log.info(f"[green]Action for env: {target_joint_positions}[/green]")
            
            env.step(target_joint_positions)
            
            # 计算循环耗时并休眠
            elapsed_time = time.time() - start_time
            sleep_time = control_period - elapsed_time
            
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                # 如果循环处理时间已经超过了期望的周期，打印一个警告
                log.warning(f"Loop took {elapsed_time:.4f}s, which is longer than the desired control period of {control_period:.4f}s. Cannot maintain desired frequency.")
            
        # except Exception as e:
        #     log.error(f"Exception occurred: {e}")
        #     time.sleep(1)
        finally:
            pass
    

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    signal.signal(signal.SIGINT, graceful_shutdown_handler)
    signal.signal(signal.SIGTERM, graceful_shutdown_handler)
    main(tyro.cli(Args))
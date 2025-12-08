import os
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
    hz: int = 90
    # camera args
    wrist_camera: Tuple[str, ...] = ('317422072984','317422073394')
    base_camera: Tuple[str, ...] = ('CL8R35300W0',)
    # base_camera: Tuple[str, ...] = ('CL8R353003R',)
    
    # policy args
    action_horizon = 10
    control_hz = 15
    
    # data args
    save_to_disk: bool = False
    save_dir: str = "~/openpi/tmp_data"
    
    # inference args
    prompt: str = "Put the orange cube on the blue cube."
    config_name: str = "pi0_hidream_franka_lora"
    checkpoint_dir: str = "/home/ls/openpi/checkpoints/pi0_hidream_franka_lora/11.10/36000"

    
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
    checkpoint_dir = download.maybe_download(args.checkpoint_dir)
    policy_base = _policy_config.create_trained_policy(config, checkpoint_dir)
    policy = action_chunk_broker.ActionChunkBroker(
        policy=policy_base,
        action_horizon=args.action_horizon,
    )
    log.info(f"[green]Policy load finish.[/green]")
    
    # env.step(np.array([-0.5657475590705872,-0.1925065666437149,0.04386032372713089,-1.6750659942626953,-0.13347257673740387,1.3831100463867188,-0.5873603820800781,1 - 0.944444454378552,1.2642796039581299,-0.06532862782478333,-0.5895043015480042,-1.455075979232788,-0.010026128962635994,1.2346210479736328,0.3356951177120209,1 - 0.944444454378552,]))
    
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
            log.info(f"[green]Policy infer start.[/green]")
            action_from_policy = policy.infer(request_data)
            log.info(f"[green]Policy infer finish.[/green]")

            # action_from_policy[7] = np.clip((1 - action_from_policy[7]) - 0.00, 0.0, 1.0)
            # action_from_policy[15] = np.clip((1 - action_from_policy[15]) - 0.00, 0.0, 1.0)

            action_from_policy[7] = 1 - action_from_policy[7]
            action_from_policy[15] = 1 - action_from_policy[15]
            
            log.info(f"[green]Current joint positions: {robot_client.get_joint_state()}[/green]")
            log.info(f"[green]Action for env: {action_from_policy}[/green]")
            
            env.step(action_from_policy)
            
            # 计算循环耗时并休眠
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
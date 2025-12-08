import os
import signal
import time
import datetime
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union, Optional

import logging
from rich.logging import RichHandler

logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(markup=True)],
)
log = logging.getLogger("franka_real_eval")

import pygame

import numpy as np
import tyro
import dataclasses
import json
from datetime import datetime as dt

from teleop.env import RobotEnv
from teleop.zmq_core.robot_node import ZMQClientRobot
from teleop.cameras.realsense_camera import RealSenseCamera
from teleop.cameras.orbbec_camera import OrbbecCamera
from tools.view_camera import MultiViewDisplayPygame

from openpi.training import config as _config
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi_client import action_chunk_broker, image_tools

# 噪声、姿态工具复用 LIBERO / RobustVLA 的实现
from policies.action_noise_utils import (
    generate_uniform_action_noise,
    apply_action_noise,
)
from policies.visual_noise_utils import (
    apply_visual_noise,
    generate_fixed_noise_params,
)
from libero_utils import quat2axisangle  # 已在 LIBERO 里实现

import wandb

shutdown_requested = False

# 这个函数的作用是在捕获到终止信号时，设置一个全局变量，通知主循环退出。
def graceful_shutdown_handler(signum, frame):
    """捕获信号后设置退出标志。"""
    global shutdown_requested
    log.warning(f"\n捕获到信号 {signal.Signals(signum).name} ({signum})")
    shutdown_requested = True
    # 不直接 exit，由主循环退出


@dataclass
class RealEvalArgs:
    """
    真机鲁棒性评估参数（单臂 Franka为例）。
    """

    # robot args
    port: int = 6001
    hostname: str = "127.0.0.1"
    hz: int = 100               # RobotEnv 内部控制频率（低层）
    control_hz: int = 15        # 我们的高层循环频率（与 franka/single_franka 对齐）

    # camera args
    wrist_camera: Tuple[str, ...] = ("317422072984",)
    base_camera: Tuple[str, ...] = ("CL8R35300W0",)

    # policy / openpi args
    action_horizon: int = 8
    config_name: str = "pi0_hidream_single_franka_robust"
    checkpoint_dir="/mnt/gaoge/RobustVLA-283D/openpi/checkpoints/pi0_libero_hlora_lfull_finetune/experiment_8k/11000"
    prompt: str = "Pick up the blue block on the desktop, then put it down."

    # eval setting
    num_episodes: int = 10
    max_steps: int = 150
    logging_dir: str = "./real_results"

    # logging / saving
    save_to_disk: bool = False
    save_dir: str = "~/openpi/tmp_data"
    use_wandb: bool = False
    wandb_project: str = "REAL_ROBUST_PI0"
    wandb_entity: str = "YOUR_WANDB_ENTITY"

    # image preprocess
    resize_size: int = 224
    replan_steps: int = 5  # 为了和 LIBERO 逻辑一致；单臂下 ActionChunkBroker 内部已经 chunk 了

    # obs noise
    obs_noise: float = 0.0
    obs_noise_type: str = "gaussian"  # gaussian, salt_pepper, blur, image_shift, image_rotation, enhanced_color_jitter
    obs_salt_pepper_probability: float = 0.1
    obs_blur_kernel_size: int = 5
    obs_blur_sigma: float = 1.0
    obs_image_shift_ratio: float = 0.1
    obs_image_rotation_angle: float = 30.0
    obs_enhanced_color_jitter_factor: float = 3.0

    # action noise
    action_noise: float = 0.0
    action_noise_type: str = "uniform"  # uniform, gaussian, constant, salt_pepper, impulse
    salt_pepper_probability: float = 0.1
    impulse_probability: float = 0.05

    seed: int = 7


def build_env_and_policy(args: RealEvalArgs):
    """根据 args 初始化相机、机器人 env 和 openpi policy。"""

    if args.save_to_disk:
        save_dir = Path(os.path.expanduser(args.save_dir))
        save_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"Data will be saved to {save_dir}")
    else:
        save_dir = None

    log.info("[green]Starting REAL eval...[/green]")
    log.info("Connecting to cameras...")
    camera_clients = {
        "wrist_camera": RealSenseCamera(list(args.wrist_camera)),
        "base_all": OrbbecCamera(list(args.base_camera)),
    }

    log.info(f"Connecting to robot at {args.hostname}:{args.port}...")
    robot_client = ZMQClientRobot(port=args.port, host=args.hostname)
    env = RobotEnv(robot_client, control_rate_hz=args.hz, camera_dict=camera_clients)
    log.info("[green]Robot env init finish.[/green]")

    log.info("Loading openpi policy...")
    config = _config.get_config(args.config_name)
    ckpt_dir = download.maybe_download(args.checkpoint_dir)
    policy_base = _policy_config.create_trained_policy(config, ckpt_dir)
    policy = action_chunk_broker.ActionChunkBroker(
        policy=policy_base,
        action_horizon=args.action_horizon,
    )
    log.info("[green]Policy load finish.[/green]")

    return env, robot_client, policy, save_dir


@tyro.cli
def main(args: RealEvalArgs) -> None:
    global shutdown_requested

    # 显示窗口，便于监控图像
    display = MultiViewDisplayPygame(720, 360, [1, 2])
    time.sleep(1)

    env, robot_client, policy, save_dir = build_env_and_policy(args)

    # 日志与 wandb
    run_id = f"real-pi0-{dt.now().strftime('%Y_%m_%d-%H_%M_%S')}"
    os.makedirs(args.logging_dir, exist_ok=True)
    log_file_path = os.path.join(args.logging_dir, f"{run_id}.txt")
    log_f = open(log_file_path, "w")
    log.info(f"Logging to {log_file_path}")

    if args.use_wandb:
        wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=run_id,
            config=dataclasses.asdict(args),
        )

    control_period = 1.0 / args.control_hz

    total_episodes = 0
    total_successes = 0

    for ep in range(args.num_episodes):
        if shutdown_requested:
            break

        log.info(f"\n[cyan]=== Episode {ep + 1} / {args.num_episodes} ===[/cyan]")
        log_f.write(f"\nEpisode {ep + 1}\n")

        # 目前简单调用 RobotEnv 的 reset，到位可以更细化（home pose 等）
        env.reset()
        time.sleep(1.0)

        # 预生成观测噪声参数
        fixed_noise_params = {}
        if args.obs_noise > 0:
            fixed_param_noise_types = [
                "image_shift",
                "image_rotation",
                "enhanced_color_jitter",
                "blur",
                "mask_noise",
                "image_occlusion",
            ]
            if args.obs_noise_type in fixed_param_noise_types:
                image_shape = (args.resize_size, args.resize_size, 3)
                episode_fixed_params = generate_fixed_noise_params(
                    args.obs_noise_type,
                    image_shape,
                    max_shift_ratio=args.obs_image_shift_ratio,
                    max_angle=args.obs_image_rotation_angle,
                    max_factor=args.obs_enhanced_color_jitter_factor,
                )
                fixed_noise_params.update(episode_fixed_params)

        # 预生成 uniform 动作噪声
        if args.action_noise_type == "uniform" and args.action_noise > 0:
            dummy_action = np.zeros(args.action_horizon, dtype=np.float32)
            action_noise = generate_uniform_action_noise(args.action_noise, dummy_action.shape)
        else:
            action_noise = None

        t = 0
        done = False
        success_flag = False

        while not shutdown_requested and t < args.max_steps:
            start_time = time.time()

            curr_obs = env.get_obs()
            if args.save_to_disk and save_dir is not None:
                recorded_file = save_dir / f"{datetime.datetime.now().isoformat()}.pkl"
                with open(recorded_file, "wb") as f:
                    pickle.dump(curr_obs, f)
                log.info(f"Saved observation to {recorded_file}")

            # 图像预处理：base + wrist
            base_img_raw = curr_obs["base_all"][args.base_camera[0]][0]
            wrist_img_raw = curr_obs["wrist_camera"][args.wrist_camera[0]][0]

            display.update([base_img_raw, wrist_img_raw], ["BASE", "WRIST"])

            base_img = image_tools.resize_with_pad(base_img_raw, args.resize_size, args.resize_size)
            wrist_img = image_tools.resize_with_pad(wrist_img_raw, args.resize_size, args.resize_size)

            base_img = image_tools.convert_to_uint8(base_img)
            wrist_img = image_tools.convert_to_uint8(wrist_img)

            # 观测噪声
            if args.obs_noise > 0:
                base_img = apply_visual_noise(
                    base_img,
                    args.obs_noise_type,
                    args.obs_noise,
                    salt_pepper_probability=args.obs_salt_pepper_probability,
                    kernel_size=args.obs_blur_kernel_size,
                    sigma=args.obs_blur_sigma,
                    max_shift_ratio=args.obs_image_shift_ratio,
                    max_angle=args.obs_image_rotation_angle,
                    max_factor=args.obs_enhanced_color_jitter_factor,
                    fixed_params=fixed_noise_params,
                )
                wrist_img = apply_visual_noise(
                    wrist_img,
                    args.obs_noise_type,
                    args.obs_noise,
                    salt_pepper_probability=args.obs_salt_pepper_probability,
                    kernel_size=args.obs_blur_kernel_size,
                    sigma=args.obs_blur_sigma,
                    max_shift_ratio=args.obs_image_shift_ratio,
                    max_angle=args.obs_image_rotation_angle,
                    max_factor=args.obs_enhanced_color_jitter_factor,
                    fixed_params=fixed_noise_params,
                )

            # 构造 request_data，走 single_franka 的 FrankaHDInputs pipeline
            request_data = {
                "observation/base_image": base_img,
                "observation/left_image": wrist_img,
                "state": curr_obs["joint_positions"],
                "prompt": args.prompt,
            }

            log.info("[green]Policy infer start.[/green]")
            action_from_policy = policy.infer(request_data)
            log.info("[green]Policy infer finish.[/green]")

            # 和 single_franka 一致：速度 -> 位置，夹爪反向
            current_joint_positions = curr_obs["joint_positions"]
            clipped_velocity_action = np.clip(action_from_policy, -2.0, 2.0)

            # 加动作噪声（作用在速度上）
            if args.action_noise > 0:
                if args.action_noise_type == "uniform" and action_noise is not None:
                    clipped_velocity_action = clipped_velocity_action + action_noise
                else:
                    clipped_velocity_action = apply_action_noise(
                        clipped_velocity_action,
                        args.action_noise_type,
                        args.action_noise,
                        salt_pepper_probability=args.salt_pepper_probability,
                        impulse_probability=args.impulse_probability,
                    )

            target_joint_positions = current_joint_positions + clipped_velocity_action / args.control_hz
            # 处理夹爪：与你现有代码保持一致
            target_joint_positions[7] = 1 - target_joint_positions[7]

            log.info(f"[green]Current joint positions: {current_joint_positions}[/green]")
            log.info(f"[green]Action for env (target positions): {target_joint_positions}[/green]")

            env.step(target_joint_positions)

            # TODO：这里的 done / success 判据需要按任务定义
            # - 根据 ee pose 距离目标位置阈值判断
            # - 或人工通过某个开关/键盘输入在外部写一个标志文件
            # ===== 键盘判定 episode 结束 / 成功 =====
            done = False
            # 默认不成功；按 B 视为成功并结束
            success_flag = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    # 关闭窗口也视为优雅退出
                    shutdown_requested = True
                    done = True
                    break
                if event.type == pygame.KEYDOWN:
                    # 按 B：任务成功，结束本 episode
                    if event.key == pygame.K_b:
                        log.info("[yellow]Received key 'B' -> mark episode as SUCCESS and terminate.[/yellow]")
                        success_flag = True
                        done = True
                        break
                    # 可选：按 N 表示失败结束
                    if event.key == pygame.K_n:
                        log.info("[yellow]Received key 'N' -> mark episode as FAIL and terminate.[/yellow]")
                        success_flag = False
                        done = True
                        break

            elapsed_time = time.time() - start_time
            sleep_time = control_period - elapsed_time
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                log.warning(
                    f"Loop took {elapsed_time:.4f}s, "
                    f"longer than desired {control_period:.4f}s."
                )

            if done:
                break

            t += 1

        total_episodes += 1
        if success_flag:
            total_successes += 1

        log.info(
            f"[REAL] Episode {ep + 1}: success={success_flag}, "
            f"total_success_rate={total_successes / total_episodes * 100:.1f}%"
        )
        log_f.write(
            f"Episode {ep + 1}: success={success_flag}, "
            f"total_success_rate={total_successes / total_episodes * 100:.1f}%\n"
        )
        log_f.flush()

        if args.use_wandb:
            wandb.log(
                {
                    "real/episode_success": float(success_flag),
                    "real/episodes": total_episodes,
                    "real/successes": total_successes,
                    "real/success_rate": total_successes / total_episodes,
                }
            )

    log.info("[REAL] Eval finished.")
    log_f.close()
    if args.use_wandb:
        wandb.log(
            {
                "real/total_success_rate": total_successes / max(total_episodes, 1),
                "real/total_episodes": total_episodes,
            }
        )
        wandb.save(log_file_path)


if __name__ == "__main__":
    # 信号处理
    signal.signal(signal.SIGINT, graceful_shutdown_handler)
    signal.signal(signal.SIGTERM, graceful_shutdown_handler)
    main()
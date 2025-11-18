import collections  # 导入 collections，用于双端队列等容器

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 设置 HuggingFace 镜像加速地址
import sys
import dataclasses
import time
from dataclasses import dataclass  # 从 dataclasses 导入 dataclass 装饰器
from pathlib import Path  # 用于处理文件路径
from typing import Optional, Union  # 类型标注：可选类型和联合类型

import draccus  # 配置解析库，类似于 argparse / hydra 的封装
import numpy as np  # 数值计算库
import tqdm  # 进度条显示
from libero.libero import benchmark  # LIBERO 基准任务库

from openpi_client import image_tools  # openpi 的图像工具模块

import wandb  # Weights & Biases 日志记录库
from datetime import datetime  # 时间日期
import json  # 读写 JSON

# Append current directory so that interpreter can find experiments.robot
# 将当前目录加入搜索路径（这里注释说明，但实际 append 在别处）

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]  # LIBERO 的占位/空动作：6 维为 0，最后一维为 -1（通常是夹爪开合）
LIBERO_ENV_RESOLUTION = 256  # LIBERO 环境默认图像分辨率为 256

from libero_utils import (
    get_libero_env,       # 获取 LIBERO 环境和任务描述
    quat2axisangle,       # 四元数转轴角表示
    save_rollout_video,   # 保存回放视频
    set_seed_everywhere,  # 统一设置随机种子
)
from openpi.policies import policy as _policy  # 引入 openpi 的 policy 模块（这里别名为 _policy，当前文件未直接使用）
from openpi.policies import policy_config as _policy_config  # openpi 的 policy 配置（当前文件未直接使用）
from openpi.training import config as _config  # openpi 训练配置模块（当前文件未直接使用）

from pi_utils import (
    create_policy,  # 针对 pi0 的 policy 构造函数：加载 checkpoint 并返回可以 infer 的 policy 对象
)

from policies.action_noise_utils import (
    generate_uniform_action_noise,  # 生成均匀分布动作噪声
    apply_action_noise              # 对动作施加各种类型的噪声
)

from policies.visual_noise_utils import (
    apply_visual_noise,         # 对图像施加视觉噪声
    generate_fixed_noise_params # 预生成在一整局中固定的噪声参数（如平移、旋转、颜色 jitter 等）
)

DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")  # 当前时间字符串，用于 run_id 等


@dataclass  # 使用 dataclass 定义配置类，自动生成 __init__ 等
class GenerateConfig:
    # fmt: off  # 关闭格式化工具对该块代码的自动格式化

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openpi"                    # Model family
    # 模型家族类别，这里固定为 "openpi"，表示使用 openpi/pi0 作为策略骨干

    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path
    # 预训练模型的 checkpoint 路径（字符串或 Path）

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    # 是否以 8bit 量化方式加载模型（仅针对 OpenVLA，有关 pi0 时一般为 False）

    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization
    # 是否以 4bit 量化方式加载模型（仅针对 OpenVLA）

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    # 是否在推理时做中心裁剪（如果训练时使用了随机裁剪增强，则推理时通常需要 center crop）

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = "libero_spatial"          # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    # LIBERO 任务套件名称，可选：libero_spatial / libero_object / libero_goal / libero_10 / libero_90 等

    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    # 每个 episode 开始时，需要等待多少步让场景中的物体稳定（防止刚 reset 时物体还在下落）

    num_trials_per_task: int = 50                    # Number of rollouts per task
    # 每个任务要跑多少次 rollout / episode，用于统计成功率

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add in run ID for logging
    # 额外的备注信息，会拼进 run_id，方便区分不同实验

    logging_dir: str = "./results"          # Directory for eval logs
    # 日志与结果输出目录（包含视频、txt 统计文件等）

    

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    # 是否使用 Weights & Biases 进行远程日志记录

    wandb_project: str = "YOUR_WANDB_PROJECT"        # Name of W&B project to log to (use default!)
    # W&B 项目名称

    wandb_entity: str = "YOUR_WANDB_ENTITY"          # Name of entity to log under
    # W&B entity 名称（团队 / 用户）

    seed: int = 7                                    # Random Seed (for reproducibility)
    # 随机种子，保证重复实验可复现
    
    # fmt: on  # 重新打开格式化

    resize_size: int = 224
    # 将环境图像 resize 到的目标分辨率（宽高），此处为 224×224

    replan_steps: int = 5
    # 每隔多少步重新调用一次模型 infer，得到下一段 action chunk（replan 周期）

    action_noise: float = 0
    # 动作噪声强度（幅度）；为 0 时不加动作噪声

    action_noise_type: str = "uniform"  # noise type: uniform, gaussian, constant, salt_pepper, impulse
    # 动作噪声类型：均匀( uniform ) / 高斯( gaussian ) / 常量( constant ) / 椒盐( salt_pepper ) / 冲击( impulse )

    salt_pepper_probability: float = 0.1
    # 动作椒盐噪声中，每个动作维度被置为盐/椒值的概率

    impulse_probability: float = 0.05
    # 冲击噪声中，每个动作维度被施加大幅脉冲的概率

    obs_noise: int = 0
    # 观测噪声强度；为 0 时不对图像加入噪声

    obs_noise_type: str = "gaussian"  # noise type: gaussian, salt_pepper, blur, image_shift, image_rotation, enhanced_color_jitter
    # 观测噪声类型：高斯 / 椒盐 / 模糊 / 图像平移 / 旋转 / 增强版颜色抖动 等

    obs_salt_pepper_probability: float = 0.1
    # 图像椒盐噪声的像素扰动概率

    obs_blur_kernel_size: int = 5
    # 模糊噪声的卷积核大小

    obs_blur_sigma: float = 1.0
    # 高斯模糊的标准差

    obs_image_shift_ratio: float = 0.1
    # 图像平移噪声中，最大平移比例（相对图像尺寸）

    obs_image_rotation_angle: float = 30.0
    # 图像旋转噪声中，最大旋转角度（度数）

    obs_enhanced_color_jitter_factor: float = 3.0
    # 颜色抖动增强的强度上限因子
    
    force_basic_magnitude: float = 0.0
    # 外力扰动的基本力大小（为 0 表示不施加外力）

    force_basic_direction: str = ""
    # 外力施加的方向（字符串，具体解释由 env 实现决定；空字符串时可随机）

    force_basic_duration: int = 2
    # 外力施加持续的时间步数

    force_random: bool = True
    # 是否随机采样外力的方向/强度/持续时间

    force_freq: int = 0
    # （未直接在此脚本用到）外力施加频率参数，具体使用依赖 env 或额外逻辑

    force_freq_range: int = 0
    # 外力施加频率的随机范围（用于生成区间）

    force_magnitude_range: float = 0.5
    # 外力幅度的相对浮动比例（例如 0.5 表示在 [0.5x, 1.5x] 区间随机）

    force_duration_range: int = 1
    # 外力持续时间的正负浮动步数（例如 1 表示在 [T-1, T+1] 中采样）

    prompt_file: str = "original"
    # 任务文字 prompt 的文件路径；为 "original" 表示使用 LIBERO 自带的原始描述

    
    light_intensity: float = 1.0
    # 光源初始强度

    light_intensity_range: float = 0.0
    # 光源强度变化的范围（用于 Gamma 分布采样）

    light_angle: float = 0.785
    # 光源角度（弧度，约等于 45 度）

    light_change_freq: int = 0
    # 多久（多少步）更换一次光照设置；为 0 表示不主动更换

    light_freq_range: float = 1
    # 光照变化的频率随机浮动范围

    light_random: bool = True
    # 是否随机改变光照参数（强度 & 方向），否则按确定规则变化
    
@draccus.wrap()  # 使用 draccus 自动将命令行参数解析到 GenerateConfig，并调用该函数
def eval_libero(cfg: GenerateConfig) -> None:
    # 评估函数，主入口：在 LIBERO 环境上用 openpi/pi0 策略进行多任务、多 episode 评估

    assert cfg.pretrained_checkpoint is not None, "cfg.pretrained_checkpoint must not be None!"
    # 确保必须提供预训练 checkpoint 路径

    if "image_aug" in cfg.pretrained_checkpoint:
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"
        # 如果 checkpoint 名称中包含 image_aug，说明训练时使用了图像增强，这里要求推理时启用 center_crop

    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"
    # 对 OpenVLA：不能同时使用 8bit 和 4bit 量化

    # Set random seed
    set_seed_everywhere(cfg.seed)
    # 设置所有相关库的随机种子，保证可复现

 
    # Load policy
    policy = create_policy(cfg.pretrained_checkpoint)
    # 加载策略：使用 pi_utils.create_policy 从 checkpoint 创建 pi0 policy 对象
    # 得到的 policy 提供 infer(element) 接口，返回包含 "actions" 的字典

    # Initialize local logging
    run_id = f"{cfg.task_suite_name}-{cfg.model_family}-{DATE_TIME}"
    # 生成 run_id：包含任务套件名、模型家族名、当前时间

    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"
        # 如果配置中提供额外备注，将其附加到 run_id 后

    local_log_dir = os.path.join(cfg.logging_dir, "logs")        # Local directory for eval logs
    # 本地日志目录，如 ./results/logs

    os.makedirs(local_log_dir, exist_ok=True)
    # 创建日志目录（如果不存在）

    local_log_filepath = os.path.join(local_log_dir, run_id + ".txt")
    # 日志文件路径，例如 ./results/logs/libero_spatial-openpi-时间戳.txt

    log_file = open(local_log_filepath, "w")
    # 打开日志文件，用于写入评估过程信息

    print(f"Logging to local log file: {local_log_filepath}")
    # 打印日志文件路径到控制台

    # Initialize Weights & Biases logging as well
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )
        # 如果启用 wandb，则初始化 wandb 运行，指定 entity、project 和 run 名称

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    # 从 LIBERO 的 benchmark 模块获取任务套件字典

    task_suite = benchmark_dict[cfg.task_suite_name]()
    # 根据配置的 task_suite_name 实例化对应的任务套件

    num_tasks_in_suite = task_suite.n_tasks
    # 该任务套件中包含的任务数量

    print(f"Task suite: {cfg.task_suite_name}")
    log_file.write(f"Task suite: {cfg.task_suite_name}\n")
    # 打印并记录所用的任务套件名称

    if cfg.prompt_file != "original":
        with open(cfg.prompt_file, "r") as f:
            prompts = json.load(f)
        # 如果使用自定义 prompt 文件，则从 JSON 中加载各个任务的替换文本描述

    # Start evaluation
    total_episodes, total_successes = 0, 0
    # 初始化全局累计 episode 数和成功数

    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        # 遍历该任务套件中的所有任务，用 tqdm 显示进度条

        # Get task
        task = task_suite.get_task(task_id)
        # 获取当前任务对象

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)
        # 获取该任务预定义的初始状态集合（每个 episode 对应一个初始状态）

        # Initialize LIBERO environment and task description
        env, task_description = get_libero_env(task, cfg.model_family, resolution=256)
        # 根据任务和模型类型初始化 LIBERO 环境，同时返回文字任务描述
        # resolution=256 为环境渲染图像分辨率

        
        if cfg.prompt_file != "original":
            # 如果使用自定义 prompt 文件，则尝试为当前任务替换任务描述
            if cfg.task_suite_name in prompts and task_id < len(prompts[cfg.task_suite_name]):
                modified_task_description = prompts[cfg.task_suite_name][task_id]["new_prompt"]
                # 从 JSON 中取出该任务对应的新 prompt

                if not modified_task_description:
                    print(f"Error: Task {task_id} has an empty new_prompt, using original task description.")
                    log_file.write(f"Warning: Task {task_id} has an empty new_prompt, using original task description.\n")
                    # 如果 new_prompt 为空，发出警告并使用原始描述

                else:
                    print(f"Using modified task description: \n\t{task_description}->\n\t{modified_task_description}")
                    log_file.write(f"Using modified task description: \n\t{task_description}->\n\t{modified_task_description}\n")
                    task_description = modified_task_description
                    # 否则将任务描述替换为新 prompt

            else:
                print(f"Error: Suite {cfg.task_suite_name} task {task_id} has no prompt in {cfg.prompt_file}, using original task description.")
                # 如果 JSON 中没有对应条目，则打印错误信息，继续使用原始描述
                
        save_path = os.path.join(cfg.logging_dir, task_description)
        # 为当前任务创建一个结果保存目录（名称为任务描述字符串）

        if not os.path.exists(save_path):
            os.makedirs(save_path)
            # 如目录不存在，则创建

        # Start episodes
        task_episodes, task_successes = 0, 0
        # 初始化当前任务的 episode 数和成功数

        for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
            # 针对当前任务，循环多次 episode，进行多次评估

            now = datetime.now()
            formatted_time = now.strftime("%Y-%m-%d %H:%M:%S")
            # 获取当前时间，格式化为人类可读字符串

            print(f"\nTime: {formatted_time}")
            print(f"Task: {task_description}")
            log_file.write(f"\nTime: {formatted_time}\n")
            log_file.write(f"Task: {task_description}\n")
            # 打印并记录当前时间和任务描述

            # Reset environment
            env.reset()
            # 重置环境到默认状态

            if cfg.light_change_freq != 0:
                env.set_lighting(intensity=cfg.light_intensity, angle=cfg.light_angle)
                # 如果配置了光照变化频率，则在 episode 开始时设置初始光照参数

            action_plan = collections.deque()
            # 动作计划队列：存储模型一次 infer 出来的一系列 action，然后每步 pop 一个

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])
            # 将环境设置到该 episode 对应的初始状态，并返回初始观测 obs

            # Setup
            t = 0
            # 当前时间步

            t_last_light = 0
            # 上一次改变光照的时间步（当前代码中未直接使用）

            t_next_light = max(cfg.light_change_freq, cfg.num_steps_wait+1)
            # 下次改变光照的时间步：至少要等过了 num_steps_wait 之后；若频率为 0，此值为 num_steps_wait+1，但后续不会触发

            replay_images = []
            # 当前 episode 的视觉回放帧列表，用于之后保存视频

            if cfg.task_suite_name == "libero_spatial" or cfg.task_suite_name == "libero_spatial_object":
                max_steps = 220  # longest training demo has 193 steps
                # 如果是 spatial 套件，最多执行 220 步（大于训练中最长 demo 步数）

            elif cfg.task_suite_name == "libero_object" or cfg.task_suite_name == "libero_object_object":
                max_steps = 280  # longest training demo has 254 steps
                # object 套件最大步数：280

            elif cfg.task_suite_name == "libero_goal" or cfg.task_suite_name == "libero_goal_object":
                max_steps = 300  # longest training demo has 270 steps
                # goal 套件最大步数：300

            elif cfg.task_suite_name == "libero_10":
                max_steps = 520  # longest training demo has 505 steps
                # libero_10 套件最大步数：520

            elif cfg.task_suite_name == "libero_90":
                max_steps = 400  # longest training demo has 373 steps
                # libero_90 套件最大步数：400
                
            t_next_force = np.random.randint(40, 50)
            # 下次施加外力的时间步，在 40~50 步之间随机采样

            print(f"Starting episode {task_episodes+1}...")
            log_file.write(f"Starting episode {task_episodes+1}...\n")            
            # 打印并记录当前任务内第几个 episode

            # Pre-generate fixed parameters for noise types that need them
            fixed_noise_params = {}
            # 存放在整个 episode 中保持不变的噪声参数（例如固定的平移量、旋转角度等）

            if cfg.obs_noise > 0:
                # 只有在观测噪声强度大于 0 时才需要生成

                fixed_param_noise_types = ["image_shift", "image_rotation", "enhanced_color_jitter", "blur", "mask_noise", "image_occlusion"]
                # 这些噪声类型需要在 episode 级别预生成固定参数

                
                if cfg.obs_noise_type in fixed_param_noise_types:
                    image_shape = (cfg.resize_size, cfg.resize_size, 3)
                    # 预期的图像形状：224×224×3

                    episode_fixed_params = generate_fixed_noise_params(
                        cfg.obs_noise_type,
                        image_shape,
                        max_shift_ratio=cfg.obs_image_shift_ratio,
                        max_angle=cfg.obs_image_rotation_angle,
                        max_factor=cfg.obs_enhanced_color_jitter_factor
                    )
                    # 根据噪声类型和图像尺寸生成本 episode 用的固定噪声参数（例如平移量、旋转角度、颜色抖动参数等）

                    fixed_noise_params.update(episode_fixed_params)
                    # 更新到 fixed_noise_params 字典中

            # Generate uniform noise for backward compatibility
            if cfg.action_noise_type == "uniform":
                # 如果动作噪声类型为 uniform，则预先生成一份固定的均匀噪声（用于向后兼容旧写法）

                action_noise = generate_uniform_action_noise(
                    cfg.action_noise,
                    np.array(LIBERO_DUMMY_ACTION).shape
                )
                # 生成与 LIBERO_DUMMY_ACTION 形状一致的动作噪声张量

            else:
                action_noise = None
                # 对于其他噪声类型，不预先生成固定噪声，每步根据类型动态生成

            
            while t < max_steps + cfg.num_steps_wait:
                # 主循环：从 t=0 开始，最多执行 max_steps+num_steps_wait 步

                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    # 重要：一开始的若干步只让环境空运行，让物体稳定下落，不进行策略控制

                    if t < cfg.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        # 前 num_steps_wait 步，环境始终执行 dummy action

                        t += 1
                        continue
                        # 不进行观测处理和模型调用，直接进入下一步
                    
                    if cfg.light_change_freq != 0 and t == t_next_light:
                        # 如果设置了光照变化频率，并且当前步到达下一个光照变化时间

                        light_interval = np.random.randint(
                            cfg.light_change_freq - cfg.light_freq_range,
                            cfg.light_change_freq + cfg.light_freq_range
                        )
                        # 在 [freq - range, freq + range] 中随机一个下次光照变化间隔

                        t_next_light += light_interval
                        # 更新下次改变光照的时间步
                        
                        if cfg.light_random:
                            # Use Gamma distribution for light intensity variation
                            # 使用 Gamma 分布对光照强度做随机扰动

                            expected_value = 1.0
                            variance = cfg.light_intensity_range
                            scale = variance / expected_value
                            shape = expected_value / scale
                            gamma_sample = np.random.gamma(shape=shape, scale=scale)
                            # 按指定 shape / scale 采样 Gamma 分布，得到强度因子

                            new_intensity = cfg.light_intensity * gamma_sample
                            new_intensity = max(0.01, new_intensity)
                            # 新强度为原强度乘以采样值，并保证不小于 0.01
                            
                            new_angle = np.random.uniform(0, 2*np.pi) 
                            # 光照角度在 [0, 2π] 中随机采样
                            
                        else:
                            new_intensity = cfg.light_intensity
                            # 若非随机模式，则始终使用配置的固定强度

                            new_angle = cfg.light_angle + t/max_steps * np.pi
                            # 角度会随时间线性变化，最大变化 π 弧度

                        env.set_lighting(intensity=new_intensity, angle=new_angle)
                        # 在环境中设置新的光照强度和角度

                        print(f"Changed lighting at step {t}: intensity={new_intensity}, angle={new_angle}")
                        log_file.write(f"Changed lighting at step {t}: intensity={new_intensity}, angle={new_angle}\n")
                        # 打印并记录光照变化信息
                        
                        
                    # Apply external force
                    if cfg.force_basic_magnitude > 0 and t == t_next_force:
                        # 若配置了非零的外力大小，并到达应施加外力的时间步，则开始施加外力

                        if cfg.force_random:
                            # 随机模式：在一定范围内随机采样外力大小和持续时间

                            force_mag = np.random.uniform(
                                cfg.force_basic_magnitude * (1 - cfg.force_magnitude_range),
                                cfg.force_basic_magnitude * (1 + cfg.force_magnitude_range)
                            )
                            # 外力大小在 [基本大小*(1-范围), 基本大小*(1+范围)] 中随机

                            
                            force_dir = None
                            # 外力方向交由 env 内部随机决定（None）

                            force_duration = np.random.randint(
                                cfg.force_basic_duration - cfg.force_duration_range,
                                cfg.force_basic_duration + cfg.force_duration_range
                            )
                            # 持续时间在 [基本持续步 - 范围, 基本持续步 + 范围] 中随机

                            force_duration = max(1, force_duration)
                            # 至少持续 1 个时间步

                        else:
                            force_mag = cfg.force_basic_magnitude
                            force_dir = cfg.force_basic_direction
                            force_duration = cfg.force_basic_duration
                            # 非随机模式：使用配置的固定外力大小、方向和持续时间
                        
                        env.apply_external_force(
                            force_magnitude=force_mag,
                            force_direction=force_dir,
                            force_duration=force_duration
                        )
                        # 在环境中施加外力（具体由环境实现决定作用部位等）

                        print(f"Applied external force at step {t}: magnitude={force_mag}, direction={force_dir}, duration={force_duration}")
                        log_file.write(f"Applied external force at step {t}: magnitude={force_mag}, direction={force_dir}, duration={force_duration}\n")
                        # 打印并记录外力施加信息
                    
                    
                    if cfg.force_basic_magnitude > 0:
                        env.update_external_force()
                        # 若启用了外力，则在每一步调用 update_external_force 让环境更新外力作用状态
                    

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    # 获取预处理后的图像；重要：进行 180 度翻转，以匹配训练时的预处理方式

                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    # 从观测中取 agentview 图像，并上下/左右翻转（相当于旋转 180 度）

                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    # 取机器人手眼相机图像，同样翻转

                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, cfg.resize_size, cfg.resize_size)
                    )
                    # 将 agentview 图像等比例缩放并填充到指定尺寸（224×224），然后转成 uint8

                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, cfg.resize_size, cfg.resize_size)
                    )
                    # 对手眼图像做同样的 resize 和类型转换

                    if cfg.obs_noise > 0:
                        # 若配置了观测噪声，则对图像施加视觉噪声

                        img = apply_visual_noise(
                            img, 
                            cfg.obs_noise_type, 
                            cfg.obs_noise,
                            salt_pepper_probability=cfg.obs_salt_pepper_probability,
                            kernel_size=cfg.obs_blur_kernel_size,
                            sigma=cfg.obs_blur_sigma,
                            max_shift_ratio=cfg.obs_image_shift_ratio,
                            max_angle=cfg.obs_image_rotation_angle,
                            max_factor=cfg.obs_enhanced_color_jitter_factor,

                            fixed_params=fixed_noise_params
                        )
                        # 对 agentview 图像应用指定类型和强度的噪声，必要时使用预生成的 fixed_params

                        wrist_img = apply_visual_noise(
                            wrist_img, 
                            cfg.obs_noise_type, 
                            cfg.obs_noise,
                            salt_pepper_probability=cfg.obs_salt_pepper_probability,
                            kernel_size=cfg.obs_blur_kernel_size,
                            sigma=cfg.obs_blur_sigma,
                            max_shift_ratio=cfg.obs_image_shift_ratio,
                            max_angle=cfg.obs_image_rotation_angle,
                            max_factor=cfg.obs_enhanced_color_jitter_factor,

                            fixed_params=fixed_noise_params
                        )
                        # 对手眼图像同样施加噪声
                    

                    # Save preprocessed image for replay video
                    replay_images.append(img)
                    # 将当前处理后的 agentview 图像保存到 replay 缓存，用于之后生成回放视频

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # 如果 action_plan 队列为空，说明上一段动作序列已经执行完，需要重新调用模型规划新的 action chunk

                        # Prepare observations dict
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(task_description),
                        }
                        # 准备传给 policy.infer 的输入字典：
                        # - "observation/image": 处理后的 agentview 图像
                        # - "observation/wrist_image": 处理后的手眼图像
                        # - "observation/state": eef 位置 + 姿态(轴角) + 夹爪位置 拼接成状态向量
                        # - "prompt": 文本任务描述字符串

                        # Query model to get action
                        action_chunk = policy.infer(element)["actions"]
                        # 调用策略模型的 infer 接口，得到一个包含多步动作的序列（action_chunk）

                        assert (
                            len(action_chunk) >= cfg.replan_steps
                        ), f"We want to replan every {cfg.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        # 保证模型返回的动作序列长度不小于 replan_steps，否则报错

                        action_plan.extend(action_chunk[: cfg.replan_steps])
                        # 只取前 replan_steps 个动作放入 action_plan 队列，后续步骤每一步弹出一个

                    action = action_plan.popleft()
                    # 从动作队列中取出当前步要执行的动作
                    
                    if cfg.action_noise > 0:
                        # 如果配置了动作噪声，则对该动作施加噪声

                        if cfg.action_noise_type == "uniform" and action_noise is not None:
                            action = action + action_noise
                            # 若为 uniform 类型，并且预先生成了固定噪声，则直接将 action 与 uniform 噪声相加

                        else:
                            action = apply_action_noise(
                                action, 
                                cfg.action_noise_type, 
                                cfg.action_noise,
                                salt_pepper_probability=cfg.salt_pepper_probability,
                                impulse_probability=cfg.impulse_probability
                            )
                            # 否则使用 action_noise_utils.apply_action_noise 按照噪声类型和强度逐步生成噪声并施加

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    # 在环境中执行当前动作（转成 Python list），获取下一步观测、奖励、结束标志和 info
                    
                    if done:
                        # 如果任务已经完成（或失败导致 done=True）

                        env.clear_external_force()
                        # 清除环境中可能还在生效的外力

                        task_successes += 1
                        total_successes += 1
                        # 当前任务成功数、全局成功数分别加一

                        break
                        # 跳出当前 episode 的 while 循环，进入下一个 episode 或任务

                    t += 1
                    # 如果未 done，则时间步 +1，继续循环

                except Exception as e:
                    # 如果在执行过程中发生任何异常

                    env.clear_external_force()
                    # 清除外力

                    print(f"Caught exception: {e}")
                    log_file.write(f"Caught exception: {e}\n")
                    # 打印并记录异常信息

                    break
                    # 中止当前 episode

            task_episodes += 1
            total_episodes += 1
            # 当前任务 episode 计数 +1，全局 episode 计数 +1

            success = "success" if done else "failure"
            # 根据 done 标志判断该 episode 是否成功

            # Save a replay video of the episode
            save_rollout_video(
                replay_images, task_episodes, success=success, save_path=save_path, log_file=log_file
            )
            # 将该 episode 的所有视觉帧保存为视频文件，并记录成功/失败信息到日志

            # Log current results
            print(f"Success: {done}")
            print(f"# episodes completed so far: {total_episodes}")
            print(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
            # 打印当前 episode 的成功情况、累计 episode 数及全局成功率

            log_file.write(f"Success: {done}\n")
            log_file.write(f"# episodes completed so far: {total_episodes}\n")
            log_file.write(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n")
            log_file.flush()
            # 同样将其写入日志文件并刷新

            result_path = os.path.join(save_path, "task_result.txt")
            with open(result_path, "w") as file:
                file.write(f"{int(task_episodes)} {int(task_successes)} {float(task_successes) / float(task_episodes)}\n")
            # 在该任务目录下写入 task_result.txt，记录当前任务的 episode 数、成功数和成功率

            total_result_path = os.path.join(cfg.logging_dir, "total_result.txt")
            with open(total_result_path, "w") as file:
                file.write(f"{int(total_episodes)} {int(total_successes)} {float(total_successes) / float(total_episodes)}\n")
            # 在总 logging_dir 下写入 total_result.txt，记录所有任务的总 episode 数、总成功数及全局成功率
        
        # Log final results
        print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        print(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
        # 当前任务结束后，打印该任务的成功率和全局成功率

        log_file.write(f"Current task success rate: {float(task_successes) / float(task_episodes)}\n")
        log_file.write(f"Current total success rate: {float(total_successes) / float(total_episodes)}\n")
        log_file.flush()
        # 将上述结果写入日志文件

        if cfg.use_wandb:
            wandb.log(
                {
                    f"success_rate/{task_description}": float(task_successes) / float(task_episodes),
                    f"num_episodes/{task_description}": task_episodes,
                }
            )
            # 如开启 wandb，则向 wandb 记录当前任务的成功率和 episode 数

    # Save local log file
    log_file.close()
    # 所有任务结束后关闭本地日志文件

    # Push total metrics and local log file to wandb
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": float(total_successes) / float(total_episodes),
                "num_episodes/total": total_episodes,
            }
        )
        # 向 wandb 记录总的成功率和 episode 总数

        wandb.save(local_log_filepath)
        # 将本地日志文件上传到 wandb 保存


if __name__ == "__main__":
    eval_libero()
    # 若直接运行该脚本，则调用 eval_libero，draccus 会自动解析命令行填充 GenerateConfig
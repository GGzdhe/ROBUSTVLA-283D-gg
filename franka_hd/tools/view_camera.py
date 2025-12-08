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
from teleop.cameras.display_camera import MultiViewDisplay


import dataclasses
import jax
from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi_client import action_chunk_broker, image_tools

import pygame
import numpy as np
import multiprocessing as mp
import time
from typing import List, Tuple, Optional
import queue # 导入 queue 模块以捕获特定的异常


class MultiViewDisplayPygame:
    """
    一个用于在独立进程中显示多个相机画面的类（Pygame版本）。
    该版本使用 Pygame 作为显示后端，以提高在复杂环境中的稳定性和兼容性。
    """
    def __init__(self, window_width: int, window_height: int, shape: Tuple[int, int]):
        """
        初始化显示类。

        :param window_width: 显示窗口的总宽度。
        :param window_height: 显示窗口的总高度。
        :param shape: 一个(rows, cols)元组，指定画面的网格排列方式。
        """
        self.window_width = window_width
        self.window_height = window_height
        self.rows, self.cols = shape
        self.num_screens = self.rows * self.cols

        self.cell_width = self.window_width // self.cols
        self.cell_height = self.window_height // self.rows

        self.queue = mp.Queue(maxsize=2)
        
        # daemon=True 保证主进程退出时，显示子进程也会被强制终止
        self.display_process = mp.Process(target=self._run_pygame_loop, daemon=True)
        self.display_process.start()

    def _run_pygame_loop(self):
        """
        子进程执行的函数，负责创建Pygame窗口和渲染画面。
        """
        pygame.init()
        screen = pygame.display.set_mode((self.window_width, self.window_height))
        pygame.display.set_caption("Multi-Camera View (Pygame)")
        
        # 加载一个用于渲染文本的默认字体
        font = pygame.font.SysFont("sans", 30)
        
        # 初始化黑色画面和空文本
        current_frames = self._generate_black_frames()
        current_texts = [''] * self.num_screens
        
        running = True
        while running:
            # 1. 处理窗口事件，例如关闭按钮
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            
            # 2. 从队列中获取最新的图像数据
            try:
                data = self.queue.get_nowait()
                if data is None: # 收到停止信号
                    running = False
                    continue
                current_frames, current_texts = data
            except queue.Empty:
                pass # 队列为空，继续显示上一帧

            # 3. 在屏幕上渲染所有画面
            screen.fill((0, 0, 0)) # 用黑色清空屏幕

            for i, frame in enumerate(current_frames):
                if i >= self.num_screens:
                    break

                # --- 核心改动：将 NumPy (RGB) 数组转换为 Pygame Surface ---
                # Pygame 的坐标系与 NumPy 不同，需要转换轴
                frame_surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
                # -----------------------------------------------------------

                # 调整图像大小以适应网格单元
                scaled_surface = pygame.transform.scale(frame_surface, (self.cell_width, self.cell_height))
                
                # 在缩放后的 Surface 上绘制文本
                text_to_display = current_texts[i] if i < len(current_texts) else ""
                if text_to_display:
                    y_offset = 20
                    for line in text_to_display.split('\n'):
                        text_surface = font.render(line, True, (0, 255, 0)) # 绿色文本
                        scaled_surface.blit(text_surface, (15, y_offset))
                        y_offset += font.get_height() + 5

                # 计算该画面在窗口中的位置
                row_idx = i // self.cols
                col_idx = i % self.cols
                x_pos = col_idx * self.cell_width
                y_pos = row_idx * self.cell_height
                
                # 将最终的画面“blit”（复制）到屏幕上
                screen.blit(scaled_surface, (x_pos, y_pos))

            # 4. 更新整个显示
            pygame.display.flip()
        
        pygame.quit()

    def _generate_black_frames(self) -> List[np.ndarray]:
        """生成用于初始化的黑色画面列表。"""
        # 注意：NumPy 数组的 shape 是 (height, width, channels)
        black_frame = np.zeros((self.cell_height, self.cell_width, 3), dtype=np.uint8)
        return [black_frame.copy() for _ in range(self.num_screens)]

    def update(self, frames: List[np.ndarray], texts: Optional[List[str]] = None):
        """非阻塞地更新要显示的画面和文本。"""
        if not self.display_process.is_alive():
            return
        
        if texts is None:
            texts = [''] * len(frames)
            
        # 如果队列已满，先丢弃旧的帧数据，再放入新的，确保画面实时
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
        
        try:
            # 使用非阻塞放入，以防万一
            self.queue.put_nowait((frames, texts))
        except queue.Full:
            pass

    def stop(self):
        """停止显示子进程。"""
        print("Stopping display process...")
        if self.display_process and self.display_process.is_alive():
            try:
                self.queue.put(None, timeout=0.1)  # 发送停止信号
                self.display_process.join(timeout=2)  # 等待进程优雅退出
            except queue.Full:
                pass
            
            if self.display_process.is_alive():
                print("Display process did not shut down gracefully. Terminating.")
                self.display_process.terminate()
        print("Display process stopped.")


if __name__ == '__main__':
    # --- 关键：为了跨平台兼容性，尤其是在使用 Pygame 时，推荐设置 'spawn' ---
    mp.set_start_method('spawn', force=True)

    # --- 使用示例 ---
    WINDOW_W, WINDOW_H = 1280, 720
    GRID_SHAPE = (1, 2)
    NUM_CAMERAS = GRID_SHAPE[0] * GRID_SHAPE[1]

    display = MultiViewDisplayPygame(window_width=WINDOW_W, window_height=WINDOW_H, shape=GRID_SHAPE)
    print("Display process started. Close the Pygame window or press Ctrl+C to exit.")
    time.sleep(1) # 等待窗口启动

    frame_counter = 0
    try:
        # 只要显示进程还在运行，主循环就继续
        while display.display_process.is_alive():
            new_frames = []
            texts_for_display = []

            # --- 模拟生成 RGB 格式的图像 ---
            # 第一个画面：红色 (在RGB中，R=255, G=0, B=0)
            frame1_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            frame1_rgb[:, :, 0] = 220 # R channel
            new_frames.append(frame1_rgb)
            texts_for_display.append(f"Source 1 (Red)\nFrame: {frame_counter}")

            if NUM_CAMERAS > 1:
                # 第二个画面：蓝色 (在RGB中，R=0, G=0, B=255)
                frame2_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
                frame2_rgb[:, :, 2] = 220 # B channel
                new_frames.append(frame2_rgb)
                texts_for_display.append(f"Source 2 (Blue)\nFrame: {frame_counter}")

            # 传入的是 RGB 图像列表
            display.update(new_frames, texts_for_display)
            
            print(f"Main process: Updated with frame {frame_counter}", end='\r')
            frame_counter += 1
            
            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nCaught KeyboardInterrupt, cleaning up.")
    finally:
        display.stop()
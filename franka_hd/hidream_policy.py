import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

def make_droid_example() -> dict:
    """Creates a random input example for the Droid policy."""
    return {
        "observation/base_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/left_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/right_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.random.rand(16),
        "observation/gripper_position": np.random.rand(2),
        "actions": np.random.rand(16),
        "prompt": "prompt",
    }
def _parse_image(image) -> np.ndarray:
    """
    一个辅助函数，确保图像是 (H, W, C) 格式的 uint8 类型。
    这个函数与 DROID 版本相同，功能通用，无需修改。
    """
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class FrankaHDInputs(transforms.DataTransformFn):
    """
    为 Franka 双臂（Franka-HD）数据集定制的输入转换器。
    它负责将数据采集脚本中的原始数据格式，转换成模型期望的输入格式。
    """
    # 决定了图像如何被打包。
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # 1. 状态向量拼接
        # state = np.concatenate([data["state"], data["observation/joint_velocities"]], axis=0)
        state = data["state"]
        # 2. 图像解析和映射
        left_wrist_image = _parse_image(data["observation/left_image"])
        right_wrist_image = _parse_image(data["observation/right_image"])
        base_1_image = _parse_image(data["observation/base_image"])
        
        # 根据模型类型，将解析后的图像打包成模型期望的格式。
        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                # Pi0 和 Pi05 模型期望三个输入：一个基础相机和两个手腕相机。
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_1_image, left_wrist_image, right_wrist_image)
                # 因为我们所有的图像都是有效的，所以掩码都为 True。
                image_masks = (np.True_, np.True_, np.True_)
            case _model.ModelType.PI0_FAST:
                # PI0-FAST 模型通常期望两个基础相机和一个（主要的）手腕相机。
                # 如果您想使用 base_2 图像，可以在这里进行映射。
                # 例如，使用左手腕作为主要手腕视图。
                base_2_image = _parse_image(data["observation.images.base_2"])
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                images = (base_1_image, base_2_image, left_wrist_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"不支持的模型类型: {self.model_type}")

        # 3. 组装最终输入字典
        # --------------------
        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        # 4. 按需添加动作和指令
        # --------------------------
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            if isinstance(data["prompt"], bytes):
                data["prompt"] = data["prompt"].decode("utf-8")
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class FrankaHDOutputs(transforms.DataTransformFn):
    """
    为 Franka 双臂数据集定制的输出转换器。
    """
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(a=data["actions"][:, :16])}
import dataclasses  # 引入 dataclasses，用于定义不可变配置数据类
import logging      # 日志库，用于记录调试/训练信息

import einops       # einops 用于灵活的张量重排与广播
import flax.nnx as nnx                    # Flax NNX，新版 Flax 模块系统
import flax.nnx.bridge as nnx_bridge      # NNX <-> 旧 Flax/linen 桥接工具
import jax           # JAX 主库
import jax.numpy as jnp  # JAX 的 NumPy 接口
import numpy as np       # 标准 NumPy，一般用于非 JIT / 常数计算
from typing_extensions import override  # override 装饰器，标注重写方法

from openpi.models import model as _model   # 引入模型基类和通用结构
import openpi.models.gemma as _gemma        # 文本 LLM 模型（Gemma / PaliGemma）
import openpi.models.siglip as _siglip      # 图像编码模型（SigLIP）
from openpi.shared import array_typing as at  # 类型注解工具（形状、dtype）
import openpi.shared.nnx_utils as nnx_utils   # 一些 NNX 辅助工具
from jax import remat                         # remat 用于梯度检查点，节省显存

from openpi.robust_util.img_util import (
    apply_random_augmentation  # RobustVLA：图像随机增强函数
)

logger = logging.getLogger("openpi")  # 获取名为 "openpi" 的 logger 实例

# ======= RobustVLA 相对于原始 openpi-g 的注释（中文） =======
# 说明：此文件是在 openpi-g 的 pi0.py 基础上为 RobustVLA 项目做的扩展，
# 主要新增内容包括：
#  - 对抗训练（action / image）相关配置与实现
#  - 可选的数据增强流程（在训练时随机对图像做增强）
#  - 梯度检查点（remat）以节省显存
#  - compute_loss 接口扩展，用于返回 metrics
# 这些注释将会在后文相应位置进行标注，便于对比原始实现的差异。
# ============================================================


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision."""
    # input_mask: [b, s]，True 表示该 token 有效；mask_ar: [s]，True 表示自回归维度
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)  # 将一维的 mask_ar 广播到 [b, s]
    cumsum = jnp.cumsum(mask_ar, axis=1)  # 沿序列维按自回归标记做前缀和
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]  # [b, s, s]，上三角/下三角结构的注意力可见性
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]  # 只允许有效 token 之间互相可见
    return jnp.logical_and(attn_mask, valid_mask)  # 同时满足自回归和有效性约束的 attention mask


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    # 这里实现经典的 sin-cos 位置编码，将标量时间步 pos 映射到 embedding_dim 维向量
    if embedding_dim % 2 != 0:
        # embedding_dim 必须为偶数，因为一半维度用 sin，一半用 cos
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)  # 在 [0,1] 区间线性插值
    period = min_period * (max_period / min_period) ** fraction  # 对应每一维的周期长度
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,  # [b]
        1.0 / period * 2 * jnp.pi,  # 频率：2π / period
        precision=jax.lax.Precision.HIGHEST,
    )
    # 拼接 sin 和 cos，得到最终的位置编码 [b, embedding_dim]
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    # 模型整体的 dtype，推理和训练时都会用到
    dtype: str = "bfloat16"
    # 文本模型（PaliGemma）的变体配置
    paligemma_variant: _gemma.Variant = "gemma_2b"
    # 动作专家（action expert）使用的 Gemma 变体
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    # 动作向量维度
    action_dim: int = 32
    # 动作序列长度（时间步 horizon）
    action_horizon: int = 50
    # 文本 tokens 最大长度
    max_token_len: int = 48

    # === 以下为 RobustVLA 的扩展配置（原始 openpi-g 中未包含） ===
    # 对抗训练（是否启用动作/图像方向上的对抗训练）
    adv_training_action: bool = True     # 是否在动作空间上做对抗样本（PGD）
    adv_training_image: bool = True      # 是否在图像像素空间上做对抗样本（PGD）

    # 损失权重：允许在训练中调整 clean / action-adv / image-adv 的相对权重
    clean_loss_weight: float = 1.0       # 干净样本损失的系数
    action_loss_weight: float = 1.0      # 动作对抗损失的系数
    img_loss_weight: float = 1.0         # 图像对抗损失的系数

    # 动作空间对抗扰动（L∞ PGD）超参数
    adv_epsilon_action: float = 0.03     # 动作扰动的 L∞ 范数半径（最大扰动幅度）
    pgd_steps_action: int = 3            # 动作 PGD 的迭代步数
    pgd_alpha_action: float = 0.01       # 动作 PGD 每步的步长（梯度符号更新）

    # 图像空间对抗扰动超参数
    adv_epsilon_image: float = 8/255     # 图像扰动的 L∞ 半径（像素空间）
    pgd_steps_image: int = 3             # 图像 PGD 迭代步数
    pgd_alpha_image: float = 2/255       # 图像 PGD 每步的步长

    # 数据增强：训练时以概率对图像做随机增强（RobustVLA 新增）
    use_data_augmentation: bool = False  # 是否启用随机图像增强
    augmentation_prob: float = 0.1       # 每个 batch 应用增强的概率

    # 内存优化与训练相关选项（梯度检查点、对抗批次拆分等）
    use_gradient_checkpointing: bool = True  # 是否启用 remat 进行梯度检查点，节省显存
    adv_batch_accumulation: bool = False     # 预留：对抗训练时是否拆分 batch 累积梯度（当前未用）
    max_adv_batch_size: int = 4             # 预留：对抗训练单次处理的最大 batch（当前未用）
    # === 扩展配置结束 ===

    @property
    @override
    def model_type(self) -> _model.ModelType:
        # 表明该配置对应的模型类型是 PI0
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        # 根据配置创建 Pi0 模型实例，将随机种子封装成 nnx.Rngs
        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        # 定义模型需要的输入规格（用于初始化/pmapped 等）
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)  # 图像形状
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)  # 图像是否可用的 mask

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,       # 基座相机图
                    "left_wrist_0_rgb": image_spec, # 左腕相机图
                    "right_wrist_0_rgb": image_spec,# 右腕相机图
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,       # 各摄像头对应的可用标记
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),  # 机器人状态向量
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),  # 文本 token
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),  # 文本 mask
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)  # 动作序列

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        # 根据是否使用 LoRA 来决定哪些参数在训练时被冻结
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")          # 匹配 LLM 相关参数
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")  # 匹配动作专家分支参数
        if "lora" in self.paligemma_variant:
            # 如果 PaliGemma 使用 LoRA，则冻结其非 LoRA 参数
            filters.append(gemma_params_filter)
            if "lora" not in self.action_expert_variant:
                # 如果动作专家没用 LoRA，就不要冻结它
                filters.append(nnx.Not(action_expert_params_filter))
            has_lora = True
        elif "lora" in self.action_expert_variant:
            # 否则，如果动作专家使用了 LoRA，则冻结动作专家非 LoRA 参数
            filters.append(action_expert_params_filter)
            has_lora = True

        if has_lora:
            # 当 has_lora=True 时，实际上这里构造的是一个「冻结：所有 LLM 参数 中的 非 LoRA 部分」
            filters.append(nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        if not filters:
            # 如果没有任何 LoRA，返回空过滤器（不冻结任何参数）
            return nnx.Nothing
        return nnx.All(*filters)  # 将所有过滤条件按 AND 组合


class Pi0(_model.BaseModel):
    def __init__(self, config: Pi0Config, rngs: nnx.Rngs):
        # 初始化基类，注册动作维度、horizon 和最大 token 长度
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        # 获取文本模型和动作专家模型的具体配置
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        
        # 构建 LLM 模块（PaliGemma + 动作专家）并通过 bridge 转为 NNX 模块
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
            )
        )
        # 延迟初始化 LLM 参数（使用 rngs）
        llm.lazy_init(rngs=rngs, method="init")
        # 构建图像编码器（SigLIP），输出维度与 paligemma_config.width 对齐
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        # 使用一个 fake_obs 中任意图像来初始化 Img 模块
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        # 将 LLM 和图像编码器保存到字典中，便于统一调用
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        # 将状态向量投影到动作专家的宽度
        self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        # 将动作向量投影到动作专家宽度
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        # 时间 + 动作联合 token 的 MLP 输入层
        self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
        # 时间 + 动作联合 token 的 MLP 输出层
        self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        # 将 LLM 输出的 embedding 投影回动作空间维度
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        # 将 config 存为实例属性：RobustVLA 后续会在训练/对抗/增强等流程中引用 config
        # 原始 openpi-g 的实现没有显式把 config 保存为 self.config（这是一个小改动，便于后续扩展）
        self.config = config  # 保存配置，方便后续访问对抗训练/增强相关超参数

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        # 将图像 + 文本（prompt）编码成前缀 tokens，作为 diffusion 过程的条件
        input_mask = []  # 用于记录每个位置是否有效（图像 mask + 文本 mask）
        ar_mask = []     # 自回归 mask：标记哪些位置遵循 causal mask（这里图像和 prompt 通常为 False）
        tokens = []      # 收集所有 prefix token

        for name in obs.images:
            # 对每个摄像头的图像编码成 tokens
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            # 将单个图像 mask 扩展到每个 token 位置
            input_mask.append(
                einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1])
            )
            # 图像 token 通常不参与自回归，因此 ar_mask 为 False
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            # 如果有文本 prompt，则通过 LLM 的 embedding 层编码
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # prompt 这部分也作为条件，ar_mask 仍为 False
            ar_mask += [False] * tokenized_inputs.shape[1]
        
        # 在序列维度上拼接所有前缀 tokens
        tokens = jnp.concatenate(tokens, axis=1)
        # 同样拼接 mask
        input_mask = jnp.concatenate(input_mask, axis=1)
        # 将 ar_mask 转成 JAX 数组
        ar_mask = jnp.array(ar_mask)
        # 返回：tokens [b, s, emb]，input_mask [b, s]，ar_mask [s]
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        # 将状态 + 动作（加噪）+ 时间步编码成后缀 tokens，作为 diffusion 的目标部分
        input_mask = []  # 与前缀类似，记录有效 token
        ar_mask = []     # 后缀中用于自回归（控制动作 token 的依赖结构）
        tokens = []      # 收集 suffix tokens
        
        # 状态向量 token，扩展出一个长度为 1 的序列
        state_token = self.state_proj(obs.state)[:, None, :]
        tokens.append(state_token)
        # 状态 token 总是有效
        input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
        ar_mask += [True]  # 状态 token 标记为 True（可自回归，通常放在 suffix 开头）

        # 为每个样本计算一个时间步的 sin-cos 位置编码
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        # 对 noisy_actions 做线性投影，得到每个动作的 embedding
        action_tokens = self.action_in_proj(noisy_actions)
        # 将时间 embedding 扩展到 action_horizon 个时间步
        time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
        # 将动作和时间拼接在最后一维
        action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
        # 通过 MLP 的输入层
        action_time_tokens = self.action_time_mlp_in(action_time_tokens)
        # swish 激活
        action_time_tokens = nnx.swish(action_time_tokens)
        # 通过 MLP 的输出层
        action_time_tokens = self.action_time_mlp_out(action_time_tokens)
        tokens.append(action_time_tokens)
        # 动作 token 都是有效 token
        input_mask.append(jnp.ones(action_time_tokens.shape[:2], dtype=jnp.bool_))
        # ar_mask：第一个动作用于自回归，后续动作设为 False（具体结构取决于设计）
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        
        # 拼接状态 token + 动作 token
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    def _forward_pass_base(self, obs, x_t_input, time):
        """Base forward pass with gradient checkpointing optimization"""
        # 该函数执行一次「条件 + 后缀」的完整前向，用于计算 v_t
        # x_t_input: 当前时间步的动作样本（混合了噪声和真实动作）
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(obs)  # 编码图像+文本
        suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(obs, x_t_input, time)  # 编码状态+动作+时间
        # 拼接前缀和后缀的 mask
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        # 拼接自回归 mask（前缀在前，后缀在后）
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        # 构造 self-attention 的 3D mask：控制上下文可见性
        attn_mask = make_attn_mask(input_mask, ar_mask)
        # positions 表示每个 token 在有效 token 序列中的位置（用于位置编码）
        positions = jnp.cumsum(input_mask, axis=1) - 1
        
        # RobustVLA: 可选的梯度检查点（remat）以节省显存。
        # 受 `Pi0Config.use_gradient_checkpointing` 控制。原始 openpi-g 中通常没有该分支。
        if self.config.use_gradient_checkpointing:
            # 使用 jax.remat 包裹 LLM 前向，反向传播时会重新计算这一部分，从而减小中间激活的内存占用
            @remat
            def _forward_checkpoint(prefix_tokens, suffix_tokens, attn_mask, positions):
                # LLM 同时处理 prefix 和 suffix，返回两部分的输出以及 kv_cache 等辅助信息
                return self.PaliGemma.llm([prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions)
            (prefix_out, suffix_out), _ = _forward_checkpoint(prefix_tokens, suffix_tokens, attn_mask, positions)
        else:
            # 不使用检查点时，直接调用 LLM
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions
            )
        
        # 只保留 suffix 中最后 action_horizon 个位置的输出，并投影回动作空间
        return self.action_out_proj(suffix_out[:, -self.action_horizon:])

    # RobustVLA 新增：在动作空间上生成对抗扰动并计算对应的对抗损失（L∞ PGD）。
    # 原始 openpi-g 的 pi0.py 并不包含该方法。
    def _compute_adversarial_action_loss(self, observation, time_expanded, noise, actions, time, rng):
        """Optimized adversarial action loss computation (L∞ norm)"""
        # 该函数在动作空间上做 PGD：
        # - 目标：找到扰动 eta，使得模型的 v_t 与目标 u_t = noise - (actions + eta) 偏离最小
        # - 使用 L∞ 范数约束 ||eta||_∞ <= adv_epsilon_action
        init_rng, step_rng = jax.random.split(rng)
        # 初始化 eta 为 {-1,1} 的随机符号 * epsilon，覆盖整个 action 张量
        eta = jax.random.bernoulli(init_rng, 0.5, actions.shape) * 2 - 1  # {-1, 1}
        eta = eta * self.config.adv_epsilon_action
        
        def action_loss_fn(eta):
            # 给动作加入扰动 eta 后，构造 x_t_adv 和目标 u_t_adv
            x_t_adv = time_expanded * noise + (1 - time_expanded) * (actions + eta)
            u_t_adv = noise - (actions + eta)
            # 通过模型前向获取 v_perturbed
            v_perturbed = self._forward_pass_base(observation, x_t_adv, time)
            # 返回均方误差损失（对全部维度平均），用于 PGD 的优化目标
            return jnp.mean(jnp.square(v_perturbed - u_t_adv))
        
        # Use L∞ norm PGD
        for _ in range(self.config.pgd_steps_action):
            # 在每一步 PGD 中，先停止 eta 的梯度，避免二阶梯度开销
            eta_stopped = jax.lax.stop_gradient(eta)
            # 对 loss 关于 eta 求梯度
            loss, grad = jax.value_and_grad(action_loss_fn)(eta_stopped)
            
            # Sign gradient update
            # 沿梯度方向更新：eta <- eta + alpha * sign(grad)
            eta = eta + self.config.pgd_alpha_action * jnp.sign(grad)
            
            # L∞ projection (clip to ±ε range)
            # 将 eta 投影回 L∞ 范数球：逐元素裁剪到 [-epsilon, epsilon]
            eta = jnp.clip(eta, -self.config.adv_epsilon_action, self.config.adv_epsilon_action)
        # Compute final adversarial sample
        # 使用最终的 eta 构造对抗样本 x_t_adv 和目标 u_t_adv
        x_t_adv = time_expanded * noise + (1 - time_expanded) * (actions + eta)
        u_t_adv = noise - (actions + eta)
        
        # 前向得到 v_t_adv，并计算对抗损失（逐元素均方误差）
        v_t_adv = self._forward_pass_base(observation, x_t_adv, time)
        adv_loss = jnp.mean(jnp.square(v_t_adv - u_t_adv), axis=-1)
        
        metrics = {
            "loss_adv_action": jnp.mean(adv_loss),                   # 动作对抗损失（batch 平均）
            "eta_norm": jnp.mean(jnp.linalg.norm(eta, axis=-1))      # 对扰动的 L2 范数做监控
        }
        
        return adv_loss, metrics, eta
    

    # RobustVLA 新增：在图像像素空间进行 PGD 搜索以生成视觉对抗扰动并计算损失。
    # 该方法在训练中可选启用，以提升对视觉扰动的鲁棒性。
    def _compute_adversarial_image_loss(self, observation, x_t, u_t, time, rng):
        """Optimized image adversarial loss computation"""
        # 该函数在图像像素空间上做 PGD：
        # - 为每个相机图像学习一个扰动 delta[k]，约束 ||delta[k]||_∞ <= adv_epsilon_image
        # - 通过替换 observation.images，重新前向，最小化 v_t 与 u_t 的 MSE
        def image_loss_fn(delta_dict):
            # 将当前的 delta_dict 加到原始图像上，并裁剪到 [-1,1]（假定图像归一化范围）
            adv_images = {
                k: jnp.clip(v + delta_dict.get(k, 0), -1, 1)
                for k, v in observation.images.items()
            }
            # 使用 dataclasses.replace 创建一个新的 observation（只替换 images 字段）
            obs_perturbed = dataclasses.replace(observation, images=adv_images)
            # 前向得到 v_t
            v_t = self._forward_pass_base(obs_perturbed, x_t, time)
            # 返回 MSE 损失
            return jnp.mean(jnp.square(v_t - u_t))
        
        # Initialize perturbations
        # 初始化每个图像通道上的扰动 delta_dict[k]，服从 [-epsilon, epsilon] 的均匀分布
        delta_dict = {}
        for idx, (k, v) in enumerate(observation.images.items()):
            if k.endswith("_rgb"):  # 只对 *_rgb 图像施加扰动
                delta_dict[k] = jax.random.uniform(
                    jax.random.fold_in(rng, idx),
                    shape=v.shape,
                    minval=-self.config.adv_epsilon_image,
                    maxval=self.config.adv_epsilon_image
                )
        
        # PGD iterations
        for _ in range(self.config.pgd_steps_image):
            # 停止当前 delta 的梯度，用于单步 PGD 更新
            delta_stopped = jax.tree_map(jax.lax.stop_gradient, delta_dict)
            # 计算损失及其对 delta 的梯度
            loss, grad_dict = jax.value_and_grad(image_loss_fn)(delta_stopped)
            
            # Update perturbations
            for k in delta_dict:
                # PGD 更新：delta <- delta + alpha * sign(grad)
                delta_dict[k] = delta_dict[k] + self.config.pgd_alpha_image * jnp.sign(grad_dict[k])
                # L∞ 投影到 [-epsilon_image, epsilon_image]
                delta_dict[k] = jnp.clip(delta_dict[k], -self.config.adv_epsilon_image, self.config.adv_epsilon_image)
        
        # Compute adversarial loss
        # 使用最终的 delta_dict 构造对抗图像并再次前向，得到对抗损失
        adv_images = {k: jnp.clip(v + delta_dict.get(k, 0), -1, 1) for k, v in observation.images.items()}
        obs_adv = dataclasses.replace(observation, images=adv_images)
        v_t_adv = self._forward_pass_base(obs_adv, x_t, time)
        adv_loss = jnp.mean(jnp.square(v_t_adv - u_t), axis=-1)
        
        # Compute perturbation norm for monitoring
        # 计算每个图像扰动的平均绝对值，并对所有摄像头取平均，用于监控扰动强度
        avg_norm = jnp.mean(jnp.array([jnp.mean(jnp.abs(d)) for d in delta_dict.values()]))
        
        metrics = {
            "loss_adv_image": jnp.mean(adv_loss),        # 图像对抗损失（batch 平均）
            "image_perturb_norm": avg_norm               # 图像扰动平均幅度
        }
        
        return adv_loss, metrics

    # 注意：RobustVLA 将 compute_loss 扩展为返回 (loss, metrics)
    # 以便训练循环可以获取监控指标。内部实现为 _compute_loss_internal，
    # 它返回 (loss, metrics, visual_adv_loss)；compute_loss 只返回前两项以兼容训练流程。
    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b"], dict]:
        # 外部接口：仅返回总损失和指标字典
        return self._compute_loss_internal(rng, observation, actions, train=train)[0:2]
    
    def _compute_loss_internal(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b"], dict, at.Float[at.Array, "*b"] | None]:
        # 内部实现：额外返回视觉对抗损失（用于某些专门的分析或可视化）
        # 这里将 rng 拆分成多个子 rng，用于不同的随机过程
        preprocess_rng, noise_rng, time_rng, adv_rng, image_aug_rng = jax.random.split(rng, 5)
        # 对 observation 做标准化预处理（归一化、坐标变化等），train 控制是否应用训练时的特定操作
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        # RobustVLA: 可选的数据增强流程——以一定概率对每个 camera 图像应用随机增强。
        # 这可以帮助模型在训练时获得更强的视觉泛化能力（仅在 train 时启用）。
        if train and self.config.use_data_augmentation and self.config.augmentation_prob > 0:
            # 抽样一个伯努利变量，决定该 batch 是否应用图像增强
            apply_aug = jax.random.bernoulli(image_aug_rng, self.config.augmentation_prob)
            
            def maybe_apply_augmentation(images, key):
                """Apply random augmentation to each camera image"""
                # 对每个摄像头的图像单独生成子随机数，并调用 apply_random_augmentation
                augmented_images = {}
                keys = jax.random.split(key, num=len(images))
                for (cam_name, img), subkey in zip(images.items(), keys):
                    augmented_images[cam_name] = apply_random_augmentation(img, subkey)
                return augmented_images

            # Apply conditional augmentation
            # 使用 jax.lax.cond 保证在 JIT 下的分支兼容：
            # - 如果 apply_aug=True，则对整批图像做随机增强
            # - 否则保持原图像不变
            augmented_images = jax.lax.cond(
                apply_aug,
                lambda: maybe_apply_augmentation(observation.images, image_aug_rng),
                lambda: observation.images
            )
            # Observation 是 dataclass/结构体，这里使用 .replace 更新 images 字段
            observation = observation.replace(images=augmented_images)

        # actions: [B, T, D]
        batch_shape = actions.shape[:-2]  # B 维（可能包含多维 batch，例如 [dp, pp, b]）
        # 在动作空间采样高斯噪声，形状与 actions 一致
        noise = jax.random.normal(noise_rng, actions.shape)
        # 随机采样时间步 t ~ Beta(1.5, 1)，范围略缩放到 (0.001, 0.999)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        # 将时间 t 扩展到与 actions 同维度，便于广播计算
        time_expanded = time[..., None, None]
        # 构造 x_t = t * noise + (1 - t) * actions，对应 diffusion 的加噪过程
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        # 构造目标向量 u_t = noise - actions，对应 V-prediction 形式（见 diffusion 论文）
        u_t = noise - actions

        # Base loss computation
        # 前向计算模型对 x_t 的预测 v_t
        v_t = self._forward_pass_base(observation, x_t, time)
        # 干净损失：v_t 与 u_t 的均方误差
        clean_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        
        # 将干净损失加权到总损失中
        total_loss = clean_loss * self.config.clean_loss_weight
        metrics = {"loss_clean": jnp.mean(clean_loss)}  # 记录干净损失指标
        
        # Initialize visual adversarial loss
        # 初始化视觉对抗损失（可能为 None，用于条件返回）
        adv_loss_image = None
        
        if train:    
            # Action adversarial training
            # 如果启用动作方向的对抗训练，则在动作空间上执行 PGD
            if self.config.adv_training_action:
                print("[Pi0 debug] enter adv_action branch")
                adv_loss_action, adv_metrics, eta = self._compute_adversarial_action_loss(
                    observation, time_expanded, noise, actions, time, jax.random.fold_in(adv_rng, 0)
                )
                # 将动作对抗损失加权加到 total_loss 中
                total_loss = total_loss + adv_loss_action * self.config.action_loss_weight
                metrics.update(adv_metrics)  # 合并动作对抗相关指标
            
            # Image adversarial training
            # 如果启用图像方向的对抗训练，则在像素空间上执行 PGD
            if self.config.adv_training_image:
                print("[Pi0 debug] enter adv_image branch")
                adv_loss_image, img_metrics = self._compute_adversarial_image_loss(
                    observation, x_t, u_t, time, jax.random.fold_in(adv_rng, 1)
                )
                # 将图像对抗损失加权加到 total_loss 中
                total_loss = total_loss + adv_loss_image * self.config.img_loss_weight
                metrics.update(img_metrics)  # 合并图像对抗相关指标

        # visual_adv_loss 用于额外输出（例如只关心视觉方向的鲁棒性时）
        visual_adv_loss = None
        if train and self.config.adv_training_image:
            visual_adv_loss = adv_loss_image

        # 返回三元组： (total_loss, metrics, visual_adv_loss)
        # compute_loss 会截取前两项作为最终接口返回 (loss, metrics)
        return total_loss, metrics, visual_adv_loss

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        # 推理阶段：给定 observation，从噪声开始运行 ODE 步进，采样动作序列
        observation = _model.preprocess_observation(None, observation, train=False)
        # ODE 步长 dt（这里采用简单的 Euler 积分，从 t=1 积分到 t=0）
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        # 初始噪声样本，作为 x_1
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # 首先只基于 prefix（图像+文本）建立 kv_cache，加速多步采样
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        # 这里调用 llm([prefix_tokens, None])，只处理前缀，并获取 kv_cache 用于后续 suffix 推理
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            # 单步 ODE 更新：给当前 x_t 和 time，预测 v_t，并做 x_{t+dt} = x_t + dt * v_t
            x_t, time = carry
            # 针对当前 x_t 构造 suffix tokens
            suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # 后缀自己的 attention mask
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # prefix_attn_mask 需要扩展到 [b, s_suffix, s_prefix] 以与 suffix_attn_mask 拼接
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # 将 prefix 和 suffix 的注意力 mask 在最后一维拼接，得到完整 [b, s_suffix, s_prefix + s_suffix]
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            # 后缀位置从 prefix 长度之后开始
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            # 这里使用 kv_cache 并只传入 suffix_tokens，加速多步推理
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache
            )
            # 将 suffix 的输出映射到动作空间，得到 v_t
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
            # Euler 步进：x_{t+dt} = x_t + dt * v_t，time 更新为 time + dt
            return x_t + dt * v_t, time + dt

        def cond(carry):
            # while 循环的终止条件：当 time < -dt/2 时停止步进（即接近 0）
            x_t, time = carry
            return time >= -dt / 2

        # 使用 while_loop 从 t=1 演化到 t≈0，初始状态是 x_1=noise, time=1.0
        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        # 返回解噪后的动作序列 x_0
        return x_0
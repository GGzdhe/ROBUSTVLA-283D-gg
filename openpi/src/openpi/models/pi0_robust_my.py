import dataclasses
import logging
import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils
from jax import remat

# === [DEBUG] 引入 logging ===
logger = logging.getLogger("openpi")

# =========================================================
# [新增] JAX 版本的 Action Noise Utils
# 对应原始 numpy 版本的 action_noise_utils.py
# 逻辑说明：
# 1. JAX 数组不可变，无法像 NumPy 那样直接做下标赋值 (action[mask] = val)。
# 2. 训练 Loss 需要形如 input + eta 的形式。
# 3. 因此对于"替换型"噪声(如椒盐)，我们需要计算 eta = target - input，
#    这样 input + eta 就等于 target，实现了数学上的等价。
# =========================================================

def generate_jax_uniform_noise(key, magnitude, shape):
    """生成均匀分布噪声: U(-magnitude, magnitude)"""
    return jax.random.uniform(key, shape=shape, minval=-magnitude, maxval=magnitude)

def generate_jax_gaussian_noise(key, magnitude, shape):
    """生成高斯分布噪声: N(0, magnitude)"""
    return jax.random.normal(key, shape=shape) * magnitude

def generate_jax_constant_noise(magnitude, shape):
    """生成常数噪声"""
    return jnp.ones(shape) * magnitude

def generate_jax_salt_pepper_noise(key, action, prob, salt_val, pepper_val):
    """
    生成椒盐噪声

    对应 Eval 逻辑:
      noisy_action[mask & salt] = salt_value
      noisy_action[mask & ~salt] = pepper_value
      
    JAX 实现转换:
      我们计算 additive noise (eta)，使得 action + eta = target_value。
      即: eta = target_value - action
    """
    key_mask, key_salt = jax.random.split(key)
    
    # 噪声掩码 (True 表示需要加噪)
    noise_mask = jax.random.bernoulli(key_mask, p=prob, shape=action.shape)
    # 椒/盐掩码 (True 为盐, False 为椒)
    salt_mask = jax.random.bernoulli(key_salt, p=0.5, shape=action.shape)
    
    # 构建目标噪声值矩阵
    target_vals = jnp.where(salt_mask, salt_val, pepper_val)
    
    # 计算差异值 eta = target - original
    eta = target_vals - action
    
    # 仅在 mask 为 True 的地方应用 eta
    final_eta = jnp.where(noise_mask, eta, jnp.zeros_like(action))
    
    # [调试打印] 偶尔打印一下以验证逻辑
    # jax.debug.print("S&P Noise: max_eta={}, min_eta={}", jnp.max(final_eta), jnp.min(final_eta))

    return final_eta

def generate_jax_impulse_noise(key, action, prob, magnitude):
    """
    生成脉冲噪声 (Sudden Spikes)

    对应 Eval 逻辑:
      impulse_noise = direction * magnitude
      noisy_action[mask] += impulse_noise (这是加性噪声)
    """
    key_mask, key_dir = jax.random.split(key)
    
    # 脉冲掩码
    impulse_mask = jax.random.bernoulli(key_mask, p=prob, shape=action.shape)
    
    # 随机方向 {-1, 1}
    # jax.random.choice 不太好广播（自动扩展维度以匹配形状）
    # 这里用 bernoulli 模拟
    direction_bool = jax.random.bernoulli(key_dir, p=0.5, shape=action.shape)
    direction = jnp.where(direction_bool, 1.0, -1.0)
    
    # 脉冲噪声值
    impulse_noise = direction * magnitude
    
    # 仅在 mask 处应用
    final_eta = jnp.where(impulse_mask, impulse_noise, jnp.zeros_like(action))
    
    return final_eta


# =========================================================
# 辅助函数 (保持不变)
# =========================================================

def make_attn_mask(input_mask, mask_ar):
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)

@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


# =========================================================
# Config 定义
# =========================================================

@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48

    # === [修改] 鲁棒性训练配置 ===
    adv_training_action: bool = True     # 总开关：是否开启 Action 鲁棒训练
    adv_training_image: bool = True      # 总开关：是否开启 Image 鲁棒训练
    
    # 权重
    clean_loss_weight: float = 1.0
    action_loss_weight: float = 1.0
    img_loss_weight: float = 1.0

    # --- [新增] 指定 Action Noise 类型 ---
    # 可选值: "pgd" (原始论文方法), "uniform", "gaussian", "constant", "salt_pepper", "impulse"
    action_noise_type: str = "pgd" 
    
    # --- [新增] Action Noise 参数 (对应 Eval 中的设置) ---
    # PGD 专用参数
    adv_epsilon_action: float = 0.03     # PGD 扰动幅度 / Uniform 范围 / Gaussian Sigma
    pgd_steps_action: int = 3
    pgd_alpha_action: float = 0.01

    # 其他噪声专用参数
    salt_pepper_prob: float = 0.1
    impulse_prob: float = 0.05
    impulse_magnitude: float = 2.0       # 脉冲强度

    # Image Adversarial 参数 (保持不变)
    adv_epsilon_image: float = 8/255
    pgd_steps_image: int = 3
    pgd_alpha_image: float = 2/255

    use_data_augmentation: bool = False
    augmentation_prob: float = 0.1
    use_gradient_checkpointing: bool = True

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        print(f"[Pi0 Config DEBUG] 创建模型: Action Noise Type = {self.action_noise_type}")
        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)
        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(gemma_params_filter)
            if "lora" not in self.action_expert_variant:
                filters.append(nnx.Not(action_expert_params_filter))
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(action_expert_params_filter)
            has_lora = True

        if has_lora:
            filters.append(nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)


# =========================================================
# 模型定义
# =========================================================

class Pi0(_model.BaseModel):
    def __init__(self, config: Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
            )
        )
        llm.lazy_init(rngs=rngs, method="init")
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.config = config

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []

        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1])
            )
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]
        
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        
        state_token = self.state_proj(obs.state)[:, None, :]
        tokens.append(state_token)
        input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
        ar_mask += [True]

        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        action_tokens = self.action_in_proj(noisy_actions)
        time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
        action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
        action_time_tokens = self.action_time_mlp_in(action_time_tokens)
        action_time_tokens = nnx.swish(action_time_tokens)
        action_time_tokens = self.action_time_mlp_out(action_time_tokens)
        tokens.append(action_time_tokens)
        input_mask.append(jnp.ones(action_time_tokens.shape[:2], dtype=jnp.bool_))
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    def _forward_pass_base(self, obs, x_t_input, time):
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(obs)
        suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(obs, x_t_input, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        
        if self.config.use_gradient_checkpointing:
            @remat
            def _forward_checkpoint(prefix_tokens, suffix_tokens, attn_mask, positions):
                return self.PaliGemma.llm([prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions)
            (prefix_out, suffix_out), _ = _forward_checkpoint(prefix_tokens, suffix_tokens, attn_mask, positions)
        else:
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions
            )
        
        return self.action_out_proj(suffix_out[:, -self.action_horizon:])

    # =========================================================
    # [修改] 动作鲁棒性 Loss 计算核心逻辑
    # 支持 PGD 和 指定类型的随机噪声
    # =========================================================
    def _compute_robust_action_loss(self, observation, time_expanded, noise, actions, time, rng):
        """
        计算 Action Robust Loss.
        如果 action_noise_type == 'pgd'，执行原始的对抗攻击逻辑。
        如果是其他类型，执行指定的随机噪声注入。
        """
        noise_type = self.config.action_noise_type
        
        # --- 分支 1: 原始 PGD 对抗攻击 ---
        if noise_type == "pgd":
            # print("[DEBUG] Running PGD Action Attack")
            init_rng, step_rng = jax.random.split(rng)
            eta = jax.random.bernoulli(init_rng, 0.5, actions.shape) * 2 - 1  # {-1, 1}
            eta = eta * self.config.adv_epsilon_action
            
            def action_loss_fn(eta):
                x_t_adv = time_expanded * noise + (1 - time_expanded) * (actions + eta)
                u_t_adv = noise - (actions + eta)
                v_perturbed = self._forward_pass_base(observation, x_t_adv, time)
                return jnp.mean(jnp.square(v_perturbed - u_t_adv))
            
            for _ in range(self.config.pgd_steps_action):
                eta_stopped = jax.lax.stop_gradient(eta)
                loss, grad = jax.value_and_grad(action_loss_fn)(eta_stopped)
                eta = eta + self.config.pgd_alpha_action * jnp.sign(grad)
                eta = jnp.clip(eta, -self.config.adv_epsilon_action, self.config.adv_epsilon_action)

        # --- 分支 2: 指定类型的随机噪声 (Uniform / Gaussian / Etc.) ---
        else:
            # print(f"[DEBUG] Generating {noise_type} Action Noise")
            if noise_type == "uniform":
                eta = generate_jax_uniform_noise(rng, self.config.adv_epsilon_action, actions.shape)
            
            elif noise_type == "gaussian":
                eta = generate_jax_gaussian_noise(rng, self.config.adv_epsilon_action, actions.shape)
            
            elif noise_type == "constant":
                eta = generate_jax_constant_noise(self.config.adv_epsilon_action, actions.shape)
                
            elif noise_type == "salt_pepper":
                # 需要用到 salt_pepper_prob, 以及 magnitude 作为 salt/pepper 值
                eta = generate_jax_salt_pepper_noise(
                    rng, actions, 
                    prob=self.config.salt_pepper_prob,
                    salt_val=self.config.adv_epsilon_action,
                    pepper_val=-self.config.adv_epsilon_action
                )
                
            elif noise_type == "impulse":
                eta = generate_jax_impulse_noise(
                    rng, actions,
                    prob=self.config.impulse_prob,
                    magnitude=self.config.impulse_magnitude
                )
            else:
                # 默认回退到无噪声
                eta = jnp.zeros_like(actions)

        # === 统一计算 Loss ===
        # 此时 eta 已经准备好了 (无论是 PGD 优化出来的，还是随机生成的)
        # 构造受干扰的 diffusion 输入 x_t
        x_t_adv = time_expanded * noise + (1 - time_expanded) * (actions + eta)
        # 构造受干扰的 Flow Matching 目标 u_t
        u_t_adv = noise - (actions + eta)
        
        v_t_adv = self._forward_pass_base(observation, x_t_adv, time)
        adv_loss = jnp.mean(jnp.square(v_t_adv - u_t_adv), axis=-1)
        
        metrics = {
            f"loss_robust_action_{noise_type}": jnp.mean(adv_loss),
            "action_eta_norm": jnp.mean(jnp.linalg.norm(eta, axis=-1))
        }
        
        return adv_loss, metrics, eta

    # PGD Image Loss 保持原始逻辑不变
    def _compute_adversarial_image_loss(self, observation, x_t, u_t, time, rng):
        def image_loss_fn(delta_dict):
            adv_images = {
                k: jnp.clip(v + delta_dict.get(k, 0), -1, 1)
                for k, v in observation.images.items()
            }
            obs_perturbed = dataclasses.replace(observation, images=adv_images)
            v_t = self._forward_pass_base(obs_perturbed, x_t, time)
            return jnp.mean(jnp.square(v_t - u_t))
        
        delta_dict = {}
        for idx, (k, v) in enumerate(observation.images.items()):
            if k.endswith("_rgb"):
                delta_dict[k] = jax.random.uniform(
                    jax.random.fold_in(rng, idx),
                    shape=v.shape,
                    minval=-self.config.adv_epsilon_image,
                    maxval=self.config.adv_epsilon_image
                )
        
        for _ in range(self.config.pgd_steps_image):
            delta_stopped = jax.tree_map(jax.lax.stop_gradient, delta_dict)
            loss, grad_dict = jax.value_and_grad(image_loss_fn)(delta_stopped)
            for k in delta_dict:
                delta_dict[k] = delta_dict[k] + self.config.pgd_alpha_image * jnp.sign(grad_dict[k])
                delta_dict[k] = jnp.clip(delta_dict[k], -self.config.adv_epsilon_image, self.config.adv_epsilon_image)
        
        adv_images = {k: jnp.clip(v + delta_dict.get(k, 0), -1, 1) for k, v in observation.images.items()}
        obs_adv = dataclasses.replace(observation, images=adv_images)
        v_t_adv = self._forward_pass_base(obs_adv, x_t, time)
        adv_loss = jnp.mean(jnp.square(v_t_adv - u_t), axis=-1)
        
        avg_norm = jnp.mean(jnp.array([jnp.mean(jnp.abs(d)) for d in delta_dict.values()]))
        metrics = {
            "loss_adv_image": jnp.mean(adv_loss),
            "image_perturb_norm": avg_norm
        }
        return adv_loss, metrics

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b"], dict]:
        return self._compute_loss_internal(rng, observation, actions, train=train)[0:2]
    
    def _compute_loss_internal(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b"], dict, at.Float[at.Array, "*b"] | None]:
        preprocess_rng, noise_rng, time_rng, adv_rng, image_aug_rng = jax.random.split(rng, 5)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        # --- Data Augmentation Logic (Optional) ---
        if train and self.config.use_data_augmentation and self.config.augmentation_prob > 0:
            from openpi.robust_util.img_util import apply_random_augmentation
            apply_aug = jax.random.bernoulli(image_aug_rng, self.config.augmentation_prob)
            
            def maybe_apply_augmentation(images, key):
                augmented_images = {}
                keys = jax.random.split(key, num=len(images))
                for (cam_name, img), subkey in zip(images.items(), keys):
                    augmented_images[cam_name] = apply_random_augmentation(img, subkey)
                return augmented_images

            augmented_images = jax.lax.cond(
                apply_aug,
                lambda: maybe_apply_augmentation(observation.images, image_aug_rng),
                lambda: observation.images
            )
            observation = observation.replace(images=augmented_images)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # Clean Loss
        v_t = self._forward_pass_base(observation, x_t, time)
        clean_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        
        total_loss = clean_loss * self.config.clean_loss_weight
        metrics = {"loss_clean": jnp.mean(clean_loss)}
        
        adv_loss_image = None
        
        if train:    
            # --- [修改] Action Robustness Logic ---
            # 根据 adv_training_action 开关进入分支
            if self.config.adv_training_action:
                # 调用修改后的 _compute_robust_action_loss
                # 这里会根据 config.action_noise_type 决定是 PGD 还是 Random Noise
                adv_loss_action, adv_metrics, eta = self._compute_robust_action_loss(
                    observation, time_expanded, noise, actions, time, jax.random.fold_in(adv_rng, 0)
                )
                total_loss = total_loss + adv_loss_action * self.config.action_loss_weight
                metrics.update(adv_metrics)
            
            # --- Image Robustness Logic ---
            if self.config.adv_training_image:
                adv_loss_image, img_metrics = self._compute_adversarial_image_loss(
                    observation, x_t, u_t, time, jax.random.fold_in(adv_rng, 1)
                )
                total_loss = total_loss + adv_loss_image * self.config.img_loss_weight
                metrics.update(img_metrics)

        visual_adv_loss = None
        if train and self.config.adv_training_image:
            visual_adv_loss = adv_loss_image

        return total_loss, metrics, visual_adv_loss

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        # 采样逻辑保持不变，因为我们只在训练时修改 loss
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_broad = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask_broad, suffix_attn_mask], axis=-1)
            positions_suffix = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=positions_suffix, kv_cache=kv_cache
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
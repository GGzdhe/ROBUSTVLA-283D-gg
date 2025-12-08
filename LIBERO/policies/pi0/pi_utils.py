"""Utils for evaluating policies in LIBERO simulation environments."""

import math
import os
import sys

import imageio
import numpy as np
import tensorflow as tf
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

from openpi.models.pi0 import Pi0Config


def create_policy(ckpt, config_name: str = "pi0_libero") -> _policy.Policy:
    """Create a policy for evaluation.

    Args:
        ckpt: Checkpoint directory to load from.
        config_name: Name of the TrainConfig to use. For example:
            - "pi0_libero_hlora_lfull_finetune" (robust LoRA)
            - "pi0_libero_hlora_lfull_finetune_clean" (clean LoRA)
            - "pi0_libero" (full finetune)
    """

    train_cfg = _config.get_config(config_name)

    # Debug: print which config and Pi0 variants are used at eval time.
    model_cfg = getattr(train_cfg, "model", None)
    print("=== Eval Pi0 TrainConfig debug ===")
    print("config_name          :", config_name)
    print("ckpt_dir            :", ckpt)
    print("type(train_cfg.model):", type(model_cfg))
    if isinstance(model_cfg, Pi0Config):
        print("paligemma_variant    :", model_cfg.paligemma_variant)
        print("action_expert_variant:", model_cfg.action_expert_variant)
        print("adv_training_action  :", model_cfg.adv_training_action)
        print("adv_training_image   :", model_cfg.adv_training_image)
    print("===================================")

    return _policy_config.create_trained_policy(train_cfg, ckpt)

# def create_policy(ckpt) -> _policy.Policy:
#     config="pi0_libero"
#     dir=ckpt
#     return _policy_config.create_trained_policy(
#             _config.get_config(config), dir)
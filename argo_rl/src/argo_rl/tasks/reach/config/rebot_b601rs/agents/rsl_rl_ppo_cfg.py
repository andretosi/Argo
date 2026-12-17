# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO runner configuration for the reBot Arm B601-RS reach task.

PPO (Proximal Policy Optimization) is the Reinforcement Learning algorithm used for training. It uses two small
neural networks: an *actor* (decides the action) and a *critic* (estimates how good the current situation is).
RSL-RL is the library that runs it. The values below are the training hyper-parameters.
"""

from __future__ import annotations

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class RebotB601RsReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO training configuration for reBot Arm B601-RS end-effector reach."""

    # Steps collected from each environment before every network update.
    num_steps_per_env: int = 24
    # Total number of training iterations, and how often (in iterations) a checkpoint is saved.
    max_iterations: int = 1000
    save_interval: int = 100
    # Name of the folder where logs and checkpoints are written.
    experiment_name: str = "reach_rebot_b601rs"
    run_name: str = ""
    # Actor network: two hidden layers of 128 neurons. ``init_std`` is the initial amount of random exploration.
    actor: RslRlMLPModelCfg = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    # Critic network: same size as the actor.
    critic: RslRlMLPModelCfg = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm: RslRlPpoAlgorithmCfg = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        # PPO "clip": limits how much the policy may change in a single update, for stable learning.
        clip_param=0.2,
        # Bonus for exploring: higher values keep the policy more random.
        entropy_coef=0.01,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        # "adaptive": the learning rate is adjusted automatically to keep each update close to ``desired_kl``.
        schedule="adaptive",
        # Discount factor and GAE lambda: how much future rewards matter.
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

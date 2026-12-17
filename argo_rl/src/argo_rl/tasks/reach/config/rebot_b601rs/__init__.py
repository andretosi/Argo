# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registrations for the reBot Arm B601-RS reach environments.

"Registering" gives each environment a short name (its ``id``). From then on, tools such as
``uv run isaaclab train --task ArgoRl-Reach-RebotB601Rs`` can create the environment just from its name. This file is
executed automatically when ``argo_rl.tasks`` is imported.
"""

from __future__ import annotations

import gymnasium as gym

from . import agents

# Training version: many environments in parallel, with observation noise.
gym.register(
    id="ArgoRl-Reach-RebotB601Rs",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # Where to find the environment configuration (``module:ClassName``).
        "env_cfg_entry_point": f"{__name__}.env_cfg:RebotB601RsReachEnvCfg",
        # Where to find the settings of each supported RL library (RSL-RL is the default one).
        "rsl_rl_cfg_entry_point": (f"{agents.__name__}.rsl_rl_ppo_cfg:RebotB601RsReachPPORunnerCfg"),
        "default_agent": "rsl_rl",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

# Play version: only 16 environments and no noise, meant for watching / evaluating a trained policy.
gym.register(
    id="ArgoRl-Reach-Play-RebotB601Rs",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RebotB601RsReachPlayEnvCfg",
        "rsl_rl_cfg_entry_point": (f"{agents.__name__}.rsl_rl_ppo_cfg:RebotB601RsReachPPORunnerCfg"),
        "default_agent": "rsl_rl",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

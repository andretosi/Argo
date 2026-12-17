# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-arm environments with end-effector pose tracking commands.

The ``reach`` task family: a robot arm fixed to a table must move its end effector to a randomly generated target
pose. Layout: ``reach_env_cfg.py`` (generic base), ``mdp/`` (shared RL terms) and ``config/<robot>/`` (one folder
per robot, with its environment, registrations and training settings).
"""

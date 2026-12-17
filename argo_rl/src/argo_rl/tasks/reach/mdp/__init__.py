# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for end-effector reach environments.

"MDP" (Markov Decision Process) is the mathematical framework behind RL: observations, actions, rewards and
terminations. ``lazy_export`` makes every function listed in the sibling ``__init__.pyi`` file available as
``mdp.<name>`` (for example ``mdp.joint_pos_rel``), loading it only when it is first used.
"""

from isaaclab.utils.module import lazy_export

lazy_export()

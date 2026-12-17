# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

# ``__file__`` is this file; its parent folder is ``assets/``. Building the path from it (instead of typing an absolute
# path) makes the code work on every machine, from an editable checkout as well as from an installed package.
ARGO_RL_ASSETS_DIR = Path(__file__).resolve().parent / "data"
"""Path to project-owned asset data."""

# The robot configurations are imported *after* ``ARGO_RL_ASSETS_DIR`` is defined because they need it to build their
# own file paths (hence the ``noqa: E402``, which silences the "import not at top of file" warning).
from .robots import (  # noqa: E402
    REBOT_B601RS_ARM_JOINT_NAMES,
    REBOT_B601RS_ARMATURE,
    REBOT_B601RS_CFG,
    REBOT_B601RS_EE_BODY_NAME,
    REBOT_B601RS_EFFORT_LIMIT,
    REBOT_B601RS_GRIPPER_CLOSED_POS,
    REBOT_B601RS_GRIPPER_JOINT_NAMES,
    REBOT_B601RS_GRIPPER_OPEN_POS,
    REBOT_B601RS_HIGH_PD_CFG,
    REBOT_B601RS_MIT_KD,
    REBOT_B601RS_MIT_KP,
    REBOT_B601RS_USD_PATH,
)

# Names that make up the public interface of ``argo_rl.assets``.
__all__ = [
    "ARGO_RL_ASSETS_DIR",
    "REBOT_B601RS_ARMATURE",
    "REBOT_B601RS_ARM_JOINT_NAMES",
    "REBOT_B601RS_CFG",
    "REBOT_B601RS_EE_BODY_NAME",
    "REBOT_B601RS_EFFORT_LIMIT",
    "REBOT_B601RS_GRIPPER_CLOSED_POS",
    "REBOT_B601RS_GRIPPER_JOINT_NAMES",
    "REBOT_B601RS_GRIPPER_OPEN_POS",
    "REBOT_B601RS_HIGH_PD_CFG",
    "REBOT_B601RS_MIT_KD",
    "REBOT_B601RS_MIT_KP",
    "REBOT_B601RS_USD_PATH",
]

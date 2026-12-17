# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot asset configurations for ``argo_rl``.

Every robot owned by the project gets one module in this package. This ``__init__`` re-exports the public names so
that other code can simply write ``from argo_rl.assets import REBOT_B601RS_CFG``.
"""

from .rebot_b601rs import (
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

# ``__all__`` lists the names that are part of the public interface of this package.
__all__ = [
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

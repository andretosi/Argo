# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Asset configurations for the Seeed Studio reBot Arm B601-RS.

What is this file?
    In Isaac Lab, a *robot* is described by an ``ArticulationCfg``: a plain configuration object that tells the
    simulator (1) which 3D/physics file (a USD file) to load, (2) where the robot starts, and (3) how its motors
    ("actuators") behave. Nothing in this file moves the robot by itself; it only *describes* it. The tasks under
    ``argo_rl/tasks`` then reuse this description to build a simulation.

The robot:
    The B601-RS has 6 rotating arm joints (``joint1`` ... ``joint6``, driven by RobStride motors) and a gripper made
    of two sliding fingers (``gripper_joint1`` and ``gripper_joint2``). Joints 1-3 use the strong RS-06 motors,
    joints 4-6 use the smaller RS-00 motors. Specifications come from the Seeed guides and from the official
    ``rebotarm_rs.yaml`` configuration of the real arm.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import clone
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from argo_rl.assets import ARGO_RL_ASSETS_DIR

# Location of the robot 3D/physics description. The file is *generated* from the official URDF by
# ``scripts/build_rebot_b601rs_usd.py`` (see the README); it is not written by hand.
REBOT_B601RS_USD_PATH = ARGO_RL_ASSETS_DIR / "robots" / "rebot_b601rs" / "rebot_b601rs.usda"
"""Path to the multi-physics OpenUSD asset for the reBot Arm B601-RS."""

# Joint and link names must match the names stored inside the USD file exactly, because Isaac Lab finds joints
# by name (or by regular expression). A typo here would make the simulator fail to find the joint.
REBOT_B601RS_ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)
"""Ordered arm revolute joint names matching the official B601-RS SDK."""

REBOT_B601RS_GRIPPER_JOINT_NAMES: tuple[str, ...] = (
    "gripper_joint1",
    "gripper_joint2",
)
"""Ordered prismatic gripper finger joint names (0.0 m closed, 0.05 m open)."""

# The "end effector" is the tip of the arm, i.e. the point we want to place at a target position in space.
REBOT_B601RS_EE_BODY_NAME: str = "gripper_end"
"""End-effector link name in the B601-RS kinematic chain."""

# The mechanical limit of each finger is 0.05 m. We open to 0.045 m to stay a little away from the hard stop.
REBOT_B601RS_GRIPPER_OPEN_POS: float = 0.045
"""Default open finger travel [m] within the 0.05 m mechanical limit."""

REBOT_B601RS_GRIPPER_CLOSED_POS: float = 0.0
"""Closed finger travel [m]."""

# "MIT mode" is the control mode of the real RobStride motors: each motor behaves like a spring (stiffness ``kp``)
# plus a damper (damping ``kd``) pulling the joint towards a target angle. Using the same numbers in simulation
# makes the simulated arm react like the real one (this is what "digital twin" means).
REBOT_B601RS_MIT_KP: dict[str, float] = {
    "joint1": 50.0,
    "joint2": 150.0,
    "joint3": 150.0,
    "joint4": 50.0,
    "joint5": 50.0,
    "joint6": 50.0,
}
"""Official RobStride MIT proportional gains [Nm/rad] from ``rebotarm_rs.yaml``."""

REBOT_B601RS_MIT_KD: dict[str, float] = {
    "joint1": 3.0,
    "joint2": 10.0,
    "joint3": 10.0,
    "joint4": 5.0,
    "joint5": 4.0,
    "joint6": 4.0,
}
"""Official RobStride MIT derivative gains [Nm*s/rad] from ``rebotarm_rs.yaml``."""

# NOTE: this dictionary is currently only exported, never read: the actuators below hardcode 36.0 and 14.0.
REBOT_B601RS_EFFORT_LIMIT: dict[str, float] = {
    "joint1": 36.0,
    "joint2": 36.0,
    "joint3": 36.0,
    "joint4": 14.0,
    "joint5": 14.0,
    "joint6": 14.0,
}
"""Peak torque limits [Nm] (RS-06 on J1-J3, RS-00 on J4-J6)."""

# NOTE: like the dictionary above, this one is currently only exported, never read (the actuators hardcode it).
REBOT_B601RS_ARMATURE: dict[str, float] = {
    "joint1": 0.02,
    "joint2": 0.02,
    "joint3": 0.02,
    "joint4": 0.005,
    "joint5": 0.005,
    "joint6": 0.005,
}
"""Reflected rotor inertia estimates [kg*m^2] for RS-06 and RS-00 actuators."""

REBOT_B601RS_CFG: ArticulationCfg = ArticulationCfg(
    # Name of the prim (an object node inside the USD file) that is the root of the robot. The simulator needs it
    # to know where the kinematic chain starts.
    articulation_root_prim_path="/Geometry/base_link",
    # ``spawn`` = "how to create the robot in the scene".
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(REBOT_B601RS_USD_PATH),
        # The USD file contains several physics descriptions (called "variants") for different simulators:
        # "physics" (generic, used by Newton), "physx" and "mujoco". We pick the generic one.
        variants={"Physics": "physics"},
        # Contact sensors are not needed for a reaching task, so they are disabled (faster simulation).
        activate_contact_sensors=False,
        # Bolt the base of the arm to the world: the arm cannot fall or slide, exactly like the real arm clamped
        # to a table.
        fix_root_link=True,
        # Per-body physics settings, applied to every link (PhysX-specific settings).
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            # Caps how fast two overlapping bodies are pushed apart, which avoids sudden "explosions".
            max_depenetration_velocity=5.0,
        ),
        # Whole-robot physics settings: one entry per physics engine, each engine reads only its own entry.
        articulation_props=[
            PhysxArticulationCfg(
                # Links of the same robot do not collide with each other (simpler and more stable for now).
                enabled_self_collisions=False,
                # More solver iterations = more accurate but slower joints. Velocity iterations are not needed.
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    # Where the robot is and how its joints are bent at the start of every episode.
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        # Initial joint angles in radians (fingers in metres): a "ready" pose with the elbow bent and the
        # gripper half open. The reach task adds a small random offset to it at every reset.
        joint_pos={
            "joint1": 0.0,
            "joint2": 0.8,
            "joint3": 0.8,
            "joint4": 0.0,
            "joint5": 0.0,
            "joint6": 0.0,
            "gripper_joint1": 0.025,
            "gripper_joint2": 0.025,
        },
        # Regular expression ".*" means "all joints": every joint starts at rest (zero velocity).
        joint_vel={".*": 0.0},
    ),
    # An "actuator" models the motor of a joint. ``ImplicitActuatorCfg`` lets the physics engine itself simulate a
    # spring-damper (PD controller) per joint: simple, fast and stable. Joints are grouped by motor model.
    actuators={
        # Joints 1-3: strong RobStride RS-06 motors.
        "arm_rs06": ImplicitActuatorCfg(
            # Regular expression: matches joint1, joint2 and joint3.
            joint_names_expr=["joint[1-3]"],
            # Maximum torque [Nm] the motor can apply (peak torque of the RS-06).
            joint_effort_limit=36.0,
            # Maximum joint speed [rad/s].
            joint_velocity_limit=10.0,
            # Spring stiffness and damping of the motor, taken from the real arm configuration (see above).
            stiffness={k: REBOT_B601RS_MIT_KP[k] for k in ("joint1", "joint2", "joint3")},
            damping={k: REBOT_B601RS_MIT_KD[k] for k in ("joint1", "joint2", "joint3")},
            # "Armature" = extra inertia felt by the joint because of the spinning rotor and gearbox [kg*m^2].
            armature=0.02,
        ),
        # Joints 4-6 (wrist): smaller RobStride RS-00 motors.
        "arm_rs00": ImplicitActuatorCfg(
            joint_names_expr=["joint[4-6]"],
            joint_effort_limit=14.0,
            joint_velocity_limit=10.0,
            stiffness={k: REBOT_B601RS_MIT_KP[k] for k in ("joint4", "joint5", "joint6")},
            damping={k: REBOT_B601RS_MIT_KD[k] for k in ("joint4", "joint5", "joint6")},
            armature=0.005,
        ),
        # The two gripper fingers. They slide (prismatic joints), so the units are metres, not radians.
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint[1-2]"],
            joint_effort_limit=40.0,
            joint_velocity_limit=0.2,
            stiffness=500.0,
            damping=25.0,
            armature=0.002,
        ),
    },
    # 1.0 = the soft joint limits used by the simulator are exactly the limits written in the USD file.
    soft_joint_pos_limit_factor=1.0,
)
"""Default configuration of the reBot Arm B601-RS with RobStride MIT PD gains."""

# ``clone`` makes an independent deep copy, so editing the gains below does not change ``REBOT_B601RS_CFG``.
# NOTE: this variant is currently exported but not used by any task yet.
REBOT_B601RS_HIGH_PD_CFG: ArticulationCfg = clone(REBOT_B601RS_CFG)
REBOT_B601RS_HIGH_PD_CFG.actuators["arm_rs06"].stiffness = {
    "joint1": 200.0,
    "joint2": 300.0,
    "joint3": 300.0,
}
REBOT_B601RS_HIGH_PD_CFG.actuators["arm_rs06"].damping = {
    "joint1": 20.0,
    "joint2": 30.0,
    "joint3": 30.0,
}
REBOT_B601RS_HIGH_PD_CFG.actuators["arm_rs00"].stiffness = 150.0
REBOT_B601RS_HIGH_PD_CFG.actuators["arm_rs00"].damping = 15.0
"""Stiffer PD variant of the reBot Arm B601-RS for Cartesian IK control."""

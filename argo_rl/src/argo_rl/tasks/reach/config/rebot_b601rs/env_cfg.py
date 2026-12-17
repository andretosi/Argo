# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configurations for the reBot Arm B601-RS reach task.

This file takes the generic reach environment (``reach_env_cfg.py``) and fills in everything that is specific to the
B601-RS: which robot to load, which joints and link to use, and how the policy's actions are applied.

Presets (alternatives selectable from the command line, for example ``presets=newton_ik``):

* Arm control: ``joint_pos`` (default; the policy outputs joint angles), ``newton_ik`` (the policy outputs a small
  Cartesian motion of the end effector, solved by Newton's inverse kinematics) and ``diffik`` (same idea, solved by
  Isaac Lab's differential IK). "Inverse kinematics" = computing the joint angles that put the tip at a given place.
* Gripper control: ``none`` (default; the gripper is not controlled) and ``binary`` (open/close).
"""

from __future__ import annotations

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import mdp
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab_newton.controllers.ik.newton_ik_objectives_cfg import (
    NewtonIKJointLimitObjectiveCfg,
    NewtonIKPoseObjectiveCfg,
)
from isaaclab_newton.controllers.ik.newton_ik_solver_cfg import NewtonIKSolverCfg
from isaaclab_newton.envs.mdp.actions.newton_ik_actions_cfg import (
    NewtonInverseKinematicsActionCfg,
)

from isaaclab_tasks.utils import PresetCfg

from argo_rl.assets import (
    REBOT_B601RS_ARM_JOINT_NAMES,
    REBOT_B601RS_CFG,
    REBOT_B601RS_EE_BODY_NAME,
    REBOT_B601RS_GRIPPER_CLOSED_POS,
    REBOT_B601RS_GRIPPER_JOINT_NAMES,
    REBOT_B601RS_GRIPPER_OPEN_POS,
)

from ...reach_env_cfg import ReachEnvCfg


@configclass
class RebotB601RsArmActionCfg(PresetCfg):
    """Arm controller presets for the reBot Arm B601-RS."""

    # Default: the policy outputs 6 numbers, one per joint. Each number is multiplied by ``scale`` (0.5 rad) and
    # added to the default pose to get the joint target (``use_default_offset=True``).
    joint_pos: mdp.JointPositionActionCfg = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(REBOT_B601RS_ARM_JOINT_NAMES),
        scale=0.5,
        use_default_offset=True,
    )
    # The policy outputs a small *relative* pose change (x, y, z, roll, pitch, yaw) of the end effector; Newton's
    # inverse-kinematics solver ("lm" = Levenberg-Marquardt, an iterative method) finds the matching joint angles.
    newton_ik: NewtonInverseKinematicsActionCfg = NewtonInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=list(REBOT_B601RS_ARM_JOINT_NAMES),
        controller=NewtonIKSolverCfg(
            optimizer="lm",
            jacobian_mode="analytic",
            iterations=4,
        ),
        objectives=[
            # Goal 1: move the end effector. The ``scale`` converts action units into metres (first 3) and
            # radians (last 3). Orientation errors count twice as much as position errors.
            NewtonIKPoseObjectiveCfg(
                body_name=REBOT_B601RS_EE_BODY_NAME,
                command_type="pose",
                use_relative_mode=True,
                scale=(0.05, 0.05, 0.05, 0.25, 0.25, 0.25),
                rotation_weight=2.0,
            ),
            # Goal 2 (weak): stay away from the joint limits.
            NewtonIKJointLimitObjectiveCfg(weight=0.1),
        ],
    )
    # Same idea as ``newton_ik`` but with Isaac Lab's own "differential IK" controller (damped least squares).
    diffik: DifferentialInverseKinematicsActionCfg = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=list(REBOT_B601RS_ARM_JOINT_NAMES),
        body_name=REBOT_B601RS_EE_BODY_NAME,
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            ik_params={"lambda_val": 0.01},
        ),
        scale=(0.05, 0.05, 0.05, 0.5, 0.5, 0.5),
    )
    default: mdp.JointPositionActionCfg = joint_pos


@configclass
class RebotB601RsGripperActionCfg(PresetCfg):
    """Optional gripper controller presets for the reBot Arm B601-RS."""

    # Default: no gripper action, so the policy output has 6 numbers (arm only).
    none: ActionTerm | None = None
    # One extra policy output: a positive value opens both fingers, a negative value closes them.
    binary: mdp.BinaryJointPositionActionCfg = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(REBOT_B601RS_GRIPPER_JOINT_NAMES),
        open_command_expr={name: REBOT_B601RS_GRIPPER_OPEN_POS for name in REBOT_B601RS_GRIPPER_JOINT_NAMES},
        close_command_expr={name: REBOT_B601RS_GRIPPER_CLOSED_POS for name in REBOT_B601RS_GRIPPER_JOINT_NAMES},
    )
    default: ActionTerm | None = none


@configclass
class RebotB601RsReachEnvCfg(ReachEnvCfg):
    """reBot Arm B601-RS end-effector pose reach environment configuration."""

    def __post_init__(self) -> None:
        """Configure the B601-RS robot, safe 70% reach workspace, and MDP terms."""
        # First apply all the generic reach settings, then override what is robot-specific.
        super().__post_init__()

        # Insert the B601-RS into the scene (``replace`` returns a modified copy, so the shared config is
        # untouched). ``{ENV_REGEX_NS}`` expands to the name of each parallel environment.
        self.scene.robot = replace(REBOT_B601RS_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        # Tuning of the "newton_steel" physics preset for this small robot.
        steel_solver = self.sim.physics.newton_steel.solver_cfg
        steel_solver.iterations = 4
        steel_solver.update_mass_matrix_interval = 4
        steel_solver.articulation_constraint_max = 16
        steel_solver.filter_fixed_root_contacts = True

        self.actions.arm_action = RebotB601RsArmActionCfg()
        self.actions.gripper_action = RebotB601RsGripperActionCfg()

        # ``SceneEntityCfg`` says "this term applies to these joints / links of the robot".
        arm_cfg = SceneEntityCfg("robot", joint_names=list(REBOT_B601RS_ARM_JOINT_NAMES))
        gripper_cfg = SceneEntityCfg("robot", joint_names=list(REBOT_B601RS_GRIPPER_JOINT_NAMES))
        ee_cfg = SceneEntityCfg("robot", body_names=[REBOT_B601RS_EE_BODY_NAME])

        # The policy observes only the 6 arm joints, not the gripper fingers.
        self.observations.policy.joint_pos.params = {"asset_cfg": arm_cfg}
        self.observations.policy.joint_vel.params = {"asset_cfg": arm_cfg}

        # At reset, randomise only the arm joints (the +-0.25 rad range repeats the generic default on purpose).
        self.events.reset_robot_joints = replace(
            self.events.reset_robot_joints,
            params={
                "asset_cfg": arm_cfg,
                "position_range": (-0.25, 0.25),
                "velocity_range": (0.0, 0.0),
            },
        )
        # At reset, put the gripper fingers back at their default position (range (0, 0) = no randomisation).
        self.events.reset_robot_fingers = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": gripper_cfg,
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
            },
        )

        # All "reach" rewards are measured on the end-effector link; the velocity penalty on the arm joints.
        self.rewards.end_effector_position_tracking.params["asset_cfg"] = ee_cfg
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"] = ee_cfg
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"] = ee_cfg
        self.rewards.joint_vel.params["asset_cfg"] = arm_cfg

        # Target box stays within ~70% of B601-RS reach (754 mm max) to match hardware limits: staying farther
        # out for a long time makes joint 2 of the real arm enter stall protection (see the Seeed guides).
        self.commands.ee_pose.body_name = REBOT_B601RS_EE_BODY_NAME
        self.commands.ee_pose.ranges.pos_x = (0.25, 0.45)
        self.commands.ee_pose.ranges.pos_y = (-0.20, 0.20)
        self.commands.ee_pose.ranges.pos_z = (0.18, 0.45)
        self.commands.ee_pose.ranges.roll = (0.0, 0.0)
        self.commands.ee_pose.ranges.pitch = (-0.3, 0.3)
        self.commands.ee_pose.ranges.yaw = (-0.8, 0.8)


@configclass
class RebotB601RsReachPlayEnvCfg(RebotB601RsReachEnvCfg):
    """Evaluation and visualization configuration for the B601-RS reach task."""

    def __post_init__(self) -> None:
        """Configure fewer environments and disable observation noise for evaluation."""
        super().__post_init__()
        # Only 16 robots, closer together, so that they are all visible at once in the viewer.
        self.scene.num_envs = 16
        self.scene.env_spacing = 1.5
        # No sensor noise when we just want to watch / evaluate a trained policy.
        self.observations.policy.enable_corruption = False

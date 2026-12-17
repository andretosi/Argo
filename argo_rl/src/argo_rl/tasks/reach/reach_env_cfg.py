# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for fixed-base manipulator end-effector reach environments.

What is the "reach" task?
    A random target pose (a position plus an orientation in space) is shown to the robot every few seconds. The
    robot must move the tip of its arm (the *end effector*) onto that target. A neural network (the *policy*) learns
    how to do it by trial and error: this is Reinforcement Learning (RL).

How is this file organised?
    Isaac Lab describes an RL environment with small configuration classes, one per "manager":

    * ``ReachSceneCfg``     - what exists in the 3D world (ground, table, robot, light).
    * ``CommandsCfg``       - the target the robot must reach.
    * ``ActionsCfg``        - how the policy's numbers are turned into robot motion.
    * ``ObservationsCfg``   - what the policy is allowed to "see".
    * ``EventCfg``          - things that happen at reset (e.g. randomised starting pose).
    * ``RewardsCfg``        - the score the policy tries to maximise.
    * ``TerminationsCfg``   - when an episode ends.
    * ``CurriculumCfg``     - how the difficulty/penalties change during training.
    * ``ReachEnvCfg``       - puts everything together.

    ``MISSING`` marks values that are *not* decided here: robot-specific files (for example
    ``config/rebot_b601rs/env_cfg.py``) must fill them in before the environment can be created.
"""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, SteelSolverCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from . import mdp


@configclass
class ReachPhysicsCfg(PresetCfg):
    """Multi-backend physics presets for manipulator reach environments.

    A *preset* is a named alternative. The same environment can run on different physics engines, chosen from the
    command line with ``physics=<name>`` (for example ``physics=newton_steel``). ``default`` is used when nothing
    is specified.
    """

    # NVIDIA PhysX through Isaac Sim (needs a GPU and the ``isaacsim`` extra).
    isaacsim_physx: PhysxCfg = PhysxCfg(bounce_threshold_velocity=0.2)
    # Standalone PhysX that does not need the full Isaac Sim application.
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    # "physx" automatically picks one of the two PhysX flavours above.
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)

    # Newton + MuJoCo-Warp solver: works on CPU too, so it is the default for development without a GPU.
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            # Upper bounds on the number of constraints/contacts the solver reserves memory for.
            njmax=100,
            nconmax=20,
            cone="pyramidal",
            integrator="implicitfast",
            impratio=1,
        ),
        # Number of physics sub-steps for every simulation step (more = more accurate, slower).
        num_substeps=2,
        debug_mode=False,
        # CUDA graphs speed up GPU execution; they are ignored when running on CPU.
        use_cuda_graph=True,
    )
    # Newton with the "Steel" solver (an alternative to MuJoCo-Warp).
    newton_steel: NewtonCfg = NewtonCfg(
        solver_cfg=SteelSolverCfg(
            update_mass_matrix_interval=2,
            enable_joint_limits=True,
            enable_joint_velocity_limits=True,
            joint_limit_activation_gap=0.1,
            articulation_constraint_max=64,
            free_body_constraint_max=32,
        ),
        num_substeps=2,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    """Configuration for a tabletop scene with a fixed-base robotic arm."""

    # Large flat floor, placed 1.05 m below the origin so that the table top sits at height z = 0.
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    # A simple box acting as the table the arm is mounted on. ``{ENV_REGEX_NS}`` is replaced by the name of each
    # cloned environment, so every parallel copy gets its own table.
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.35, 0.0, -0.5)),
        spawn=sim_utils.CuboidCfg(
            # Width x depth x height in metres.
            size=(0.9, 1.2, 1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
    )

    # The robot is robot-specific, so it is provided by the subclass (see ``config/<robot>/env_cfg.py``).
    robot: ArticulationCfg = MISSING

    # Soft light coming from every direction, only needed for rendering.
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


@configclass
class CommandsCfg:
    """Command terms for the reach MDP.

    A *command* is the goal given to the policy. Here it is a random pose (position + orientation) for the end
    effector, expressed relative to the robot base.
    """

    ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        # Which link of the robot must reach the target; set by the robot-specific configuration.
        body_name=MISSING,
        # The target is re-drawn every 4 seconds (min = max, so the interval is fixed).
        resampling_time_range=(4.0, 4.0),
        # Draw a small marker in the viewer at the target position.
        debug_vis=True,
        # Random target is drawn uniformly inside these ranges (metres for positions, radians for angles).
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.45),
            pos_y=(-0.20, 0.20),
            pos_z=(0.18, 0.45),
            roll=(0.0, 0.0),
            pitch=MISSING,
            yaw=(-0.8, 0.8),
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the reach MDP.

    An *action* is the vector of numbers the policy outputs at each step.
    """

    # How the arm joints are driven (joint targets, inverse kinematics, ...): chosen by the robot-specific file.
    arm_action: ActionTerm = MISSING
    # Optional gripper control. ``None`` means the gripper is not controlled by the policy.
    gripper_action: ActionTerm | None = None


@configclass
class ObservationsCfg:
    """Observation specifications for the reach MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy group.

        The policy only sees these quantities (concatenated into a single vector of numbers).
        """

        # Joint angles relative to the default pose, with a little random noise (like a real, imperfect encoder).
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        # Joint velocities relative to the default (zero), also with noise.
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        # The current target pose that must be reached.
        pose_command = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "ee_pose"},
        )
        # The action the policy chose at the previous step (helps it produce smooth motion).
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            """Enable the noise above and merge all terms into one flat vector."""
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset and domain randomization events for reach.

    Randomising the starting pose makes the policy more robust: it learns to work from many initial situations,
    not just a single one.
    """

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        # ``reset`` = executed every time an episode starts.
        mode="reset",
        params={
            # Add a random offset in [-0.25, 0.25] rad to the default joint angles, with zero velocity.
            "position_range": (-0.25, 0.25),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the reach MDP.

    The reward is the "score" of the policy at each step: a weighted sum of the terms below. A *negative* weight
    makes the term a penalty (for example, the position error); a positive weight makes it a bonus.
    """

    # Penalty proportional to the distance between end effector and target position.
    end_effector_position_tracking = RewTerm(
        func=mdp.position_command_error,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "command_name": "ee_pose",
        },
    )
    # Bonus that becomes large only when the end effector is very close (within ~0.1 m) to the target:
    # it encourages precision, not only getting roughly near.
    end_effector_position_tracking_fine_grained = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "std": 0.1,
            "command_name": "ee_pose",
        },
    )
    # Penalty for pointing the end effector in the wrong direction.
    end_effector_orientation_tracking = RewTerm(
        func=mdp.orientation_command_error,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "command_name": "ee_pose",
        },
    )

    # Small penalties on abrupt changes of action and on fast joint motion, to get smooth and safe movements.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.0001)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the reach MDP."""

    # The only way an episode ends is the time limit (``time_out=True`` marks it as a timeout, not a failure).
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """Curriculum terms for the reach MDP.

    A *curriculum* changes the difficulty during training. Here the smoothness penalties start tiny (so the robot
    first learns to reach at all) and become 50 times / 10 times stronger after 4500 steps (so it then learns to
    move smoothly).
    """

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -0.005, "num_steps": 4500},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -0.001, "num_steps": 4500},
    )


@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the end-effector pose tracking reach environment."""

    # 4096 environments are simulated in parallel by default (GPU training); each is 2.5 m apart from the next.
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        """Configure simulation defaults and multi-backend physics."""
        # The policy acts once every 4 physics steps (its "control frequency" is 120 / 4 = 30 Hz).
        self.decimation = 4
        # Each episode lasts 10 simulated seconds.
        self.episode_length_s = 10.0
        # Duration of one physics step: 1/120 s.
        self.sim.dt = 1.0 / 120.0
        # Refresh the viewer once per policy step.
        self.sim.render_interval = self.decimation
        self.sim.physics = ReachPhysicsCfg()
        # Initial camera position (x, y, z) of the viewer.
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(1.4, 1.4, 1.0))

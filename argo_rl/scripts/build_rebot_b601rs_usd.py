# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert the official reBot Arm B601-RS URDF into a multi-physics OpenUSD asset.

Background for non-experts:
    * URDF is the standard XML format in which robot makers describe a robot (links, joints, masses, meshes).
    * USD is the 3D scene format used by Isaac Sim / Isaac Lab / Newton. The simulator cannot load a URDF
      efficiently, so it is converted once into USD, and the result is stored in ``assets/data/robots``.

Run it only when the robot model changes (see the project README):
    uv run --extra importers python scripts/build_rebot_b601rs_usd.py --urdf <path/to/ReBot_Arm_RS.urdf>
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from pxr import Usd, UsdPhysics

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

from argo_rl.assets import ARGO_RL_ASSETS_DIR

# Name of the generated folder and of the main USD file.
ASSET_NAME = "rebot_b601rs"

# Spring stiffness [Nm/rad for arm joints, N/m for fingers] and damping written into the USD as the default motor
# behaviour. The arm values copy the official RobStride MIT gains (the same numbers are repeated in
# ``argo_rl/assets/robots/rebot_b601rs.py``; if you change one place, change the other).
STIFFNESS_DICT: dict[str, float] = {
    "joint1": 50.0,
    "joint2": 150.0,
    "joint3": 150.0,
    "joint4": 50.0,
    "joint5": 50.0,
    "joint6": 50.0,
    "gripper_joint1": 500.0,
    "gripper_joint2": 500.0,
}

# Matching damping values (see the comment above).
DAMPING_DICT: dict[str, float] = {
    "joint1": 3.0,
    "joint2": 10.0,
    "joint3": 10.0,
    "joint4": 5.0,
    "joint5": 4.0,
    "joint6": 4.0,
    "gripper_joint1": 25.0,
    "gripper_joint2": 25.0,
}


def _default_urdf_path() -> Path:
    """Return the default path to the official B601-RS URDF.

    The URDF comes from a local clone of Seeed's ``reBotArm_control_py`` repository, kept in the untracked folder
    ``_references/`` at the repository root. Pass ``--urdf`` to use a file stored elsewhere.
    """
    # ``__file__`` = scripts/build_rebot_b601rs_usd.py, so ``parents[2]`` is the repository root.
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "_references" / "reBotArm_control_py" / "urdf" / "RS" / "urdf" / "ReBot_Arm_RS.urdf"


def _summarize_usd(usd_path: Path) -> None:
    """Print physics variants, links, joints, and total mass of the generated USD stage.

    This is a quick sanity check so that the person running the script can see that the conversion produced a
    sensible robot (expected: about 6.55 kg in total, 6 revolute and 2 prismatic joints).
    """
    # A "stage" is a loaded USD scene.
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open generated USD stage: {usd_path}")

    default_prim = stage.GetDefaultPrim()
    # "Variants" are alternative versions of the same asset (here: one physics description per simulator).
    variants: list[str] = []
    if default_prim.IsValid() and default_prim.GetVariantSets().HasVariantSet("Physics"):
        variants = list(default_prim.GetVariantSet("Physics").GetVariantNames())

    total_mass = 0.0
    rigid_bodies: list[str] = []
    joints: list[str] = []

    # Visit every object ("prim") of the scene and collect rigid bodies, masses and joints.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_bodies.append(prim.GetName())
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            if mass_attr is not None:
                total_mass += float(mass_attr)
        if prim.IsA(UsdPhysics.Joint):
            joints.append(f"{prim.GetName()} ({prim.GetTypeName()})")

    print(f"Generated USD: {usd_path}")
    print(f"Physics variants: {variants}")
    print(f"Rigid bodies ({len(rigid_bodies)}): {rigid_bodies}")
    print(f"Joints ({len(joints)}): {joints}")
    print(f"Total mass: {total_mass:.4f} kg")


def build_b601rs_usd(urdf_path: Path, output_dir: Path) -> Path:
    """Convert the B601-RS URDF to a multi-physics USD asset and return the main .usda path.

    Args:
        urdf_path: Path to ``ReBot_Arm_RS.urdf``. The mesh files it references must be at their original relative
            location (``../meshes/``).
        output_dir: Folder in which the ``rebot_b601rs/`` asset folder is created.

    Returns:
        Path of the generated main ``.usda`` file.
    """
    urdf_path = urdf_path.resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy to a temporary sibling file named `rebot_b601rs.urdf` so relative `../meshes/`
    # paths resolve identically while UrdfConverter emits `{output_dir}/rebot_b601rs/`.
    temp_urdf = urdf_path.parent / f"{ASSET_NAME}.urdf"
    shutil.copy2(urdf_path, temp_urdf)
    try:
        converter_cfg = UrdfConverterCfg(
            asset_path=str(temp_urdf),
            usd_dir=str(output_dir),
            # Overwrite any previous conversion.
            force_usd_conversion=True,
            # The base is bolted to the world later, in the robot configuration (``fix_root_link=True``).
            fix_base=False,
            # Keep every link, even the ones connected by fixed joints (e.g. the end-effector link).
            merge_fixed_joints=False,
            self_collision=False,
            robot_type="Manipulator",
            # Produce the multi-file, multi-simulator layout (physics / physx / mujoco variants).
            run_asset_transformer=True,
            run_multi_physics_conversion=True,
            # Motors: position-controlled with the spring/damper values defined at the top of this file.
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=STIFFNESS_DICT,
                    damping=DAMPING_DICT,
                ),
            ),
        )
        converter = UrdfConverter(converter_cfg)
        usd_path = Path(converter.usd_path)
    finally:
        # Always remove the temporary copy, even if the conversion failed.
        if temp_urdf.exists():
            temp_urdf.unlink()

    _summarize_usd(usd_path)
    return usd_path


def main() -> None:
    """Parse CLI arguments and build the reBot B601-RS USD asset."""
    # Command-line options: both have defaults, so the script also runs with no arguments.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--urdf",
        type=Path,
        default=_default_urdf_path(),
        help="Path to the official ReBot_Arm_RS.urdf file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ARGO_RL_ASSETS_DIR / "robots",
        help="Target directory where the `rebot_b601rs/` USD folder will be created.",
    )
    args = parser.parse_args()
    build_b601rs_usd(args.urdf, args.output_dir)


if __name__ == "__main__":
    main()

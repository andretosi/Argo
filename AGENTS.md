# Argo Repository & Agent Guidelines

## Core Principle
- **Ask before acting**: Whenever requirements, architectural choices, new dependencies, or repository conventions are ambiguous, ask the user for clarification before making changes.
- **No dead files or AI slop**: Every file and code path in the repository must have a clear, active purpose. Keep changes minimal, well-understood, and explainable.
- **No secrets or binaries**: Never commit credentials, API keys, debug logs, `.zip` archives, local virtual environments, IDE configs, or unapproved binary files (the repository is public).

## Git, Branching & Pull Requests
- **Never modify `.gitignore` or `.git`-related config files** unless explicitly instructed by the repository maintainer. For machine-local ignores, use `.git/info/exclude`.
- **Branching**: `main` must always remain clean, stable, and passing CI. Develop each feature or fix on a dedicated, small, self-contained branch off `main` (do not share feature branches).
- **PR & squash-merge title convention**:
  `[{AREA}-{V}] {Description}`
  - `AREA`: `ARGO` | `AI` | `SIMULATION` | `INTEGRATION`
  - `V`: `0` (Major feature) | `1` (Small feature) | `2` (Bug fix)
  - Examples: `[ARGO-0] Restructuring, Cleanup`, `[SIMULATION-1] Make environment multithreaded`, `[AI-0] SAC implementation`
- **Dependencies**: Avoid adding new library requirements unless strictly necessary and explicitly agreed upon.

## Python Coding Standards, Linting & Testing
- **Language**: All code, identifiers, comments, and docstrings must be written in **English**.
- **Portability**: Never hardcode absolute paths or machine-local paths in code.
- **Naming conventions (PEP 8)**:
  - Files and modules: `snake_case` (all test files must start with `test_`).
  - Classes: `PascalCase`.
  - Functions, methods, arguments, local variables: `snake_case` (standard mathematical notation exceptions such as `Kp`, `Kv`, `R`, `V` are allowed when they improve readability).
  - Module-level constants: `UPPER_CASE`.
- **Mandatory type annotations**: Every function and method must have complete parameter and return type annotations (use modern Python syntax: `list[int]`, `X | None`). Avoid `Any` unless a value is genuinely dynamic.
- **Linter & formatter**:
  - Never weaken or modify linter/formatter settings in `pyproject.toml` or `.pre-commit-config.yaml`.
  - Root CI (`.github/workflows/tests.yml`) runs `ruff==0.17.3` (`ruff check .` and `ruff format --check .`) from the repository root using root `pyproject.toml` (`line-length = 100`, strict `ANN` type checks).
  - When editing `argo_rl/` (which also defines `argo_rl/pyproject.toml`), always include full type annotations (`ANN`) and verify formatting/linting so root CI does not fail.
- **Testing & coverage**:
  - Maintain **> 90% code coverage** (`pytest --cov` in `ml_training/`).
  - Add or update tests for every new feature or bug fix and verify tests pass before considering work complete.

## Project Structure & ML Workflows

### 1. `ml_training/` (MuJoCo + Stable-Baselines3 SpotMicro stack)
- **Single-YAML reproducibility**: Every training run must be fully defined by a YAML config under `ml_training/training/configs/` passed to `training/train.py`. Do not change existing default parameters unless prior runs are explicitly deemed obsolete.
- **Notebooks**: Use Jupyter notebooks strictly for exploration/prototyping, never for multiprocessing training workloads.
- **Container compatibility**: All `ml_training` code must run cleanly inside the Docker environment (`cd ml_training && ./run_container.sh`).
- **Experiment tracking**: Official training runs report logs, metrics, configs, checkpoints, and final weights/state snapshots to Databricks via MLflow (in addition to local saves consumed by `training/evaluate.py`).

### 2. `argo_rl/` (Isaac Lab downstream package)
- **Single codebase & simplicity**: Keep all new RL/robotics work in a single Isaac Lab codebase with minimal infrastructure complexity; every line of code must be readable and understood.
- **Environment & tooling**: Standard `uv` `src/` package (`cd argo_rl && uv sync`). Run checks via `uv run pytest` and `uv run pre-commit run --all-files`.
- **Local development & testing (no Docker)**:
  - **Without NVIDIA GPU**: Run Isaac Lab with **Newton on CPU**, using simplified sensor/digital-twin implementations where necessary.
  - **With NVIDIA GPU**: Run Isaac Lab with **Newton** or **Isaac Sim** as needed.
  - **Sensor interface parity**: Simplified (CPU) and full (GPU/Isaac Sim) sensor implementations must expose the **exact same observation/interface** to the policy so GPU-trained policies can be downloaded and tested locally on CPU.
- **Training workflow (Docker on GPU)**:
  - Official training runs always execute in **Docker on GPU**, using **Newton by default** and **Isaac Sim only when needed**.
  - Every experiment must be uniquely reproducible from a **Git commit + YAML configuration file** and launchable via a **single command** (supporting handoff from non-GPU developers to teammates with GPUs or a future shared training server).
  - Metrics, configs, checkpoints, and trained policies are automatically logged/uploaded to **Databricks via MLflow** so developers can download and evaluate them locally.
- **Task architecture**: Task families live under `argo_rl/src/argo_rl/tasks/<family>/` (`mdp/` for shared MDP terms, `config/<robot>/` for robot scene, Gym registration, and RL agent configs). Register new tasks in `tests/test_registration.py`.
- **Assets**: Project-owned robot assets live under `argo_rl/src/argo_rl/assets/data/` and must be referenced through `argo_rl.assets.ARGO_RL_ASSETS_DIR` (confirm with the maintainer whether new `.usd`/mesh files should use Git LFS or an external download script before committing binaries).

## Local Reference Material (reBot Arm B601-RS & Working Notes)
These local files/directories are kept untracked via `.git/info/exclude`. Never commit them unless explicitly instructed, and consult them before guessing hardware parameters, joint/gripper conventions, or Isaac Lab setups for the **reBot Arm B601-RS**:
- **`seeed guides/`**: Local Seeed Studio wiki documentation for the **B601-RS** (RobStride RS variant — do not mix with the `DM` Damiao variant):
  - `reBot_Arm_B601_RS_isaacsim (1).md`: Isaac Sim integration (`Seeed-Projects/reBot-Isaacsim`), USD asset (`RS-rebot-dev-arm.usda`), 6-DoF + gripper prismatic mapping (`0`–`0.05` m).
  - `reBot_Arm_B601_RS_control_mit (1).md`: RobStride motor specs (`RS06` for J1–J3, `RS00` for J4–J6 and J7 gripper), CAN @ 1 Mbps, MIT `kp`/`kd`, joint ranges, and 70% workspace safety limit.
  - `reBot_Arm_B601_RS_ROS2_Integration (1).md`: ROS 2 workspace (`reBotArmController_ROS2`), URDF/Xacro (`ReBot_Arm_RS.urdf`, `rebotarm_rs.urdf.xacro`), frames (`base_link`, `gripper_end`, `gripper_tcp`), MoveIt 2.
  - `reBot_Arm_B601_RS_pinocchio (1).md`: `reBotArm_control_py`, Pinocchio FK/IK, gravity compensation, `config/rebotarm_rs.yaml`.
  - `reBot_Arm_B601_RS_Getting_Started (1).md`: Hardware setup, CAN bring-up, joint zero calibration.
  - `reBot_Arm_B601_RS_Lerobot (1).md` & `reBot_Arm_B601_RS_Bimanual (1).md`: LeRobot teleoperation, data collection, ACT training.
  - `reBot_Arm_B601_RS_Grasping_Demo (1).md`, `reBot_Arm_B601_RS_Python_Visual_Grasping (1).md`, `reBot_Arm_B601_RS_Agent (1).md`, `reBot_Arm_B601_RS_Camera_Follow (1).md`, `reBot_Arm_B601_RS_Web_Simulator_Developer_Guide (1).md`: Visual grasping, hand-eye calibration, wrist camera tracking, and MuJoCo/Three.js web simulator.
- **`esempi di progetti che hanno implementato il braccio con isaac lab.md`**: External reference repositories implementing the B601 arm in Isaac Lab (check this file for updated links, e.g., `Yakamoz-27/rebot-b601-pingpong`).
- **`_references/`**: Local clones of external reference repositories (excluded via `.git/info/exclude`, never commit):
  - `_references/rebot-b601-pingpong/`: Complete Isaac Lab 3.0 + MuJoCo implementation of the B601-RS (`source/rebot_lab/assets.py`, `source/rebot_lab/spec.py`, `tasks/reach/`). Consult this for B601-RS Isaac Lab 3.0 URDF import, actuator gains (`MIT_KP`/`MIT_KD`), and joint limits.
  - `_references/reBotArm_control_py/`: Official Seeed B601-RS SDK containing `urdf/RS/urdf/ReBot_Arm_RS.urdf`, visual/collision STL meshes, and `config/rebotarm_rs.yaml` (official RobStride MIT gains and limits).
- **`Development & Training Workflow.md`** & **`SOFTWARE + AI, REPO & CODING GUIDELINES.md`**: Local workflow notes and original maintainer guideline document.

# simulation

This package is the starting point for ARGO tasks. The Go2 example below comes from Isaac Lab.
The project has no custom tasks yet.

## Installation

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The Go2 example was tested on Ubuntu in WSL2 with an NVIDIA GPU and the Newton backend.
Isaac Sim is optional.

Start in the root of the ARGO checkout. Keep `IsaacLab` next to it, with that exact capitalization.
The editable paths in `simulation/pyproject.toml` point to this checkout. The lockfile records the paths,
so use the tested Isaac Lab revision below to reproduce the setup.

If you already have an `IsaacLab` checkout there, skip the clone and check its revision before switching.

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab switch --detach 2933cb3caf5bd21c8a60a71b9ad3950da972185b
cd simulation
uv sync --locked
```

## Check the Go2 environment

Run the following command from `simulation/` to simulate one Go2 for 500 steps without training or opening a window.

```bash
uv run --locked isaaclab zero_agent --task Isaac-Velocity-Flat-UnitreeGo2 --num_envs 1 --max_steps 500
```

The command should exit successfully. For an interactive view, replace `--max_steps 500` with `--viz newton`.

## Optional dependencies

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Rerun visualizer
uv run --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

After registering a task, list it with:

```bash
uv run isaaclab list_envs --show_presets
```

## Project structure

Add task packages under `src/simulation/tasks`. Import each task package from that directory so its Gymnasium
registrations load through the project's `isaaclab.tasks` entry point.

## Project assets

Keep project-owned USD files and related data under `src/simulation/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from simulation.assets import SIMULATION_ASSETS_DIR

robot_usd_path = SIMULATION_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `simulation.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

Run the following command to configure VS Code or Cursor.

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration includes the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.

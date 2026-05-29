# Wenzhuang Grasp Research Code

Consolidated **code-only** snapshot from local research projects (datasets, checkpoints, and simulation vendor trees are excluded).

## Layout

| Path | Source |
|------|--------|
| `disk3/grasp-dev/` | `/media/disk3/wenzhuang/grasp-dev` |
| `disk3/DexGraspNet/` | `/media/disk3/wenzhuang/DexGraspNet` |
| `disk2/DRO-Grasp/` | `/media/disk2/wenzhuang/DRO-Grasp` |
| `disk2/backup/` | `/media/disk2/wenzhuang/backup` (code projects only) |
| `disk4/grasp-dev/` | `/media/disk4/wenzhuang/grasp-dev` |
| `disk4/IsaacLab/` | `/media/disk4/wenzhuang/IsaacLab` |
| `disk4/setup.sh` | `/media/disk4/wenzhuang/setup.sh` |

## Excluded (not uploaded)

- `trajectory_data/`, `meshdata/`, `dexgraspnet-data/`, `Data/`, training checkpoints, W&B logs
- Isaac Sim / Isaac Gym vendor installs
- Large mesh/USD assets and archives

## Setup

Each subproject may have its own dependencies. See the README inside `DexGraspNet/` and project-specific `requirements.txt` files where present.

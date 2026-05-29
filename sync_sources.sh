#!/usr/bin/env bash
# Sync code from local disks into this repo (excludes data per .gitignore + rsync rules).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

RSYNC_EXCLUDES=(
  --exclude '.git/'
  --exclude '__pycache__/'
  --exclude 'wandb/'
  --exclude 'trajectory_data/'
  --exclude 'meshdata/'
  --exclude 'dexgraspnet-data/'
  --exclude 'isaacsim/'
  --exclude 'isaacsim-5.0/'
  --exclude 'isaacgym/'
  --exclude 'ckpt/'
  --exclude 'checkpoints/'
  --exclude 'output/'
  --exclude 'outputs/'
  --exclude 'validate_output/'
  --exclude 'vis_info/'
  --exclude 'tmp/'
  --exclude 'logs/'
  --exclude 'lightning_logs/'
  --exclude 'experiments/'
  --exclude 'graspdata/'
  --exclude 'dataset/'
  --exclude 'ready.zip'
  --exclude 'trajectory_data.zip'
  --exclude '*.pt'
  --exclude '*.pth'
  --exclude '*.ckpt'
  --exclude '*.safetensors'
  --exclude '*.npz'
  --exclude '*.h5'
  --exclude '*.pkl'
  --exclude '*.zip'
  --exclude '*.tar'
  --exclude '*.tar.gz'
)

sync_dir() {
  local src="$1"
  local dest="$2"
  if [[ ! -d "$src" ]]; then
    echo "SKIP (missing): $src"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  echo "SYNC $src -> $dest"
  rsync -a --delete "${RSYNC_EXCLUDES[@]}" "$src/" "$dest/"
}

# disk3 (explicit projects)
sync_dir /media/disk3/wenzhuang/grasp-dev "$ROOT/disk3/grasp-dev"
sync_dir /media/disk3/wenzhuang/DexGraspNet "$ROOT/disk3/DexGraspNet"

# disk2
sync_dir /media/disk2/wenzhuang/DRO-Grasp "$ROOT/disk2/DRO-Grasp"
for name in grasp-dev DexGraspNet IsaacLab LPI TorchSDF Autoaim DRO-Grasp grasp; do
  sync_dir "/media/disk2/wenzhuang/backup/$name" "$ROOT/disk2/backup/$name"
done

# disk4
sync_dir /media/disk4/wenzhuang/grasp-dev "$ROOT/disk4/grasp-dev"
sync_dir /media/disk4/wenzhuang/IsaacLab "$ROOT/disk4/IsaacLab"
if [[ -f /media/disk4/wenzhuang/setup.sh ]]; then
  mkdir -p "$ROOT/disk4"
  cp -a /media/disk4/wenzhuang/setup.sh "$ROOT/disk4/setup.sh"
fi

echo "Done. Review with: du -sh disk* && git status"

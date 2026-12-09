#!/bin/bash
#SBATCH --job-name=deeprtr-70min
#SBATCH --account=bfdu-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=48g
#SBATCH --mail-user=njhan2@illinois.edu
#SBATCH --mail-type=NONE
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

CODE_DIR=/work/nvme/bfdu/njhan2/DeepRTR
VENV=${VENV:-/work/nvme/bfdu/cs444/fa26/mp4/venv/bin/activate}
RESUME=${RESUME:-}   # set to a checkpoint path to continue a crashed run

cd "${CODE_DIR}"
source "${VENV}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

echo "SLURM_NODELIST: $SLURM_NODELIST"
nvidia-smi || true

echo "=== Training for 70 min ${RESUME:+(resuming from ${RESUME})} ==="
timeout --kill-after=60 4800 python -m deeprtr.train --preset main ${RESUME:+--resume "$RESUME"}
rc=$?
if [ "${rc}" -ne 0 ]; then
    echo "train exited with code ${rc}"
    exit "${rc}"
fi

echo "=== Test evaluation (best.pt) ==="
python -m deeprtr.test \
    --ckpt outputs/run_70min/checkpoints/best.pt \
    --batch_size 16 --num_workers 8

echo "Done. Outputs in ${CODE_DIR}/outputs/run_70min"
ls -R outputs/run_70min | head -30

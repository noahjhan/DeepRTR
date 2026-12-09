#!/bin/bash
#SBATCH --job-name=deeprtr-trial
#SBATCH --account=bfdu-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --time=00:06:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=48g
#SBATCH --mail-type=NONE
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

CODE_DIR=/work/nvme/bfdu/njhan2/DeepRTR
VENV=${VENV:-/work/nvme/bfdu/cs444/fa26/mp4/venv/bin/activate}

cd "${CODE_DIR}"
source "${VENV}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

echo "SLURM_NODELIST: $SLURM_NODELIST"
nvidia-smi || true

echo "=== Trial run (3 min train budget) ==="
timeout --kill-after=20 330 python -m deeprtr.train --preset trial
rc=$?
if [ "${rc}" -ne 0 ]; then
    echo "train exited with code ${rc}"
    exit "${rc}"
fi

echo "Done."
ls -R outputs/trial | head -30

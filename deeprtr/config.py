from dataclasses import dataclass, replace
from pathlib import Path
from deeprtr.paths import DATA_DIR, OUTPUT_DIR


@dataclass
class Config:
    # data
    image_size: int = 512
    batch_size: int = 4
    num_workers: int = 4
    train_csv: Path = DATA_DIR / "index" / "train.csv"
    val_csv: Path = DATA_DIR / "index" / "validation.csv"
    test_csv: Path = DATA_DIR / "index" / "test.csv"

    # optimization
    epochs: int = 50
    lr: float = 2e-4
    beta1: float = 0.5
    lambda_l1: float = 100.0
    seed: int = 42

    # logging 
    log_every: int = 50
    max_steps: int = 0
    max_val_batches: int = 0
    out_dir: Path = OUTPUT_DIR / "run"


def smoke_config(cfg: Config) -> Config:
    return replace(cfg, batch_size=1, num_workers=0, epochs=1, log_every=5,
                   max_steps=20, max_val_batches=4, out_dir=OUTPUT_DIR / "smoke")

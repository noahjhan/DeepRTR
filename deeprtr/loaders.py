import torch
from torch.utils.data import DataLoader
from deeprtr.dataset import RenderDataset, normalize
from deeprtr.paths import ROOT_DIR

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def make_loader(csv_path, config, train):
    dataset = RenderDataset(
        csv_path,
        image_size=config.image_size,
        preload=config.preload,
        as_uint8=config.as_uint8,
        root=ROOT_DIR,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0,
        generator=torch.Generator().manual_seed(config.seed) if train else None,
    )

def prepare_batch(batch, config, device):
    eevee, cycles = (t.to(device, non_blocking=True) for t in batch)
    if config.as_uint8:
        eevee, cycles = normalize(eevee), normalize(cycles)
    return eevee, cycles

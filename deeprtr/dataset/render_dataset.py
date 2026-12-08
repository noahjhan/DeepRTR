import csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

def normalize(image):
    return image.to(torch.float32).div(127.5).sub(1.0)

def get_image_size(n, s):
    return 2 * n * 3 * s * s / 1024**3

class RenderDataset(Dataset):
    def __init__(self, csv_file, image_size=512, preload=False, root=None, as_uint8=False):
        csv_file = Path(csv_file).resolve()
        self.base = Path(root).resolve() if root else csv_file.parent
        self.image_size = image_size
        self.as_uint8 = as_uint8
        self.eevee_cache = self.cycles_cache = None
        self.eevee_paths, self.cycles_paths = self.load_csv(csv_file)

        if preload:
            self.preload()

    def load_csv(self, csv_file):
        with open(csv_file, newline="") as f:
            reader = csv.DictReader(f)
            missing = {"eevee", "cycles"} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"csv file is missing column: {missing}")
            rows = list(reader)

        if not rows:
            raise ValueError("csv file is empty")

        eevee_paths = [self.resolve(r["eevee"]) for r in rows]
        cycles_paths = [self.resolve(r["cycles"]) for r in rows]

        for path in eevee_paths + cycles_paths:
            if not path.is_file():
                raise FileNotFoundError(f"image not found at {path}")

        return eevee_paths, cycles_paths

    def resolve(self, filepath):
        filepath = filepath.strip()
        if not filepath:
            raise ValueError("csv file missing image paths")
        path = Path(filepath).expanduser()
        return path if path.is_absolute() else self.base / path

    def load_image(self, path):
        expected = (self.image_size, self.image_size)
        with Image.open(path) as image:
            if image.size != expected:
                raise ValueError(f"expected image size {expected}, got {image.size} for {path}")
            array = np.array(image.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def preload(self):
        n, s = len(self), self.image_size
        print(f"preloading {n} pairs (~{get_image_size(n, s):.2f} GiB)...")

        self.eevee_cache = torch.empty(n, 3, s, s, dtype=torch.uint8)
        self.cycles_cache = torch.empty(n, 3, s, s, dtype=torch.uint8)
        for i, (eevee, cycles) in enumerate(zip(self.eevee_paths, self.cycles_paths)):
            self.eevee_cache[i] = self.load_image(eevee)
            self.cycles_cache[i] = self.load_image(cycles)

        print("preloading complete")

    def __len__(self):
        return len(self.eevee_paths)

    def __getitem__(self, idx):
        if self.eevee_cache is None:
            eevee = self.load_image(self.eevee_paths[idx])
            cycles = self.load_image(self.cycles_paths[idx])
        else:
            eevee = self.eevee_cache[idx]
            cycles = self.cycles_cache[idx]

        if self.as_uint8:
            return eevee, cycles
        return normalize(eevee), normalize(cycles)

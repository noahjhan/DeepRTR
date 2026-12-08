import argparse
import torch
from deeprtr.config import Config
from deeprtr.networks import UNetGenerator
from deeprtr.paths import OUTPUT_DIR
from deeprtr.train import evaluate, get_device, make_loader

# evaluates best model against test set 
# prints losses and signal-to-noise
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(OUTPUT_DIR / "run" / "checkpoints" / "best.pt"))
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    args = p.parse_args()

    cfg = Config(batch_size=args.batch_size, num_workers=args.num_workers)
    device = get_device()

    G = UNetGenerator().to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    G.load_state_dict(ckpt["G"])

    loader = make_loader(cfg.test_csv, cfg, train=False)
    l1, psnr = evaluate(G, loader, device)
    print(f"test ({len(loader.dataset)} pairs, epoch {ckpt['epoch']}) | "
          f"L1 {l1:.4f} | PSNR {psnr:.2f} dB")

if __name__ == "__main__":
    main()

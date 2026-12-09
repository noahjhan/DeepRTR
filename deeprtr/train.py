import argparse
import time
from dataclasses import fields, replace
import torch
from torch.utils.data import DataLoader
from deeprtr.config import Config, smoke_config, PRESETS
from deeprtr.dataset import RenderDataset
from deeprtr.losses import DiscriminatorLoss, GanLoss
from deeprtr.networks import PatchDiscriminator, UNetGenerator
from deeprtr.paths import ROOT_DIR

# returns device
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# returns a dataloader to grab batches
def make_loader(csv_path, cfg, train):
    dataset = RenderDataset(csv_path, image_size=cfg.image_size, root=ROOT_DIR)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
    )

@torch.no_grad()
def evaluate(G, loader, device, max_batches=0):
    G.eval()
    l1_sum, psnr_sum, n = 0.0, 0.0, 0
    for i, (eevee, cycles) in enumerate(loader):
        if max_batches and i >= max_batches:
            break

        eevee, cycles = eevee.to(device), cycles.to(device)
        generated = G(eevee)
        l1_sum += (generated - cycles).abs().mean(dim=(1, 2, 3)).sum().item()
        mse = ((generated - cycles) / 2).pow(2).mean(dim=(1, 2, 3))
        psnr_sum += (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).sum().item()
        n += eevee.size(0)

    G.train()
    return l1_sum / n, psnr_sum / n

def save_checkpoint(path, epoch, step, best_l1, elapsed, G, D, opt_g, opt_d):
    torch.save({"epoch": epoch, "step": step, "best_l1": best_l1, "elapsed": elapsed,
                "G": G.state_dict(), "D": D.state_dict(),
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict()}, path)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="tiny run to check for errors")
    p.add_argument("--preset", choices=list(PRESETS), default=None)
    for f in fields(Config):
        p.add_argument(f"--{f.name}", type=f.type)
    return p.parse_args()

def check(cfg, step, deadline=None):
    if cfg.max_steps and step >= cfg.max_steps:
        return True
    return deadline is not None and time.time() >= deadline


def train_step(G, D, opt_g, opt_d, d_loss_fn, g_loss_fn, eevee, cycles):
    generated = G(eevee)

    opt_d.zero_grad(set_to_none=True)
    d_loss, d_stats = d_loss_fn(D, eevee, cycles, generated)
    d_loss.backward()
    opt_d.step()

    opt_g.zero_grad(set_to_none=True)
    g_loss, g_stats = g_loss_fn(D, eevee, cycles, generated)
    g_loss.backward()
    opt_g.step()

    return d_stats, g_stats

# prints summary statistics each step
def logger(epoch, step, d_stats, g_stats):
    fields = [
        f"epoch {epoch}",
        f"step {step}",
        f"d {d_stats['d_loss']:.3f}",
        f"g_adv {g_stats['g_adv']:.3f}",
        f"g_l1 {g_stats['g_l1']:.4f}",
    ]
    print(" | ".join(fields))

def train_epoch(epoch, step, cfg, loader, device, G, D, opt_g, opt_d, d_loss_fn, g_loss_fn, deadline):
    for eevee, cycles in loader:
        eevee, cycles = eevee.to(device), cycles.to(device)
        d_stats, g_stats = train_step(G, D, opt_g, opt_d, d_loss_fn, g_loss_fn, eevee, cycles)
        step += 1

        if step % cfg.log_every == 0:
            logger(epoch, step, d_stats, g_stats)

        # if over max_steps
        if check(cfg, step, deadline):
            break
    return step


def validate_and_save(epoch, step, elapsed, best_l1, cfg, val_loader, device, ckpt_dir, G, D, opt_g, opt_d):
    val_l1, val_psnr = evaluate(G, val_loader, device, cfg.max_val_batches)
    print(f"== epoch {epoch} | val L1 {val_l1:.4f} | val PSNR {val_psnr:.2f} dB")

    # save last for resume
    if val_l1 < best_l1:
        best_l1 = val_l1
        save_checkpoint(ckpt_dir / "best.pt", epoch, step, best_l1, elapsed, G, D, opt_g, opt_d)
    save_checkpoint(ckpt_dir / "last.pt", epoch, step, best_l1, elapsed, G, D, opt_g, opt_d)
    return best_l1

def main():
    args = parse_args()

    # for mps test on MacBook
    cfg = Config()
    if args.smoke:
        cfg = smoke_config(cfg)
    elif args.preset:
        cfg = PRESETS[args.preset](cfg)
    overrides = {k: v for k, v in vars(args).items()
                 if k not in ("smoke", "preset") and v is not None}
    if "out_dir" in overrides:
        overrides["out_dir"] = ROOT_DIR / overrides["out_dir"]
    cfg = replace(cfg, **overrides)

    device = get_device()
    torch.manual_seed(cfg.seed)
    print(f"device: {device}\n{cfg}")

    ckpt_dir = cfg.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(cfg.train_csv, cfg, train=True)
    val_loader = make_loader(cfg.val_csv, cfg, train=False)
    print(f"train: {len(train_loader.dataset)} pairs, val: {len(val_loader.dataset)} pairs")

    # from networks/*py and losses.py
    G, D = UNetGenerator().to(device), PatchDiscriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    d_loss_fn = DiscriminatorLoss()
    g_loss_fn = GanLoss(lambda_l1=cfg.lambda_l1)

    best_l1, step, start_epoch, prev_elapsed = float("inf"), 0, 1, 0.0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        best_l1, step = ckpt["best_l1"], ckpt["step"]
        start_epoch, prev_elapsed = ckpt["epoch"] + 1, ckpt["elapsed"]
        print(f"resumed from {cfg.resume} (epoch {ckpt['epoch']}, step {step}, {prev_elapsed / 60:.1f} min used)")

    t_start = time.time()
    elapsed = lambda: prev_elapsed + time.time() - t_start
    deadline = t_start + cfg.max_minutes * 60 - prev_elapsed if cfg.max_minutes else None
    for epoch in range(start_epoch, cfg.epochs + 1):
        step = train_epoch(epoch, step, cfg, train_loader, device,
                           G, D, opt_g, opt_d, d_loss_fn, g_loss_fn, deadline)
        best_l1 = validate_and_save(epoch, step, elapsed(), best_l1, cfg, val_loader, device,
                                    ckpt_dir, G, D, opt_g, opt_d)
        if check(cfg, step, deadline):
            break


if __name__ == "__main__":
    main()

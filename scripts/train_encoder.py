"""Train an AE or a VAE (conv or MLP) on the 45k pool, without labels.

Outputs in outputs/encoders/<name>/ : model.pt, history.json, results.json, recon.png
(<name> = {model}_{arch}_d{latent_dim}[_b{beta}]_s{seed}).

Examples:
    python scripts/train_encoder.py --model ae  --arch conv
    python scripts/train_encoder.py --model vae --arch mlp --beta 1.0
    python scripts/train_encoder.py --model vae --arch conv --epochs 1 --limit 2000   # smoke test
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # fallback if the hddl package is not installed

from hddl.encoders import AutoEncoder, ae_loss  # noqa: E402
from hddl.loaders import load_pool_images  # noqa: E402
from hddl.utils import get_device, load_config, save_json, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "encoders.yaml"))
    p.add_argument("--run-name", default=None)
    for key, typ in [("model", str), ("arch", str), ("latent_dim", int), ("beta", float),
                     ("seed", int), ("epochs", int), ("batch_size", int), ("lr", float),
                     ("weight_decay", float), ("threads", int), ("output_dir", str)]:
        p.add_argument(f"--{key.replace('_', '-')}", dest=key, type=typ, default=None)
    p.add_argument("--limit", type=int, default=None, help="use only the first N pool images (debug)")
    return p.parse_args()


def save_reconstructions(model, x, path, n=16):
    """Top row: originals, bottom row: reconstructions."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    model.eval()
    with torch.no_grad():
        recon = model(x[:n])[0].cpu()
    fig, axes = plt.subplots(2, n, figsize=(n, 2.2))
    for i in range(n):
        for row, img in enumerate((x[i].cpu(), recon[i])):
            axes[row, i].imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
            axes[row, i].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg.update({k: v for k, v in vars(args).items()
                if v is not None and k not in ("config", "run_name", "limit")})
    if cfg["model"] not in ("ae", "vae"):
        raise ValueError("--model must be 'ae' or 'vae'")
    variational = cfg["model"] == "vae"

    set_seed(cfg["seed"])
    if cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    device = get_device()

    name = args.run_name or (f"{cfg['model']}_{cfg['arch']}_d{cfg['latent_dim']}"
                             + (f"_b{cfg['beta']:g}" if variational else "") + f"_s{cfg['seed']}")
    out_dir = ROOT / cfg["output_dir"] / "encoders" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    x, _ = load_pool_images(args.limit)
    x = x.to(device)
    n = len(x)
    model = AutoEncoder(cfg["arch"], cfg["latent_dim"], variational).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] device={device} threads={torch.get_num_threads()} | pool images={n} | "
          f"params={n_params / 1e6:.2f}M | epochs={cfg['epochs']} batch={cfg['batch_size']}", flush=True)

    gen = torch.Generator().manual_seed(cfg["seed"])
    history = []
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        te = time.time()
        sums = {"loss": 0.0, "rec": 0.0, "kl": 0.0}
        order = torch.randperm(n, generator=gen).to(device)
        for i in range(0, n, cfg["batch_size"]):
            xb = x[order[i:i + cfg["batch_size"]]]
            recon, mu, logvar = model(xb)
            loss, rec, kl = ae_loss(xb, recon, mu, logvar, cfg["beta"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k, v in (("loss", loss), ("rec", rec), ("kl", kl)):
                sums[k] += v.item() * len(xb)
        rec_ = {"epoch": epoch, **{k: v / n for k, v in sums.items()}, "epoch_time": time.time() - te}
        history.append(rec_)
        print(f"ep {epoch:3d}/{cfg['epochs']} | loss {rec_['loss']:.2f} | rec {rec_['rec']:.2f} "
              f"(mse/pixel {rec_['rec'] / 3072:.5f}) | kl {rec_['kl']:.2f} | {rec_['epoch_time']:.1f}s",
              flush=True)
        save_json(history, out_dir / "history.json")

    train_time = time.time() - t0
    torch.save({"state_dict": model.state_dict(), "arch": cfg["arch"],
                "latent_dim": cfg["latent_dim"], "variational": variational, "config": cfg},
               out_dir / "model.pt")
    save_json({"name": name, "config": cfg, "n_images": n, "n_params": n_params,
               "final": history[-1], "train_time_s": train_time, "device": str(device)},
              out_dir / "results.json")
    save_reconstructions(model, x, out_dir / "recon.png")
    print(f"[{name}] done in {train_time / 60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

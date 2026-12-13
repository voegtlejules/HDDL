"""Compute the latent vector z of every pool image with one encoder.

Outputs in outputs/embeddings/ :
    <name>.npy      float32 (45000, d), row i <-> pool image i
    <name>.idx.npy  int64   (45000,),  absolute indices in the official 50k train set (= splits pool)
    <name>.json     encoder, checkpoint, d, seed

Examples:
    python scripts/compute_embeddings.py --encoder random_conv --seed 0
    python scripts/compute_embeddings.py --encoder vae_conv --checkpoint outputs/encoders/vae_conv_d128_b1_s0/model.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # fallback if the hddl package is not installed

from hddl.encoders import AutoEncoder, parse_encoder_name, random_conv_encoder  # noqa: E402
from hddl.loaders import load_pool_images  # noqa: E402
from hddl.utils import get_device, save_json  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True,
                   choices=["random_conv", "ae_conv", "ae_mlp", "vae_conv", "vae_mlp"])
    p.add_argument("--checkpoint", default=None, help="model.pt from train_encoder.py (trained encoders)")
    p.add_argument("--latent-dim", type=int, default=128, help="random_conv only (else read from checkpoint)")
    p.add_argument("--seed", type=int, default=0, help="random_conv only: seed of the random weights")
    p.add_argument("--name", default=None, help="output file name (default: derived from the encoder)")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="first N pool images only (debug)")
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "embeddings"))
    return p.parse_args()


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = get_device()
    kind, arch = parse_encoder_name(args.encoder)

    if kind == "random":
        net = random_conv_encoder(args.latent_dim, args.seed).to(device)
        encode = lambda xb: net(xb)[0]  # noqa: E731
        d = args.latent_dim
        name = args.name or f"random_conv_d{d}_s{args.seed}"
    else:
        if not args.checkpoint:
            raise SystemExit(f"--checkpoint is required for {args.encoder}")
        ck = torch.load(args.checkpoint, map_location=device)
        if ck["arch"] != arch or ck["variational"] != (kind == "vae"):
            raise SystemExit(f"checkpoint is {('vae' if ck['variational'] else 'ae')}_{ck['arch']}, "
                             f"not {args.encoder}")
        model = AutoEncoder(ck["arch"], ck["latent_dim"], ck["variational"]).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        encode = model.embed
        d = ck["latent_dim"]
        name = args.name or Path(args.checkpoint).parent.name

    x, idx = load_pool_images(args.limit)
    t0 = time.time()
    with torch.no_grad():
        z = torch.cat([encode(x[i:i + args.batch_size].to(device)).cpu()
                       for i in range(0, len(x), args.batch_size)]).numpy().astype(np.float32)
    dt = time.time() - t0

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}.npy", z)
    np.save(out / f"{name}.idx.npy", idx)
    save_json({"name": name, "encoder": args.encoder, "checkpoint": args.checkpoint,
               "latent_dim": d, "seed": args.seed if kind == "random" else None,
               "n_images": int(len(z)), "time_s": dt}, out / f"{name}.json")
    print(f"[{name}] z: {z.shape} | mean {z.mean():.3f} std {z.std():.3f} | "
          f"{dt:.1f}s -> {out / name}.npy", flush=True)


if __name__ == "__main__":
    main()

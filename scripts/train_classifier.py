"""Train ResNet-18 on (a subset of) the CIFAR-10 pool; log val accuracy during training,
test accuracy once at the end, and wall-clock time.

Split (fixed, committed in splits/, see src/hddl/data.py): pool 45k / val 5k (both from the official train set) / test 10k.

Examples:
    python scripts/train_classifier.py                              # 100% of the 45k pool, seed 0
    python scripts/train_classifier.py --fraction 0.2 --seed 1      # random 20% of the pool
    python scripts/train_classifier.py --subset outputs/subsets/vae_kcenter_0.2.npy
    python scripts/train_classifier.py --epochs 1 --fraction 0.02   # smoke test
    python scripts/train_classifier.py --resume                     # continue a killed run from its checkpoint.pt

A checkpoint (model, optimizer, scheduler, RNG states, history) is written to <run dir>/checkpoint.pt
every --ckpt-every epochs and removed once the run is done.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # fallback if the hddl package is not installed (uv sync installs it)

from hddl.loaders import get_loaders, random_subset  # noqa: E402
from hddl.models import resnet18  # noqa: E402
from hddl.utils import get_device, load_config, save_json, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--run-name", default=None)
    # any config key can be overridden from the command line
    for key, typ in [("fraction", float), ("subset", str), ("seed", int), ("epochs", int),
                     ("batch_size", int), ("lr", float), ("weight_decay", float),
                     ("threads", int), ("eval_every", int), ("output_dir", str)]:
        p.add_argument(f"--{key.replace('_', '-')}", dest=key, type=typ, default=None)
    p.add_argument("--no-amp", dest="amp", action="store_false", default=None)
    p.add_argument("--ckpt-every", type=int, default=1,
                   help="save checkpoint.pt every N epochs (0 = never)")
    p.add_argument("--resume", action="store_true",
                   help="continue from <run dir>/checkpoint.pt if it exists (else start from scratch)")
    return p.parse_args()


def save_checkpoint(path, **state):
    """Atomic write: a kill during torch.save never leaves a truncated checkpoint."""
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, loader, amp):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    per_class_correct = torch.zeros(10)
    per_class_total = torch.zeros(10)
    for x, y in loader:
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        loss_sum += nn.functional.cross_entropy(out.float(), y, reduction="sum").item()
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
        per_class_correct += torch.bincount(y[pred == y].cpu(), minlength=10).float()
        per_class_total += torch.bincount(y.cpu(), minlength=10).float()
    return {
        "acc": correct / total,
        "loss": loss_sum / total,
        "per_class_acc": (per_class_correct / per_class_total).tolist(),
    }


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg.update({k: v for k, v in vars(args).items()
                if v is not None and k not in ("config", "run_name", "ckpt_every", "resume")})

    set_seed(cfg["seed"])
    if cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    device = get_device()
    amp = bool(cfg["amp"]) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    # --- training subset (absolute indices into the 50k official train set, inside the pool)
    if cfg.get("subset"):
        indices = np.load(cfg["subset"])
        tag = Path(cfg["subset"]).stem
    else:
        indices = random_subset(cfg["fraction"], cfg["seed"])
        tag = f"random_{cfg['fraction']:g}"
    run_name = args.run_name or f"resnet18_{tag}_s{cfg['seed']}"
    out_dir = ROOT / cfg["output_dir"] / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train_indices.npy", indices)

    train_loader, val_loader, test_loader = get_loaders(indices, cfg["batch_size"], device, cfg["seed"])
    print(f"[{run_name}] device={device} amp={amp} threads={torch.get_num_threads()} | "
          f"train={len(indices)} val={len(val_loader.y)} test={len(test_loader.y)} | "
          f"batch={cfg['batch_size']} epochs={cfg['epochs']}", flush=True)

    model = resnet18().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                          weight_decay=cfg["weight_decay"], nesterov=cfg["nesterov"])
    # cosine decay per step, from lr to 0 over the whole run
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    history = []
    start_epoch, elapsed_before = 1, 0.0
    ckpt_path = out_dir / "checkpoint.pt"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        diff = {k for k in ck["config"].keys() | cfg.keys()
                if k != "threads" and ck["config"].get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"checkpoint config differs on {sorted(diff)}: "
                             f"{ {k: ck['config'].get(k) for k in diff} } vs { {k: cfg.get(k) for k in diff} }")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        train_loader.gen.set_state(ck["loader_gen"])
        torch.set_rng_state(ck["torch_rng"])
        history, elapsed_before = ck["history"], ck["train_time"]
        start_epoch = ck["epoch"] + 1
        print(f"[{run_name}] resumed from {ckpt_path} at epoch {start_epoch}", flush=True)

    t0 = time.time() - elapsed_before
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        te = time.time()
        loss_sum = correct = seen = 0
        for x, y in train_loader:
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
                loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * y.numel()
            correct += (out.argmax(1) == y).sum().item()
            seen += y.numel()

        rec = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen,
               "lr": opt.param_groups[0]["lr"], "epoch_time": time.time() - te}
        if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            ev = evaluate(model, val_loader, amp)
            rec.update(val_acc=ev["acc"], val_loss=ev["loss"])
        history.append(rec)
        msg = f"ep {epoch:3d}/{cfg['epochs']} | loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f}"
        if "val_acc" in rec:
            msg += f" | val acc {rec['val_acc']:.4f}"
        print(msg + f" | {rec['epoch_time']:.1f}s", flush=True)
        save_json(history, out_dir / "history.json")
        if args.ckpt_every and epoch % args.ckpt_every == 0 and epoch < cfg["epochs"]:
            save_checkpoint(ckpt_path, epoch=epoch, config=cfg, history=history,
                            train_time=time.time() - t0, model=model.state_dict(),
                            opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            loader_gen=train_loader.gen.get_state(), torch_rng=torch.get_rng_state())

    train_time = time.time() - t0
    final_val = evaluate(model, val_loader, amp)
    final = evaluate(model, test_loader, amp)  # test set: only once, at the very end
    torch.save(model.state_dict(), out_dir / "model.pt")
    save_json({
        "run_name": run_name, "config": cfg, "n_train": int(len(indices)),
        "val_acc": final_val["acc"], "val_loss": final_val["loss"],
        "test_acc": final["acc"], "test_loss": final["loss"], "per_class_acc": final["per_class_acc"],
        "train_time_s": train_time, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }, out_dir / "results.json")
    ckpt_path.unlink(missing_ok=True)  # model.pt + results.json are the final outputs
    print(f"[{run_name}] done: val acc {final_val['acc']:.4f} | test acc {final['acc']:.4f} "
          f"in {train_time / 60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

"""Unsupervised encoders for the latent spaces used by the selection methods.

Five encoders, all mapping a CIFAR-10 image (3x32x32, pixels in [0, 1]) to a vector z of size d:

    random_conv : ConvEncoder with random weights, never trained (zero-cost geometric baseline)
    ae_conv     : ConvEncoder + ConvDecoder trained to reconstruct the pixels (MSE)
    ae_mlp      : MLPEncoder  + MLPDecoder  trained to reconstruct the pixels (MSE)
    vae_conv    : same as ae_conv, plus a Gaussian latent and a KL term
    vae_mlp     : same as ae_mlp,  plus a Gaussian latent and a KL term

random_conv is *exactly* the encoder of ae_conv at initialisation: same architecture, same d,
so comparing them isolates the effect of training. For a VAE the embedding is the mean mu.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODERS = ("random_conv", "ae_conv", "ae_mlp", "vae_conv", "vae_mlp")
IMG_SHAPE = (3, 32, 32)
IMG_DIM = 3 * 32 * 32


# --------------------------------------------------------------------------- backbones

class ConvEncoder(nn.Module):
    """3x32x32 -> 32x16x16 -> 64x8x8 -> 128x4x4 -> flatten (2048) -> d (one head, two for a VAE)."""

    def __init__(self, latent_dim: int, variational: bool = False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Flatten(),
        )
        self.mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.logvar = nn.Linear(128 * 4 * 4, latent_dim) if variational else None

    def forward(self, x):
        h = self.features(x)
        return self.mu(h), (self.logvar(h) if self.logvar is not None else None)


class ConvDecoder(nn.Module):
    """d -> 128x4x4 -> 64x8x8 -> 32x16x16 -> 3x32x32 (sigmoid, pixels in [0, 1])."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(F.relu(self.fc(z)).view(-1, 128, 4, 4))


class MLPEncoder(nn.Module):
    """Flatten (3072) -> 1024 -> 512 -> d (one head, two for a VAE). No spatial prior."""

    def __init__(self, latent_dim: int, variational: bool = False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMG_DIM, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
        )
        self.mu = nn.Linear(512, latent_dim)
        self.logvar = nn.Linear(512, latent_dim) if variational else None

    def forward(self, x):
        h = self.features(x)
        return self.mu(h), (self.logvar(h) if self.logvar is not None else None)


class MLPDecoder(nn.Module):
    """d -> 512 -> 1024 -> 3072 -> 3x32x32 (sigmoid)."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, IMG_DIM), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z).view(-1, *IMG_SHAPE)


# --------------------------------------------------------------------------- AE / VAE

class AutoEncoder(nn.Module):
    """AE (variational=False) or VAE (variational=True), with a conv or MLP backbone."""

    def __init__(self, arch: str = "conv", latent_dim: int = 128, variational: bool = False):
        super().__init__()
        if arch not in ("conv", "mlp"):
            raise ValueError(f"arch must be 'conv' or 'mlp', got {arch!r}")
        self.arch, self.latent_dim, self.variational = arch, latent_dim, variational
        enc, dec = (ConvEncoder, ConvDecoder) if arch == "conv" else (MLPEncoder, MLPDecoder)
        self.encoder = enc(latent_dim, variational)
        self.decoder = dec(latent_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        if self.variational:
            logvar = logvar.clamp(-10, 10)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        else:
            z = mu
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def embed(self, x):
        """Deterministic embedding: z for an AE, mu for a VAE."""
        return self.encoder(x)[0]


def ae_loss(x, recon, mu, logvar, beta: float = 1.0):
    """Per-image losses averaged over the batch: reconstruction = sum of squared pixel errors,
    KL = KL(q(z|x) || N(0, I)) summed over latent dims (0 for a plain AE)."""
    rec = F.mse_loss(recon, x, reduction="none").flatten(1).sum(1).mean()
    if logvar is None:
        return rec, rec, torch.zeros((), device=x.device)
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
    return rec + beta * kl, rec, kl


# --------------------------------------------------------------------------- factory

def parse_encoder_name(name: str):
    """'vae_conv' -> ('vae', 'conv'); 'random_conv' -> ('random', 'conv')."""
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder {name!r}, choose among {ENCODERS}")
    kind, arch = name.split("_")
    return kind, arch


def random_conv_encoder(latent_dim: int = 128, seed: int = 0) -> ConvEncoder:
    """The untrained encoder of ae_conv, with weights drawn from a fixed seed."""
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    enc = ConvEncoder(latent_dim, variational=False)
    torch.random.set_rng_state(gen_state)
    return enc.eval()

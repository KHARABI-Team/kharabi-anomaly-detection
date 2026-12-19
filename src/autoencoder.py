"""Convolutional autoencoder baseline (guide section 5): dataset helper, transforms, architecture,
and the anomaly-score / error-map functions used by training, evaluation, inference and the app."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.data import IMAGE_SIZE, get_image_paths, preprocess_pil  # noqa: F401  (re-exported)

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
    transforms.ToTensor(),
])

TOP_FRACTION = 0.01  # image score = mean of the top 1 % pixel errors (guide 2.3)


class NormalImageDataset(Dataset):
    """Normal-only dataset. Accepts image paths (as in the guide) or a preprocessed uint8 array."""

    def __init__(self, images):
        self.images = images if isinstance(images, np.ndarray) else list(images)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if isinstance(self.images, np.ndarray):
            return torch.from_numpy(self.images[index]).permute(2, 0, 1).float().div(255.0)
        return image_transform(Image.open(self.images[index]).convert("RGB"))


class ConvAutoencoder(nn.Module):
    """3x3 stride-2 encoder to 256x32x32 latent, mirrored decoder (exact shapes from the guide)."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 3, 1, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def error_map(images: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """E(x,y) = mean_c |X - X_hat|  -> [B,H,W]"""
    return torch.abs(images - recon).mean(dim=1)


def image_score_from_map(emap: torch.Tensor, top_fraction: float = TOP_FRACTION) -> torch.Tensor:
    flat = emap.flatten(1)
    k = max(1, int(flat.shape[1] * top_fraction))
    return torch.topk(flat, k, dim=1).values.mean(dim=1)


@torch.no_grad()
def ae_maps_and_scores(model, batch_uint8: np.ndarray, device="cpu", bs: int = 16):
    """uint8 [N,H,W,3] -> (error maps [N,H,W] float32, image scores [N] float64)."""
    model.eval()
    maps, scores = [], []
    for i in range(0, len(batch_uint8), bs):
        x = torch.from_numpy(batch_uint8[i:i + bs]).permute(0, 3, 1, 2).float().div(255.0).to(device)
        e = error_map(x, model(x))
        maps.append(e.cpu().numpy().astype(np.float32))
        scores.append(image_score_from_map(e).cpu().numpy().astype(np.float64))
    return np.concatenate(maps), np.concatenate(scores)


def load_ae(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ConvAutoencoder().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt

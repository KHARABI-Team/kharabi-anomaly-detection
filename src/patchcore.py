"""PatchCore (Roth et al., CVPR 2022) in PyTorch (FAISS optional).

Pipeline (identical in training and inference):
  1. frozen ImageNet Wide-ResNet-50-2; take layer2 (512 x 32 x 32) and layer3 (1024 x 16 x 16)
     for a 256 x 256 input;
  2. local-neighbourhood aggregation: 3x3 average pooling (stride 1) on each level; layer3 is
     bilinearly up-sampled to 32 x 32; features are concatenated (1536-d) and reduced to 1024-d by
     adaptive average pooling over the channel axis (as in the reference implementation);
  3. memory bank = all training patch features, sub-sampled with greedy k-centre *coreset* selection
     on 128-d random projections (approximate greedy coreset, Sener & Savarese 2018);
  4. test: patch score = L2 distance to the nearest memory-bank vector (exact 1-NN, chunked PyTorch
     search; FAISS IndexFlatL2 gives identical neighbours and is selectable with KHARABI_NN_BACKEND=faiss);
     anomaly map = bilinear up-sampling to 256 x 256 + Gaussian blur (sigma = 4);
     image score = maximum patch score.

The greedy selection is a *sequence*: the first k elements of a 25 % coreset are exactly the 1/5/10 %
coresets that the same seed would produce. `greedy_coreset` therefore returns the ordered index list
and the experiments take prefixes (mathematically identical, ~4x cheaper than recomputing).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.transforms.functional import gaussian_blur

from src.data import ROOT, SEED

WEIGHTS = ROOT / "weights" / "wide_resnet50_racm-8234f177.pth"  # timm ImageNet WRN-50-2 (sha256 8234f177...)
FEAT_DIM = 1024
SIGMA = 4


class FeatureExtractor(nn.Module):
    """Frozen WRN-50-2 up to layer3, returning locally aggregated, channel-reduced patch features."""

    def __init__(self, weights=WEIGHTS):
        super().__init__()
        m = torchvision.models.wide_resnet50_2()
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        m.load_state_dict(sd)  # strict: authentic ImageNet checkpoint
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1, self.layer2, self.layer3 = m.layer1, m.layer2, m.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: [B,3,H,W] in [0,1]  ->  [B, h, w, 1024]"""
        x = (x01 - self.mean) / self.std
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)
        b, c, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, c)
        f = F.adaptive_avg_pool1d(f, FEAT_DIM).reshape(b, h, w, FEAT_DIM)
        return f


def embed_images(extractor: FeatureExtractor, batch_uint8: np.ndarray, bs: int = 8) -> torch.Tensor:
    """uint8 [N,H,W,3] -> float32 [N,h,w,D]"""
    out = []
    for i in range(0, len(batch_uint8), bs):
        x = torch.from_numpy(batch_uint8[i:i + bs]).permute(0, 3, 1, 2).float().div_(255.0)
        out.append(extractor(x))
    return torch.cat(out)


@torch.inference_mode()
def greedy_coreset(feats: torch.Tensor, n_select: int, seed: int = SEED, proj_dim: int = 128) -> torch.Tensor:
    """Greedy k-centre selection on random projections. feats: [N,D]. Returns ordered indices [n_select]."""
    n = feats.shape[0]
    n_select = min(n_select, n)
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(feats.shape[1], proj_dim, generator=g) / np.sqrt(proj_dim)
    z = (feats @ proj).contiguous()
    zn = (z * z).sum(1)
    sel = torch.empty(n_select, dtype=torch.long)
    j = int(torch.randint(n, (1,), generator=g))
    sel[0] = j
    mind = torch.addmv(zn, z, z[j], beta=1.0, alpha=-2.0).add_(zn[j])
    for i in range(1, n_select):
        j = int(mind.argmax())
        sel[i] = j
        d = torch.addmv(zn, z, z[j], beta=1.0, alpha=-2.0).add_(zn[j])
        torch.minimum(mind, d, out=mind)
    return sel


def nn_backend() -> str:
    """'torch' (default) or 'faiss'; override with KHARABI_NN_BACKEND=faiss|torch.

    Both compute the same exact L2 nearest neighbour in float32. Measured on 12 bottle test images
    against the 17,203-row bank: identical neighbour indices, identical image scores to 4 decimals,
    and the PyTorch search was 2.5x faster on 2 CPU cores. PyTorch is also the safe choice on macOS,
    where FAISS and PyTorch load two OpenMP runtimes and the FAISS search crashed."""
    choice = os.environ.get("KHARABI_NN_BACKEND", "torch").lower()
    return "faiss" if choice == "faiss" else "torch"


class MemoryBank:
    """Exact nearest-neighbour search over the (coreset) patch bank. Rows keep their order, so the first
    10 % of a 10 % coreset bank is exactly the 1 % coreset (greedy prefix property)."""

    def __init__(self, bank: torch.Tensor, backend: str | None = None):
        self.backend = backend or nn_backend()
        self.bank = bank.contiguous().float()
        self._build()

    def _build(self):
        if self.backend == "faiss":
            import faiss
            self.index = faiss.IndexFlatL2(self.bank.shape[1])
            self.index.add(self.bank.numpy())
        else:
            self.index = None
            self._bn = (self.bank * self.bank).sum(1)

    @property
    def size(self) -> int:
        return int(self.bank.shape[0])

    @property
    def nbytes(self) -> int:
        return self.bank.numel() * 4

    def add(self, vectors: torch.Tensor):
        """Append rows (operator feedback); search stays exact."""
        self.bank = torch.cat([self.bank, vectors.float()]).contiguous()
        self._build()

    @torch.inference_mode()
    def search(self, feats: torch.Tensor):
        """feats [...,D] -> (L2 distance to the nearest bank row [...], index of that row [...])."""
        shp = feats.shape[:-1]
        q = feats.reshape(-1, feats.shape[-1]).contiguous().float()
        if self.backend == "faiss":
            d2, ix = self.index.search(q.numpy(), 1)
            d = torch.from_numpy(np.sqrt(np.maximum(d2[:, 0], 0)))
            return d.reshape(shp), torch.from_numpy(ix[:, 0].astype(np.int64)).reshape(shp)
        chunk = max(64, int(2e7 // max(1, self.size)))  # ~80 MB of distances per step
        ds, ixs = [], []
        for s in range(0, q.shape[0], chunk):
            qq = q[s:s + chunk]
            d2 = torch.addmm(self._bn.unsqueeze(0), qq, self.bank.T, beta=1.0, alpha=-2.0)
            d2.add_((qq * qq).sum(1, keepdim=True))
            m, i = d2.min(1)
            ds.append(m.clamp_min_(0).sqrt_())
            ixs.append(i)
        return torch.cat(ds).reshape(shp), torch.cat(ixs).reshape(shp)

    def patch_distance(self, feats: torch.Tensor) -> torch.Tensor:
        """feats [...,D] -> L2 distance to nearest bank vector [...]"""
        return self.search(feats)[0]


def patch_scores_to_maps(patch_dist: torch.Tensor, out_size: int = 256, sigma: float = SIGMA) -> np.ndarray:
    """[N,h,w] -> blurred anomaly maps [N,out,out] float32"""
    m = F.interpolate(patch_dist.unsqueeze(1), size=(out_size, out_size), mode="bilinear", align_corners=False)
    k = int(4 * sigma + 1) | 1
    m = gaussian_blur(m, [k, k], [sigma, sigma])
    return m[:, 0].numpy().astype(np.float32)


def blur_maps(maps: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    """Same Gaussian smoothing as PatchCore maps, for autoencoder error maps shown in the app. [N,H,W]"""
    m = torch.from_numpy(np.ascontiguousarray(maps, dtype=np.float32)).unsqueeze(1)
    k = int(4 * sigma + 1) | 1
    return gaussian_blur(m, [k, k], [sigma, sigma])[:, 0].numpy()


def score_features(bank: MemoryBank, feats: torch.Tensor, out_size: int = 256, chunk: int = 32):
    """Cached features [N,h,w,D] -> (maps [N,out,out], image scores [N])."""
    maps, scores = [], []
    for i in range(0, feats.shape[0], chunk):
        pd = bank.patch_distance(feats[i:i + chunk])
        scores.append(pd.flatten(1).max(1).values.numpy().astype(np.float64))
        maps.append(patch_scores_to_maps(pd, out_size))
    return np.concatenate(maps), np.concatenate(scores)


def score_features_only(bank: MemoryBank, feats: torch.Tensor, chunk: int = 32) -> np.ndarray:
    """Image scores only (no maps) - used for normal-validation threshold calibration."""
    return np.concatenate([
        bank.patch_distance(feats[i:i + chunk]).flatten(1).max(1).values.numpy().astype(np.float64)
        for i in range(0, feats.shape[0], chunk)])


class PatchCoreInspector:
    """Single-image inference with a saved category model (used by predict_patchcore.py and the app)."""

    def __init__(self, model_path, weights=WEIGHTS, extractor: FeatureExtractor | None = None):
        ck = torch.load(model_path, map_location="cpu", weights_only=True)
        self.meta = {k: v for k, v in ck.items() if k != "bank"}
        self.bank = MemoryBank(ck["bank"])
        self.threshold = float(ck["threshold"])
        self.extractor = extractor or FeatureExtractor(weights)

    def predict(self, img_uint8: np.ndarray) -> dict:
        """img_uint8: [256,256,3]. Returns score, anomaly map [256,256], decision, timings (ms)."""
        t0 = time.perf_counter()
        x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        f = self.extractor(x)
        t1 = time.perf_counter()
        pd = self.bank.patch_distance(f)
        t2 = time.perf_counter()
        amap = patch_scores_to_maps(pd)[0]
        score = float(pd.max())
        t3 = time.perf_counter()
        return dict(score=score, amap=amap, threshold=self.threshold,
                    decision="ANOMALOUS" if score > self.threshold else "NORMAL",
                    ms_total=(t3 - t0) * 1e3, ms_features=(t1 - t0) * 1e3,
                    ms_search=(t2 - t1) * 1e3, ms_postprocess=(t3 - t2) * 1e3)

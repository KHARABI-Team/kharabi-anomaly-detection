"""Operator feedback (feature F3): a confirmed false alarm becomes part of the normal memory, no retraining.

When an operator confirms that a flagged image is in fact normal, its patch features are added to the
PatchCore memory bank by *continuing the greedy k-centre coreset*: the existing bank counts as already
selected, and the image's patches farthest from it are added first - exactly the patches that caused
the false alarm. The number added per image is the model's coreset ratio x 1024 patches (103 at 10 %),
so the new image is covered as densely as the training images were.

The base model file is never modified. Additions live in artifacts/models/feedback/<model>.pt with an
audit log (who, when, score before/after) and can be undone one by one or reset. The image threshold
stays the one calibrated on normal validation data; feedback can only lower scores, so it trades a
lower false-alarm rate against the risk of accepting a real defect that was wrongly confirmed -
which is why it is a deliberate, logged, reversible operator action.
"""
from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image

from src.registry import FEEDBACK_DIR, model_key

PATCHES = 32 * 32


class FeedbackStore:
    def __init__(self, model_id: str, coreset_ratio: float = 0.10):
        self.model_id = model_id
        self.key = model_key(model_id)
        self.path = FEEDBACK_DIR / f"{self.key}.pt"
        self.img_dir = FEEDBACK_DIR / self.key
        self.ratio = float(coreset_ratio)
        self.rows = torch.zeros(0, 1024)
        self.src = torch.zeros(0, dtype=torch.long)
        self.sources: list[str] = []
        self.log: list[dict] = []
        self.version = 0
        if self.path.exists():
            ck = torch.load(self.path, map_location="cpu", weights_only=True)
            self.rows, self.src = ck["rows"].float(), ck["src"].long()
            self.sources, self.log, self.version = list(ck["sources"]), list(ck["log"]), int(ck["version"])

    @property
    def count(self) -> int:
        return len(self.log)

    def _save(self):
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        torch.save(dict(rows=self.rows, src=self.src, sources=self.sources, log=self.log, version=self.version,
                        model_id=self.model_id), tmp)
        os.replace(tmp, self.path)

    @staticmethod
    @torch.inference_mode()
    def select(patches: torch.Tensor, bank, k: int) -> torch.Tensor:
        """Continue the greedy coreset: patches [P,D] -> indices of the k patches to add (farthest first)."""
        d0, _ = bank.search(patches)
        mind = d0.double().pow(2)
        pn = (patches.double() ** 2).sum(1)
        picks = []
        for _ in range(min(k, patches.shape[0])):
            j = int(mind.argmax())
            if mind[j] <= 0:
                break
            picks.append(j)
            d = pn - 2 * (patches.double() @ patches[j].double()) + pn[j]
            torch.minimum(mind, d.clamp_min(0), out=mind)
        return torch.tensor(picks, dtype=torch.long)

    def add(self, feats: torch.Tensor, img_uint8: np.ndarray, bank, operator: str = "", score_before=None,
            note: str = "false alarm confirmed normal") -> dict:
        """feats [32,32,D] of the confirmed-normal image; bank = the bank currently used for inspection."""
        patches = feats.reshape(-1, feats.shape[-1]).float()
        k = max(1, math.ceil(self.ratio * PATCHES))
        picks = self.select(patches, bank, k)
        n = len(self.sources)
        self.img_dir.mkdir(parents=True, exist_ok=True)
        fname = f"fb_{self.version + 1:04d}_{int(time.time())}.png"
        Image.fromarray(img_uint8).save(self.img_dir / fname)
        start = int(self.rows.shape[0])
        if self.rows.shape[1] != patches.shape[1]:
            self.rows = torch.zeros(0, patches.shape[1])
        self.rows = torch.cat([self.rows, patches[picks]])
        self.src = torch.cat([self.src, n * PATCHES + picks])
        self.sources.append(f"file:feedback/{self.key}/{fname}")
        self.version += 1
        entry = dict(ts=datetime.now(timezone.utc).isoformat(timespec="seconds"), image=self.sources[-1],
                     rows_added=int(len(picks)), start=start, end=int(self.rows.shape[0]), operator=operator,
                     score_before=None if score_before is None else float(score_before), score_after=None,
                     note=note)
        self.log.append(entry)
        self._save()
        return entry

    def set_score_after(self, score: float):
        if self.log:
            self.log[-1]["score_after"] = float(score)
            self._save()

    def undo_last(self) -> dict | None:
        if not self.log:
            return None
        e = self.log.pop()
        self.rows, self.src = self.rows[: e["start"]], self.src[: e["start"]]
        ref = self.sources.pop()
        p = FEEDBACK_DIR / ref[len("file:feedback/"):]
        if p.exists():
            p.unlink()
        self.version += 1
        self._save()
        return e

    def reset(self):
        while self.log:
            self.undo_last()

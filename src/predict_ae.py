"""Autoencoder inference: reconstruction, anomaly score, heatmap (guide 5.4).
  python -m src.predict_ae --model artifacts/models/ae_bottle.pth --image path/to/img.png
"""
import argparse, os, time
import cv2, numpy as np, torch
from PIL import Image
from src.autoencoder import load_ae, error_map, image_score_from_map
from src.data import preprocess_pil, to_float_tensor


def overlay_heatmap(img_uint8, amap, lo=None, hi=None, alpha=0.4):
    """Min-max normalised JET overlay (relative colours only - NOT calibrated across images)."""
    lo = amap.min() if lo is None else lo; hi = amap.max() if hi is None else hi
    disp = np.clip((amap - lo) / max(hi - lo, 1e-12) * 255, 0, 255).astype(np.uint8)
    hm = cv2.cvtColor(cv2.applyColorMap(disp, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_uint8, 1 - alpha, hm, alpha, 0)


class AEInspector:
    def __init__(self, path, device="cpu"):
        self.model, self.ckpt = load_ae(path, device); self.device = device
        self.threshold = float(self.ckpt["threshold"])

    @torch.no_grad()
    def predict(self, img_uint8):
        t0 = time.perf_counter()
        x = to_float_tensor(img_uint8[None]).to(self.device)
        e = error_map(x, self.model(x)); s = float(image_score_from_map(e)[0])
        amap = e[0].cpu().numpy()
        return dict(score=s, amap=amap, threshold=self.threshold,
                    decision="ANOMALOUS" if s > self.threshold else "NORMAL",
                    ms_total=(time.perf_counter() - t0) * 1e3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--image", required=True)
    p.add_argument("--output", default="artifacts/predictions")
    a = p.parse_args()
    insp = AEInspector(a.model)
    img = preprocess_pil(Image.open(a.image)); r = insp.predict(img)
    os.makedirs(a.output, exist_ok=True)
    Image.fromarray(img).save(f"{a.output}/original.png")
    Image.fromarray(overlay_heatmap(img, r["amap"])).save(f"{a.output}/heatmap_ae.png")
    print("KHARABI RESULT (autoencoder)\nAnomaly score:", round(r["score"], 5), "\nThreshold:",
          round(r["threshold"], 5), "\nDecision:", r["decision"], f"\nTime: {r['ms_total']:.1f} ms")

if __name__ == "__main__":
    main()

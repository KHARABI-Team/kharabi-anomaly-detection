"""PatchCore inference with a saved category model.
  python -m src.predict_patchcore --model artifacts/models/pc_bottle.pt --image path/to/img.png
"""
import argparse, os
import numpy as np
from PIL import Image
from src.data import preprocess_pil
from src.patchcore import PatchCoreInspector
from src.predict_ae import overlay_heatmap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--image", required=True)
    p.add_argument("--output", default="artifacts/predictions")
    a = p.parse_args()
    insp = PatchCoreInspector(a.model)
    img = preprocess_pil(Image.open(a.image)); insp.predict(img)  # warm-up
    r = insp.predict(img)
    os.makedirs(a.output, exist_ok=True)
    Image.fromarray(overlay_heatmap(img, r["amap"])).save(f"{a.output}/heatmap_patchcore.png")
    print("KHARABI RESULT (PatchCore)\nAnomaly score:", round(r["score"], 4), "\nThreshold:",
          round(r["threshold"], 4), "\nDecision:", r["decision"],
          f"\nTime: {r['ms_total']:.1f} ms (features {r['ms_features']:.1f}, search {r['ms_search']:.1f})")

if __name__ == "__main__":
    main()

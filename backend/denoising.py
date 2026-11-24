import os
import time

import cv2
import numpy as np
import torch

from backend.filters import FILTER_REGISTRY
from backend.dncnn_model import DnCNN  # fallback architecture (untrained)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "dncnn.pth")

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_dncnn_model = None
_using_deepinv = False
_weights_warning_shown = False


def load_dncnn_model():
    """
    Loads DnCNN once and caches it in memory (singleton pattern).

    Priority order:
      1. `deepinv` library's DnCNN with pretrained='download' -- auto-downloads
         real trained weights (20 layers, 64 channels, color) on first run and
         caches them locally. Needs internet the FIRST time only.
      2. A manually-placed checkpoint at models/dncnn.pth (see README).
      3. Our own untrained DnCNN architecture (random weights, poor output) --
         last-resort fallback so the app never crashes.
    """
    global _dncnn_model, _using_deepinv, _weights_warning_shown

    if _dncnn_model is not None:
        return _dncnn_model

    # --- Option 1: deepinv pretrained DnCNN (preferred) ---
    try:
        import deepinv as dinv

        model = dinv.models.DnCNN(
            in_channels=3,
            out_channels=3,
            pretrained="download",
            device=_device,
        )
        model.eval()
        print("[DnCNN] Loaded pretrained weights via deepinv (auto-downloaded/cached).")
        _dncnn_model = model
        _using_deepinv = True
        return _dncnn_model
    except Exception as e:
        print(f"[DnCNN] deepinv pretrained load failed ({e}); falling back.")

    # --- Option 2 / 3: our own architecture, with or without local weights ---
    model = DnCNN(channels=3)

    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location=_device)
        model.load_state_dict(state_dict)
        print(f"[DnCNN] Loaded pretrained weights from {MODEL_PATH}")
    elif not _weights_warning_shown:
        print("=" * 70)
        print("[DnCNN] WARNING: deepinv weights unavailable and no weights file")
        print("[DnCNN] found at models/dncnn.pth. Running with RANDOM (untrained)")
        print("[DnCNN] weights -- output will look like noise, not a clean image.")
        print("[DnCNN] Check your internet connection (deepinv needs it once), or")
        print("[DnCNN] place trained weights at models/dncnn.pth manually.")
        print("=" * 70)
        _weights_warning_shown = True

    model.to(_device)
    model.eval()
    _dncnn_model = model
    return model


def apply_dncnn(image_bgr):
    model = load_dncnn_model()

    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(_device)

    with torch.no_grad():
        output = model(tensor)

    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    output = np.clip(output, 0.0, 1.0) * 255.0
    output = output.astype(np.uint8)

    return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)


def run_all_methods(image_bgr):
    """
    Runs every classical filter + DnCNN on the given BGR image.

    Returns:
        dict: { method_name: {"image": np.ndarray (BGR uint8), "time_sec": float} }
    """
    results = {}

    for name, func in FILTER_REGISTRY.items():
        start = time.perf_counter()
        try:
            out = func(image_bgr.copy())
        except Exception as e:
            print(f"[{name}] failed: {e}")
            continue
        elapsed = time.perf_counter() - start
        results[name] = {"image": out, "time_sec": elapsed}

    start = time.perf_counter()
    try:
        out = apply_dncnn(image_bgr.copy())
        elapsed = time.perf_counter() - start
        results["DnCNN"] = {"image": out, "time_sec": elapsed}
    except Exception as e:
        print(f"[DnCNN] failed: {e}")

    return results
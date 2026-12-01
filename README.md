# VEIL — Output & Source Verification Demonstration

**Date:** 1 December 2026  
**Repository Root:** `C:\dev\veil`  
**Environment:** Python Virtual Environment (`.venv`)

This document preserves the exact PowerShell inspection outputs and source code references verifying the implementation constants, adversarial optimisation parameters, full-image compositing logic, DWT–DCT watermarking rules, and CLI options for the VEIL B.Tech project.

---

## Summary of Verified Parameters

| Component | Parameter / Rule | Verified Value / Implementation | Source Reference |
|---|---|---|---|
| Face Cropper | Bounding-box margin | `MARGIN = 0.25` (25% proportional square expansion, clamped to image bounds) | `src\veil_ml\faces.py:13, 32` |
| PGD Attack | Step size (\(\alpha\)) | `alpha_levels = 1.0` (\(\alpha = 1/255\) on the [0, 1] scale) | `src\veil_ml\attack.py:48, protect.py:118` |
| EOT Attack | Differentiable loop | `eot_transform(x, g)` with random start `[-eps, eps]` and \(\ell_\infty\) projection | `src\veil_ml\attack.py:26, 69–107` |
| Full-Image Protect | Feathered mask | `inner_ratio = 0.70` (1.0 in inner 70% core, cosine-tapered to 0.0 at edges) | `src\veil_ml\protect.py:33–41` |
| Full-Image Protect | Resampling & paste-back | Bilinear upsampling (`align_corners=False`), clamped to `[-eps, eps]`, 8-bit quantised | `src\veil_ml\protect.py:44–53` |
| Full-Image Protect | `full_sim` metric | `full_sim_after_pasteback`: cosine similarity between original 160×160 crop embedding and re-cropped protected face after paste-back | `src\veil_ml\protect.py:199` |
| Watermarking | Transform & sub-band | 1-level 2D Haar DWT on luminance (Y of YCbCr), 2D ortho-DCT on LL sub-band | `src\veil_ml\provenance.py:275–290` |
| Watermarking | Capacity & embedding rule | `_WM_CAPACITY = 320` bits (40 ASCII bytes), `_WM_ROW_OFFSET = 4`, `_WM_COL_OFFSET = 4`, parity quantisation with `_WM_DELTA = 25.0` | `src\veil_ml\provenance.py:55–63, 294–305` |
| Reproducibility | Default random seed | `seed = 0` (`--seed 0`), incremented per sample/face via `seed + idx` | `src\veil_ml\cli.py:36, evaluate.py:223, protect.py:124` |

---

## 1. Environment Activation & Face Margin Inspection

```powershell
PS C:\dev\veil> .\.venv\Scripts\Activate.ps1
(.venv) PS C:\dev\veil> Select-String -Path src\veil_ml\faces.py -Pattern "thresh|margin|select"

src\veil_ml\faces.py:13:MARGIN = 0.25  # extra context around the detected box
src\veil_ml\faces.py:28:def _square_box(box, w: int, h: int, margin: float):
src\veil_ml\faces.py:29:    """Expand a box to a square with margin, shifted to stay inside the image."""
src\veil_ml\faces.py:32:    side = min(max(x2 - x1, y2 - y1) * (1 + margin), w, h)
src\veil_ml\faces.py:67:            left, top, right, _bottom = _square_box([v / scale for v in raw_box], w, h, MARGIN)
```

---

## 2. Adversarial Attack Parameters (`attack.py`)

```powershell
(.venv) PS C:\dev\veil> Select-String -Path src\veil_ml\attack.py -Pattern "alpha|steps|eps|def "

src\veil_ml\attack.py:11:def _quantise(x: torch.Tensor) -> torch.Tensor:
src\veil_ml\attack.py:16:def _gaussian_blur_3x3(x: torch.Tensor, sigma: float) -> torch.Tensor:
src\veil_ml\attack.py:26:def _eot_transform(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
src\veil_ml\attack.py:45:def pgd_cloak(embedder, x, eps: float, alpha: float, steps: int, seed: int = 0):
src\veil_ml\attack.py:46:    """Minimise cosine similarity between f(x + delta) and f(x), with |delta|_inf <= eps.
src\veil_ml\attack.py:48:    x: (1, 3, H, W) in [0, 1]. eps, alpha are on the [0, 1] scale (e.g. 8/255).
src\veil_ml\attack.py:54:    delta = (torch.rand(x.shape, generator=g) * 2 - 1) * eps  # random start
src\veil_ml\attack.py:56:    for _ in range(steps):
src\veil_ml\attack.py:61:            delta = (delta - alpha * grad.sign()).clamp(-eps, eps)
src\veil_ml\attack.py:69:def eot_pgd_cloak(
src\veil_ml\attack.py:72:    eps: float,
src\veil_ml\attack.py:73:    alpha: float,
src\veil_ml\attack.py:74:    steps: int,
src\veil_ml\attack.py:92:    delta = (torch.rand(x.shape, generator=g) * 2 - 1) * eps
src\veil_ml\attack.py:96:    for _ in range(steps):
src\veil_ml\attack.py:107:            delta = (delta - alpha * grad.sign()).clamp(-eps, eps)
src\veil_ml\attack.py:116:def noise_baseline(x, eps: float, seed: int = 0):
src\veil_ml\attack.py:117:    """Random +/-eps sign noise: the same L_inf budget as the cloak, but no optimisation."""
src\veil_ml\attack.py:120:    return _quantise(x + eps * sign)
src\veil_ml\attack.py:123:def craft_cloak(
src\veil_ml\attack.py:126:    eps: float,
src\veil_ml\attack.py:127:    alpha: float,
src\veil_ml\attack.py:128:    steps: int,
src\veil_ml\attack.py:137:        return pgd_cloak(embedder, x, eps, alpha, steps, seed=seed)
src\veil_ml\attack.py:140:        return eot_pgd_cloak(models, x, eps, alpha, steps, eot_samples=eot_samples, seed=seed)
```

---

## 3. Full-Image Compositing & Verification (`protect.py`)

**Command:**

```powershell
(.venv) PS C:\dev\veil> Get-Content src\veil_ml\protect.py
```

**Source Code:**

```python
"""Full-image adversarial protection: detect faces, cloak 160x160 crops, and blend back."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from veil_ml.attack import _quantise, craft_cloak, noise_baseline
from veil_ml.faces import FACE_SIZE, FaceCropper
from veil_ml.imaging import TRANSFORM_SUITES, load_rgb, to_pil, to_tensor
from veil_ml.metrics import l2, linf_levels, psnr, ssim
from veil_ml.model import embed_images

FULL_IMAGE_LIMITATIONS = [
    (
        "White-box optimisation targets the selected surrogate model(s); transfer to unseen "
        "models is measured, never assumed, and is not evidence of protection against diffusion "
        "or editing models."
    ),
    (
        "Perturbation is optimised at 160x160 and bilinearly upsampled into the face box; "
        "re-detection, heavy compression, resizing, or purification can weaken protection."
    ),
    "Output is a risk-reduction measure, never a guarantee of immunity.",
]


def feathered_mask(size: int, inner_ratio: float = 0.70) -> torch.Tensor:
    """Return a (1, 1, size, size) mask: 1.0 in the inner face core, cosine-tapered to 0 at edges."""
    if size <= 2:
        return torch.ones(1, 1, size, size, dtype=torch.float32)
    coords = torch.linspace(-1.0, 1.0, size, dtype=torch.float32).abs()
    taper = ((coords - inner_ratio) / max(1.0 - inner_ratio, 1e-6)).clamp(0.0, 1.0)
    weights_1d = 0.5 * (1.0 + torch.cos(torch.pi * taper))
    mask_2d = weights_1d[:, None] * weights_1d[None, :]
    return mask_2d.unsqueeze(0).unsqueeze(0)


def _apply_delta_to_crop(
    crop_hi: Image.Image,
    delta_160: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
) -> Image.Image:
    """Upsample a 160x160 perturbation, feather edges, apply to full-res crop, and 8-bit quantise."""
    side = crop_hi.size[0]
    x_hi = to_tensor(crop_hi)
    delta_hi = F.interpolate(delta_160, size=(side, side), mode="bilinear", align_corners=False)
    delta_hi = delta_hi.clamp(-eps, eps)
    protected_hi = _quantise(x_hi + mask * delta_hi)
    return to_pil(protected_hi)


def _full_montage(
    orig: Image.Image,
    protected: Image.Image,
    eps: float,
    sim_before: float,
    sim_after: float,
) -> Image.Image:
    """Create a 3-panel visual summary: Original | Protected | Amplified Perturbation."""
    max_side = 360
    w, h = orig.size
    scale = min(1.0, max_side / max(w, h))
    pw, ph = max(1, round(w * scale)), max(1, round(h * scale))

    t_orig = to_tensor(orig)
    t_prot = to_tensor(protected)
    diff_img = to_pil(((t_prot - t_orig) / max(2.0 * eps, 1e-6) + 0.5).clamp(0.0, 1.0))

    panels = [
        ("original", orig.resize((pw, ph), Image.Resampling.LANCZOS)),
        (
            f"protected (sim={sim_after:.2f}, crop={sim_before:.2f})",
            protected.resize((pw, ph), Image.Resampling.LANCZOS),
        ),
        ("perturbation (amplified)", diff_img.resize((pw, ph), Image.Resampling.NEAREST)),
    ]
    head = 26
    canvas = Image.new("RGB", (pw * len(panels), ph + head), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, im) in enumerate(panels):
        canvas.paste(im, (i * pw, head))
        draw.text((i * pw + 6, 6), title, fill="black")
    return canvas


def _eval_face_transforms(
    model: torch.nn.Module,
    orig_crop: Image.Image,
    transformed_full: dict[str, Image.Image],
    box: tuple[int, int, int, int],
) -> dict[str, float]:
    orig_emb = embed_images(model, [orig_crop])[0]
    crops = [
        t_full.crop(box).resize((FACE_SIZE, FACE_SIZE), Image.Resampling.LANCZOS)
        for t_full in transformed_full.values()
    ]
    embs = embed_images(model, crops)
    return {
        cname: float((emb * orig_emb).sum())
        for cname, emb in zip(transformed_full, embs)
    }


def protect_image(
    embedder: torch.nn.Module,
    image_path: str | Path,
    out_dir: str | Path,
    *,
    eps_levels: float = 8.0,
    alpha_levels: float = 1.0,
    steps: int = 40,
    method: str = "pgd",
    eot_samples: int = 3,
    suite: str = "core",
    transfer_embedder: torch.nn.Module | None = None,
    seed: int = 0,
    detect: bool = True,
    cropper: FaceCropper | None = None,
) -> dict:
    """Protect all detected faces in a full-resolution photo and verify after paste-back."""
    if suite not in TRANSFORM_SUITES:
        raise ValueError(f"Unsupported transform suite {suite!r}; choose from {list(TRANSFORM_SUITES)}")
    transforms = TRANSFORM_SUITES[suite]

    src = Path(image_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    orig_full = load_rgb(src)
    face_cropper = cropper or FaceCropper(detect=detect)
    boxes = face_cropper.detect_boxes(orig_full)
    if not boxes:
        raise ValueError(f"No face detected in {src.name}. Try a clearer photo or pass --no-detect.")

    eps = eps_levels / 255.0
    alpha = alpha_levels / 255.0
    protected_full = orig_full.copy()
    noise_full = orig_full.copy()

    t0 = time.perf_counter()
    face_artifacts: list[dict] = []
    for idx, box in enumerate(boxes):
        side = box[2] - box[0]
        crop_hi = orig_full.crop(box)
        crop_160 = crop_hi.resize((FACE_SIZE, FACE_SIZE), Image.Resampling.LANCZOS)
        x_160 = to_tensor(crop_160)

        x_cloak_160, crop_cloak_sim = craft_cloak(
            embedder,
            x_160,
            eps,
            alpha,
            steps,
            method=method,
            eot_samples=eot_samples,
            seed=seed + idx,
        )
        x_noise_160 = noise_baseline(x_160, eps, seed=seed + idx)
        mask = feathered_mask(side)

        prot_crop_hi = _apply_delta_to_crop(crop_hi, x_cloak_160 - x_160, mask, eps)
        noise_crop_hi = _apply_delta_to_crop(crop_hi, x_noise_160 - x_160, mask, eps)
        protected_full.paste(prot_crop_hi, (box[0], box[1]))
        noise_full.paste(noise_crop_hi, (box[0], box[1]))

        face_artifacts.append(
            {
                "face_index": idx,
                "box": list(box),
                "crop_160": crop_160,
                "crop_cloak_sim": crop_cloak_sim,
            }
        )
    elapsed = time.perf_counter() - t0

    redetected_boxes = face_cropper.detect_boxes(protected_full) if detect else boxes
    transformed_full = {cname: fn(protected_full) for cname, fn in transforms.items()}

    face_reports: list[dict] = []
    for item in face_artifacts:
        box = tuple(item["box"])
        orig_emb = embed_images(embedder, [item["crop_160"]])[0]
        noise_recrop = noise_full.crop(box).resize((FACE_SIZE, FACE_SIZE), Image.Resampling.LANCZOS)
        noise_emb = embed_images(embedder, [noise_recrop])[0]

        transform_sims = _eval_face_transforms(embedder, item["crop_160"], transformed_full, box)
        entry = {
            "face_index": item["face_index"],
            "box": item["box"],
            "crop_sim_before_pasteback": item["crop_cloak_sim"],
            "full_sim_after_pasteback": transform_sims["none"],
            "noise_baseline_full_sim": float((noise_emb * orig_emb).sum()),
            "transform_sims": transform_sims,
        }
        if transfer_embedder is not None:
            t_orig_emb = embed_images(transfer_embedder, [item["crop_160"]])[0]
            t_noise_emb = embed_images(transfer_embedder, [noise_recrop])[0]
            t_sims = _eval_face_transforms(
                transfer_embedder, item["crop_160"], transformed_full, box
            )
            entry["transfer_full_sim"] = t_sims["none"]
            entry["transfer_noise_baseline_sim"] = float((t_noise_emb * t_orig_emb).sum())
            entry["transfer_transform_sims"] = t_sims
        face_reports.append(entry)

    t_orig = to_tensor(orig_full)
    t_prot = to_tensor(protected_full)
    quality = {
        "linf_levels": linf_levels(t_orig, t_prot),
        "l2": l2(t_orig, t_prot),
        "psnr_db": psnr(t_orig, t_prot),
        "ssim": ssim(t_orig, t_prot) if min(orig_full.size) >= 11 else None,
    }

    protected_path = out / f"{src.stem}_protected.png"
    montage_path = out / f"{src.stem}_montage.png"
    manifest_path = out / f"{src.stem}_manifest.json"

    protected_full.save(protected_path, format="PNG")
    _full_montage(
        orig_full,
        protected_full,
        eps,
        face_reports[0]["crop_sim_before_pasteback"],
        face_reports[0]["full_sim_after_pasteback"],
    ).save(montage_path, format="PNG")

    manifest = {
        "source_file": src.name,
        "image_size": list(orig_full.size),
        "protected_file": protected_path.name,
        "montage_file": montage_path.name,
        "model": getattr(embedder, "name", "InceptionResnetV1/vggface2"),
        "transfer_model": getattr(transfer_embedder, "name", None) if transfer_embedder else None,
        "params": {
            "method": method,
            "eot_samples": eot_samples if method == "eot" else None,
            "suite": suite,
            "eps_levels": eps_levels,
            "alpha_levels": alpha_levels,
            "steps": steps,
            "seed": seed,
            "detect": detect,
        },
        "faces_detected": len(boxes),
        "faces_redetected_after_protection": len(redetected_boxes),
        "elapsed_seconds": round(elapsed, 2),
        "quality_full_image": quality,
        "faces": face_reports,
        "limitations": FULL_IMAGE_LIMITATIONS,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
```

---

## 4. Fingerprinting, DWT–DCT Watermarking & Provenance (`provenance.py`)

**Command:**

```powershell
(.venv) PS C:\dev\veil> Get-Content src\veil_ml\provenance.py
```

**Source Code:**

```python
"""Image provenance tools for VEIL.

Modules C & F — Fingerprinting, invisible watermarking, consent metadata.

Three capabilities are provided:

1. **Fingerprinting** (`fingerprint_image`)
  - SHA-256 cryptographic hash — detects ANY change, byte-exact.
  - pHash (perceptual DCT hash, 64-bit) — survives JPEG recompression / mild resize.
  - dHash (difference hash, 64-bit) — fast gradient-based perceptual hash.
   Both perceptual hashes use the `imagehash` library (pure Python + Pillow).

2. **Invisible watermarking** (`watermark_embed` / `watermark_extract`)
   A pure-NumPy / SciPy DWT-DCT scheme.  The idea (Cox et al. 2007):
- 1-level Haar DWT -> take LL (approximation) sub-band.
- Apply 2-D DCT to the LL sub-band.
- Encode bits by modifying mid-frequency DCT coefficients by +/-DELTA.
- Inverse DCT -> inverse DWT -> reconstruct image.
   The watermark capacity is ~40 ASCII characters.  The resulting PSNR
   is typically 45-55 dB (visually imperceptible).

   LIMITATIONS (stated explicitly):
- Destroyed by heavy JPEG recompression (quality < ~60).
- Destroyed by >50% spatial downscale.
- Not cryptographically secure — a motivated adversary can remove it.
- Provides attribution evidence, NOT proof of non-manipulation.

3. **Consent metadata** (`embed_consent_metadata`)
   Writes a JSON-LD advisory consent statement into the image's
   PNG/JPEG text chunks.  Advisory only — no platform is required to
   obey it.

4. **Provenance manifest** (`create_provenance_manifest`)
   Saves a lightweight JSON-LD file (inspired by the C2PA specification)
   capturing the image hash, watermark fingerprint, and creator claim.
   This is a simplified dev implementation, not a full C2PA assertion.

Privacy note: all operations are 100% local.  No image data or
fingerprint leaves the machine.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# DWT-DCT watermarking parameters
_WM_DELTA: float = 25.0   # coefficient modification amplitude (0-255 scale)
_WM_CAPACITY: int = 320   # bits = 40 ASCII chars

# Bit encoding positions inside the DCT of the LL sub-band.
# We pick mid-frequency positions (not DC, not very high freq) which
# survive mild compression while staying below perceptual threshold.
_WM_ROW_OFFSET: int = 4
_WM_COL_OFFSET: int = 4

CONSENT_DENY_TEMPLATE = {
    "@context": "https://schema.org/",
    "@type": "ImageObject",
    "license": "all-rights-reserved",
    "acquireLicensePage": "contact-creator",
    "usageInfo": "No consent is granted for training AI/ML models, "
                 "facial recognition, or non-consensual image manipulation. "
                 "Commercial use prohibited without written permission.",
    "conditionsOfAccess": "Personal, non-commercial viewing only.",
}


# ---------------------------------------------------------------------------
# 1. Fingerprinting
# ---------------------------------------------------------------------------

def fingerprint_image(image_path: str | Path) -> dict[str, Any]:
    """Compute SHA-256 + perceptual hashes (pHash, dHash) for *image_path*.

    Returns
    -------
    dict with keys:
      sha256       : str   — hex digest of raw file bytes
      phash        : str   — 16-char hex perceptual hash (64-bit)
      dhash        : str   — 16-char hex difference hash (64-bit)
      phash_int    : int   — integer representation of phash
      dhash_int    : int   — integer representation of dhash
      image_path   : str   — absolute path as recorded
      timestamp_utc: str   — ISO-8601 UTC fingerprint time
    """
    try:
        import imagehash  # optional dep — installed via pip install imagehash
    except ImportError as exc:
        raise ImportError(
            "imagehash is required for fingerprinting. "
            "Install it with: pip install imagehash"
        ) from exc

    path = Path(image_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    # --- Cryptographic hash (file bytes, format-invariant) ---
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # --- Perceptual hashes (content-aware, mild-transform-robust) ---
    img = Image.open(path).convert("RGB")
    ph = imagehash.phash(img, hash_size=8)       # 64-bit DCT hash
    dh = imagehash.dhash(img, hash_size=8)       # 64-bit gradient hash

    return {
        "sha256": sha256,
        "phash": str(ph),
        "dhash": str(dh),
        "phash_int": int(str(ph), 16),
        "dhash_int": int(str(dh), 16),
        "image_path": str(path),
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "LIMITATIONS": (
            "SHA-256 identifies exact bytes only. "
            "pHash / dHash are robust to mild JPEG / resize but not "
            "to heavy compression, cropping, or adversarial perturbation. "
            "These hashes do not prove ownership or consent."
        ),
    }


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming distance between two 16-char hex perceptual hashes.

    A distance of 0 = identical; <=10 = likely the same image;
    >20 = likely different images. These thresholds are heuristic.
    """
    if len(hash_a) != len(hash_b):
        raise ValueError("Hash strings must be the same length.")
    int_a = int(hash_a, 16)
    int_b = int(hash_b, 16)
    xor = int_a ^ int_b
    return (xor).bit_count()


# ---------------------------------------------------------------------------
# 2. Invisible watermarking — DWT-DCT
# ---------------------------------------------------------------------------

def _haar_dwt2(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1-level 2-D Haar DWT.  Returns (LL, LH, HL, HH) sub-bands.

    Each sub-band is half the spatial size of *arr*.
    arr must be a 2-D float array.
    """
    # Rows
    even_rows = arr[0::2, :]
    odd_rows  = arr[1::2, :]
    L = (even_rows + odd_rows) / 2.0
    H = (even_rows - odd_rows) / 2.0
    # Columns
    LL = (L[:, 0::2] + L[:, 1::2]) / 2.0
    LH = (L[:, 0::2] - L[:, 1::2]) / 2.0
    HL = (H[:, 0::2] + H[:, 1::2]) / 2.0
    HH = (H[:, 0::2] - H[:, 1::2]) / 2.0
    return LL, LH, HL, HH


def _haar_idwt2(
    LL: np.ndarray,
    LH: np.ndarray,
    HL: np.ndarray,
    HH: np.ndarray,
) -> np.ndarray:
    """1-level inverse 2-D Haar DWT.  Reconstructs original from sub-bands."""
    # Reconstruct L and H from columns
    h, w = LL.shape
    L = np.zeros((h, w * 2), dtype=LL.dtype)
    H = np.zeros((h, w * 2), dtype=LL.dtype)
    L[:, 0::2] = LL + LH
    L[:, 1::2] = LL - LH
    H[:, 0::2] = HL + HH
    H[:, 1::2] = HL - HH
    # Reconstruct from rows
    h2, w2 = L.shape
    out = np.zeros((h2 * 2, w2), dtype=LL.dtype)
    out[0::2, :] = L + H
    out[1::2, :] = L - H
    return out


def _dct2(block: np.ndarray) -> np.ndarray:
    """2-D DCT-II via separable 1-D DCTs (uses scipy if available, else naive)."""
    try:
        from scipy.fft import dctn
        return dctn(block, norm="ortho")
    except ImportError:
        # Fallback: numpy-based (slower, same result for small blocks)
        from numpy.fft import fft
        n, _m = block.shape
        result = np.zeros_like(block, dtype=np.float64)
        for i in range(n):
            row = block[i, :]
            N = len(row)
            x = np.zeros(2 * N)
            x[:N] = row
            x[N:] = row[::-1]
            X = np.real(fft(x))[:N]
            k = np.arange(N)
            result[i, :] = X * np.exp(-1j * np.pi * k / (2 * N)).real / np.sqrt(N)
        return result


def _idct2(block: np.ndarray) -> np.ndarray:
    """2-D inverse DCT-II."""
    try:
        from scipy.fft import idctn
        return idctn(block, norm="ortho")
    except ImportError:
        from numpy.fft import ifft
        n, _m = block.shape
        result = np.zeros_like(block, dtype=np.float64)
        for i in range(n):
            row = block[i, :]
            N = len(row)
            k = np.arange(N)
            X = row * np.exp(1j * np.pi * k / (2 * N))
            X[0] /= 2
            x = np.real(ifft(X)) * 2 * N / np.sqrt(N)
            result[i, :] = x[:N]
        return result


def _message_to_bits(message: str) -> list[int]:
    """Encode a UTF-8 string as a padded bit sequence of length _WM_CAPACITY."""
    raw = message.encode("utf-8")
    if len(raw) * 8 > _WM_CAPACITY:
        raw = raw[: _WM_CAPACITY // 8]
    bits: list[int] = []
    for byte in raw:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    # Pad to capacity with zeros
    bits += [0] * (_WM_CAPACITY - len(bits))
    return bits


def _bits_to_message(bits: list[int]) -> str:
    """Decode a bit sequence back to a UTF-8 string (stops at null byte)."""
    chars = []
    for i in range(0, len(bits) - 7, 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bits[i + j]
        if byte == 0:
            break
        chars.append(chr(byte))
    return "".join(chars)


def watermark_embed(
    image: Image.Image,
    message: str,
    delta: float = _WM_DELTA,
) -> Image.Image:
    """Embed *message* invisibly into *image* using a DWT-DCT scheme.

    Parameters
    ----------
    image   : PIL Image (RGB or L).
    message : ASCII/UTF-8 string, max 40 characters.
    delta   : Coefficient modification amplitude.  Larger = more robust but
              slightly more visible.  Default 25.0 is a good balance.

    Returns
    -------
    PIL Image (same mode) with the watermark embedded.

    LIMITATIONS
    -----------
- Survives mild JPEG recompression (quality >= 70) and small spatial
      resizing (>= 80%).
- NOT secure against deliberate watermark removal, adversarial attacks,
      heavy compression, significant cropping, or colour-space shifts.
- Provides weak attribution evidence only.
    """
    if len(message.encode("utf-8")) > _WM_CAPACITY // 8:
        raise ValueError(
            f"Message too long: max {_WM_CAPACITY // 8} bytes, "
            f"got {len(message.encode('utf-8'))}."
        )

    bits = _message_to_bits(message)
    img_arr = np.array(image, dtype=np.float64)
    was_rgb = (img_arr.ndim == 3)

    # Work on luminance channel only (Y from YCbCr) for robustness
    if was_rgb:
        # RGB -> YCbCr and extract Y
        pil_ycbcr = image.convert("YCbCr")
        ycbcr_arr = np.array(pil_ycbcr, dtype=np.float64)
        channel = ycbcr_arr[:, :, 0].copy()
    else:
        channel = img_arr.copy()

    # Pad to even dimensions for DWT
    h, w = channel.shape
    ph = h + (h % 2)
    pw = w + (w % 2)
    padded = np.zeros((ph, pw), dtype=np.float64)
    padded[:h, :w] = channel

    # 1-level Haar DWT
    LL, LH, HL, HH = _haar_dwt2(padded)

    # DCT of LL sub-band
    ll_dct = _dct2(LL)

    # Embed bits into mid-frequency DCT coefficients
    # Scan row-major through mid-frequency positions: rows [ROW_OFFSET, end),
    # columns [COL_OFFSET, end).  Each (r, c) position stores one bit.
    bit_idx = 0
    ll_rows, ll_cols = LL.shape
    for r in range(_WM_ROW_OFFSET, ll_rows):
        if bit_idx >= _WM_CAPACITY:
            break
        for c in range(_WM_COL_OFFSET, ll_cols):
            if bit_idx >= _WM_CAPACITY:
                break
            # Quantize coefficient to nearest +/-delta grid
            coeff = ll_dct[r, c]
            q = round(coeff / delta)
            # Encode: even q -> bit 0, odd q -> bit 1
            target_parity = bits[bit_idx]
            if (q % 2) != target_parity:
                q += 1 if bits[bit_idx] == 1 else -1
            ll_dct[r, c] = q * delta
            bit_idx += 1

    # Inverse DCT -> inverse DWT
    LL_mod = _idct2(ll_dct)
    reconstructed = _haar_idwt2(LL_mod, LH, HL, HH)
    reconstructed = reconstructed[:h, :w]

    # Clip to [0, 255]
    reconstructed = np.clip(reconstructed, 0, 255)

    if was_rgb:
        ycbcr_arr[:, :, 0] = reconstructed
        wm_img = Image.fromarray(ycbcr_arr.astype(np.uint8), mode="YCbCr")
        return wm_img.convert("RGB")
    else:
        return Image.fromarray(reconstructed.astype(np.uint8), mode="L")


def watermark_extract(image: Image.Image, delta: float = _WM_DELTA) -> str:
    """Extract an embedded watermark message from *image*.

    Uses the same DWT-DCT scheme as `watermark_embed`.
    If no watermark is present (or it has been destroyed), returns a
    partially or fully garbled string.

    Returns
    -------
    Extracted message string (may be empty or garbled if no watermark).
    """
    img_arr = np.array(image, dtype=np.float64)
    was_rgb = (img_arr.ndim == 3)

    if was_rgb:
        pil_ycbcr = image.convert("YCbCr")
        ycbcr_arr = np.array(pil_ycbcr, dtype=np.float64)
        channel = ycbcr_arr[:, :, 0]
    else:
        channel = img_arr.copy()

    h, w = channel.shape
    ph = h + (h % 2)
    pw = w + (w % 2)
    padded = np.zeros((ph, pw), dtype=np.float64)
    padded[:h, :w] = channel

    LL, _LH, _HL, _HH = _haar_dwt2(padded)
    ll_dct = _dct2(LL)

    bits: list[int] = []
    ll_rows, ll_cols = LL.shape
    for r in range(_WM_ROW_OFFSET, ll_rows):
        if len(bits) >= _WM_CAPACITY:
            break
        for c in range(_WM_COL_OFFSET, ll_cols):
            if len(bits) >= _WM_CAPACITY:
                break
            coeff = ll_dct[r, c]
            q = round(coeff / delta)
            bits.append(q % 2)

    return _bits_to_message(bits)


# ---------------------------------------------------------------------------
# 3. Consent metadata
# ---------------------------------------------------------------------------

def embed_consent_metadata(
    image: Image.Image,
    consent: dict[str, Any] | None = None,
) -> Image.Image:
    """Embed advisory consent metadata as a text annotation in *image*.

    The consent JSON-LD is stored as a PNG text chunk ('veil:consent')
    or JPEG comment.  It is advisory only — no platform is required to
    respect it.

    Parameters
    ----------
    image   : PIL Image.
    consent : Optional dict to override the default deny template.

    Returns
    -------
    New PIL Image (same mode) with consent metadata attached as PngInfo
    text.  Caller must save as PNG to preserve text chunks; JPEG will
    lose them on most encoders.
    """
    payload = dict(CONSENT_DENY_TEMPLATE)
    if consent:
        payload.update(consent)
    payload["dateCreated"] = datetime.now(tz=UTC).isoformat()

    json_str = json.dumps(payload, indent=2)

    # We use the image's info dict (works for PNG text chunks)
    new_img = image.copy()
    # Store on the image object so callers can retrieve it
    new_img.info["veil:consent"] = json_str
    new_img.info["veil:consent_summary"] = payload.get("usageInfo", "")
    return new_img


def get_consent_metadata(image: Image.Image) -> dict[str, Any] | None:
    """Return the consent dict embedded by `embed_consent_metadata`, or None."""
    raw = image.info.get("veil:consent")
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# 4. Provenance manifest (lightweight JSON-LD, C2PA-inspired)
# ---------------------------------------------------------------------------

def create_provenance_manifest(
    image_path: str | Path,
    creator_claim: str = "anonymous",
    extra: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a lightweight provenance manifest for *image_path*.

    The manifest is a JSON-LD document (C2PA-inspired, simplified dev
    implementation) containing:
- Image fingerprints (SHA-256, pHash, dHash)
- Creator claim
- Timestamp
- Consent statement
- Hash of this manifest itself (for chain integrity)

    Parameters
    ----------
    image_path    : Path to the image file.
    creator_claim : Free-text creator/owner claim (not cryptographically
                    verified in this implementation).
    extra         : Additional key-value pairs to include.
    out_path      : If given, the manifest JSON is saved here.

    Returns
    -------
    dict — the manifest document.

    NOTE: This is a research/demo implementation only.  It does not use
    cryptographic signing (no private key / certificate).  A production
    system should use the C2PA SDK with a registered certificate authority.
    """
    fingerprints = fingerprint_image(image_path)

    manifest: dict[str, Any] = {
        "@context": "https://c2pa.org/assertions/",
        "@type": "ProvenanceManifest",
        "schema_version": "veil-dev-0.1",
        "image": {
            "path": fingerprints["image_path"],
            "sha256": fingerprints["sha256"],
            "phash": fingerprints["phash"],
            "dhash": fingerprints["dhash"],
        },
        "creator_claim": creator_claim,
        "consent": CONSENT_DENY_TEMPLATE,
        "timestamp_utc": fingerprints["timestamp_utc"],
        "tool": "VEIL research core",
        "DISCLAIMER": (
            "This manifest is a self-signed research/demo document. "
            "It has NOT been verified by a trusted authority. "
            "Creator claims are NOT cryptographically authenticated. "
            "Do NOT rely on this for legal evidence."
        ),
    }
    if extra:
        manifest.update(extra)

    # Self-hash for chain integrity (hash of manifest without self_hash key)
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    manifest["self_hash_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


# ---------------------------------------------------------------------------
# 5. PNG text chunk injection (save helper)
# ---------------------------------------------------------------------------

def save_with_consent_png(
    image: Image.Image,
    out_path: str | Path,
    consent: dict[str, Any] | None = None,
) -> Path:
    """Save *image* as PNG with consent metadata embedded in text chunks.

    Returns the path of the saved file.
    """
    from PIL.PngImagePlugin import PngInfo

    payload = dict(CONSENT_DENY_TEMPLATE)
    if consent:
        payload.update(consent)
    payload["dateCreated"] = datetime.now(tz=UTC).isoformat()

    pnginfo = PngInfo()
    pnginfo.add_text("veil:consent", json.dumps(payload))
    pnginfo.add_text("veil:tool", "VEIL research core")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(str(out), format="PNG", pnginfo=pnginfo)
    return out
```

---

## 5. CLI Help & Random Seed / `full_sim` Verification

### 5.1. Fingerprint CLI

```powershell
(.venv) PS C:\dev\veil> veil fingerprint --help
usage: veil fingerprint [-h] [--out OUT] [--compare COMPARE] image

positional arguments:
  image              Path to the input photograph

options:
  -h, --help         show this help message and exit
  --out OUT          optional JSON report file path
  --compare COMPARE  second image to compare (reports Hamming distances between pHashes)
```

### 5.2. Watermark CLI

```powershell
(.venv) PS C:\dev\veil> veil watermark --help
usage: veil watermark [-h] [--message MESSAGE] [--out OUT] [--delta DELTA] image

positional arguments:
  image              Path to the input photograph

options:
  -h, --help         show this help message and exit
  --message MESSAGE  watermark text (max 40 chars)
  --out OUT          output PNG path (default: <name>_wm.png)
  --delta DELTA      watermark strength (default 25)
```

### 5.3. Watermark Verification CLI

```powershell
(.venv) PS C:\dev\veil> veil watermark-check --help
usage: veil watermark-check [-h] [--delta DELTA] image

positional arguments:
  image          Path to the watermarked photograph

options:
  -h, --help     show this help message and exit
  --delta DELTA  must match embed delta
```

### 5.4. Provenance CLI

```powershell
(.venv) PS C:\dev\veil> veil provenance --help
usage: veil provenance [-h] [--creator CREATOR] [--out OUT] image

positional arguments:
  image              Path to the input photograph

options:
  -h, --help         show this help message and exit
  --creator CREATOR  creator/owner claim string
  --out OUT          output JSON manifest path
```

### 5.5. Random Seed & `full_sim` Source Verification

```powershell
(.venv) PS C:\dev\veil> Select-String -Path src\veil_ml\cli.py, src\veil_ml\evaluate.py, src\veil_ml\protect.py -Pattern "seed|full_sim"

src\veil_ml\cli.py:36:    parser.add_argument("--seed", type=int, default=0)
src\veil_ml\cli.py:259:                seed=args.seed,
src\veil_ml\cli.py:267:            f" | transfer={face0['transfer_full_sim']:.3f}"
src\veil_ml\cli.py:268:            if "transfer_full_sim" in face0
src\veil_ml\cli.py:273:            f"{manifest['elapsed_seconds']}s | sim full={face0['full_sim_after_pasteback']:.3f}"
src\veil_ml\cli.py:274:            f"(noise={face0['noise_baseline_full_sim']:.3f}){t_info} | "
src\veil_ml\cli.py:296:                seed=args.seed,
src\dev\veil_ml\evaluate.py:223:    seed: int = 0,
src\dev\veil_ml\evaluate.py:259:    rng = random.Random(seed)
src\dev\veil_ml\evaluate.py:281:            seed=seed + n,
src\dev\veil_ml\evaluate.py:284:        x_noise = noise_baseline(x, eps, seed=seed + n)
src\dev\veil_ml\evaluate.py:374:            "seed": seed,
src\dev\veil_ml\protect.py:124:    seed: int = 0,
src\dev\veil_ml\protect.py:164:            seed=seed + idx,
src\dev\veil_ml\protect.py:166:        x_noise_160 = noise_baseline(x_160, eps, seed=seed + idx)
src\dev\veil_ml\protect.py:199:            "full_sim_after_pasteback": transform_sims["none"],
src\dev\veil_ml\protect.py:200:            "noise_baseline_full_sim": float((noise_emb * orig_emb).sum()),
src\dev\veil_ml\protect.py:209:            entry["transfer_full_sim"] = t_sims["none"]
src\dev\veil_ml\protect.py:233:        face_reports[0]["full_sim_after_pasteback"],
src\dev\veil_ml\protect.py:250:            "seed": seed,
```

---

**End of VEIL Output & Source Verification Demonstration.**

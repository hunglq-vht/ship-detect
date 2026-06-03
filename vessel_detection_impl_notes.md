# Vessel Detection from PlanetScope — Implementation Notes for Claude Code

## Target environment
- **Platform:** Kaggle Notebook (Python 3, GPU T4 available)
- **Input data:** PlanetScope PSScene, 4-band GeoTIFF (Blue, Green, Red, NIR), 3 m GSD
- **Dataset:** [Kaggle Ships in Satellite Imagery](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery) — 4,000 RGB 80×80 px chips, classes: `ship` / `no-ship`, sourced from PlanetScope imagery of San Pedro Bay and San Francisco Bay
- **Goal:** Detect and localise vessels; no training labels available for fine-tuning

---

## Recommended End-to-End Pipeline

```
1. Sea mask (NDWI)
   → 2. Sunglint correction
   → 3a. CFAR on NIR band        (parallel: 3b. Wake detection)
   → 4. Candidate centroids
   → 5. SAM point prompts
   → 6. Size / shape filter
   → 7. Vector / bounding-box output
```

Steps 1–4 are CPU-only (~2 s/tile). Step 5 (SAM) adds ~0.5 s per candidate on GPU. Final output: georeferenced bounding boxes or polygons, no labelled training data required.

---

## Tier 1 — Classical Signal Processing (no model, no GPU)

### 1. Dependencies

```python
# All available in Kaggle base image
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import uniform_filter, label
from skimage.transform import radon
import matplotlib.pyplot as plt
import cv2
import geopandas as gpd
from shapely.geometry import box
```

### 2. Sea Mask — NDWI

Isolate open water before detection to eliminate land false alarms.

```python
def sea_mask(green: np.ndarray, nir: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """
    NDWI = (Green - NIR) / (Green + NIR)
    Positive values = water. Threshold ~0.05 for open ocean.
    Returns boolean mask: True = water.
    """
    ndwi = (green.astype(float) - nir.astype(float)) / \
           (green.astype(float) + nir.astype(float) + 1e-9)
    return ndwi > threshold
```

### 3. Sunglint Correction

Sunglint is spectrally flat across bands. Subtract a scaled NIR from visible bands.

```python
def sunglint_correction(blue, green, red, nir):
    """
    Simple Cox-Munk sunglint correction:
    corrected_band = band - slope * (NIR - NIR_min)
    slope estimated per-scene from regression of NIR vs each visible band
    over clear-water pixels.
    """
    nir_f = nir.astype(float)
    nir_min = np.percentile(nir_f, 1)

    def correct(band):
        b = band.astype(float)
        # linear regression slope over water pixels
        mask = nir_f < np.percentile(nir_f, 20)
        if mask.sum() < 100:
            return b
        slope = np.polyfit(nir_f[mask], b[mask], 1)[0]
        slope = max(0.0, min(slope, 2.0))   # clamp
        return b - slope * (nir_f - nir_min)

    return correct(blue), correct(green), correct(red)
```

### 4a. CFAR Detector (Cell-Average CFAR)

Apply on the NIR band — best water-to-hull contrast.

```python
def cfar_2d(band: np.ndarray,
            guard_cells: int = 3,
            bg_cells: int = 21,
            pfa: float = 1e-4) -> np.ndarray:
    """
    Cell-Average CFAR (CA-CFAR) on a 2-D image.

    Parameters
    ----------
    band        : 2-D float array (single band, e.g. NIR)
    guard_cells : half-size of guard window (pixels)
    bg_cells    : half-size of background estimation window (pixels)
    pfa         : desired probability of false alarm

    Returns
    -------
    Boolean array, True where a vessel is detected.
    """
    img = band.astype(float)
    gc = guard_cells
    bc = bg_cells

    outer_size = (bc + gc) * 2 + 1
    inner_size = gc * 2 + 1

    outer_sum = uniform_filter(img, outer_size) * outer_size**2
    inner_sum = uniform_filter(img, inner_size) * inner_size**2
    n_bg = outer_size**2 - inner_size**2

    bg_mean = (outer_sum - inner_sum) / n_bg

    # Threshold: for exponential clutter model alpha = -ln(Pfa) / N_bg
    alpha = bg_mean * (-np.log(pfa))
    return img > alpha


def detect_cfar(nir: np.ndarray, sea: np.ndarray,
                guard: int = 3, bg: int = 21, pfa: float = 1e-4,
                min_area_px: int = 2, max_area_px: int = 200):
    """
    Run CFAR, apply sea mask, label connected components, return centroids.

    Returns list of (row, col, area_px) tuples.
    """
    det = cfar_2d(nir, guard, bg, pfa)
    det = det & sea

    labeled, n = label(det)
    centroids = []
    for i in range(1, n + 1):
        region = (labeled == i)
        area = region.sum()
        if min_area_px <= area <= max_area_px:
            rows, cols = np.where(region)
            centroids.append((int(rows.mean()), int(cols.mean()), area))
    return centroids
```

### 4b. Wake Detection (Hough / Radon)

For small/fast vessels — detect Kelvin wake (±19.5° V-shape) instead of the vessel body.

```python
def detect_wakes(nir: np.ndarray, sea: np.ndarray,
                 patch_size: int = 256, step: int = 128,
                 wake_angle_tol: float = 4.0):
    """
    Slide a window over the sea-masked NIR image.
    Apply Radon transform inside each patch; peaks near ±19.5° from
    the dominant sailing direction indicate a Kelvin wake.
    Returns list of (row, col) apex estimates.
    """
    # High-pass filter to emphasise wake texture
    bg = uniform_filter(nir.astype(float), 50)
    hp = nir.astype(float) - bg
    hp[~sea] = 0.0
    hp = np.clip(hp, 0, None)

    h, w = hp.shape
    apexes = []
    theta_range = np.linspace(0, 179, 180)  # degrees

    for r in range(0, h - patch_size, step):
        for c in range(0, w - patch_size, step):
            patch = hp[r:r+patch_size, c:c+patch_size]
            if patch.max() < patch.mean() * 3:
                continue   # no strong target, skip

            sinogram = radon(patch, theta=theta_range, circle=False)
            projection_sum = sinogram.max(axis=0)

            # Look for two symmetric peaks ~19.5° apart
            peak_idx = np.argmax(projection_sum)
            peak_angle = theta_range[peak_idx]

            for target_angle in [19.5, 180 - 19.5]:
                if abs(peak_angle - target_angle) < wake_angle_tol:
                    # Apex estimate: center of the patch
                    apexes.append((r + patch_size // 2, c + patch_size // 2))
                    break

    return apexes


def merge_detections(cfar_centroids, wake_apexes, merge_radius_px: int = 20):
    """Merge CFAR and wake detections that are within merge_radius of each other."""
    all_pts = [(r, c, 'cfar', a) for r, c, a in cfar_centroids]
    all_pts += [(r, c, 'wake', 0) for r, c in wake_apexes]
    # Simple radius-based NMS
    kept = []
    used = set()
    for i, (r1, c1, src, area) in enumerate(all_pts):
        if i in used:
            continue
        kept.append((r1, c1, src, area))
        for j, (r2, c2, _, _) in enumerate(all_pts):
            if j != i and j not in used:
                if ((r1-r2)**2 + (c1-c2)**2)**0.5 < merge_radius_px:
                    used.add(j)
    return kept
```

### 5. Spectral Index Approach (alternative to CFAR)

Use this if the scene does not have strong enough NIR contrast for CFAR.

```python
def spectral_vessel_score(red, nir, sea):
    """
    NIR / (Red + NIR) ratio. Vessels have higher NIR than water.
    Returns score map in [0, 1]; threshold empirically (try 0.55–0.70).
    """
    score = nir.astype(float) / (red.astype(float) + nir.astype(float) + 1e-9)
    score[~sea] = 0.0
    return score

def threshold_detections(score_map, sea, threshold=0.62,
                          min_area_px=2, max_area_px=200):
    det = (score_map > threshold) & sea
    labeled, n = label(det)
    centroids = []
    for i in range(1, n + 1):
        region = (labeled == i)
        area = region.sum()
        if min_area_px <= area <= max_area_px:
            rows, cols = np.where(region)
            centroids.append((int(rows.mean()), int(cols.mean()), area))
    return centroids
```

---

## Tier 2 — Pretrained Deep Learning (zero/few-shot, GPU recommended)

### 1. Dependencies

```python
# Install in first Kaggle cell
!pip install -q segment-geospatial ultralytics

from samgeo import SamGeo
from ultralytics import YOLO
import torch
```

### 2. SAM (Segment Anything Model) via samgeo

Use CFAR centroids from Tier 1 as point prompts — hybrid pipeline.

```python
def run_sam_with_prompts(image_path: str,
                         centroids: list,
                         output_vector: str = "vessels.gpkg"):
    """
    Use SAM in point-prompt mode to segment vessels identified by CFAR.

    Parameters
    ----------
    image_path  : path to input GeoTIFF (3-band RGB for SAM; use visual bands)
    centroids   : list of (row, col, area) from CFAR/spectral detection
    output_vector: output GeoPackage path
    """
    sam = SamGeo(
        model_type="vit_h",           # most accurate; use vit_b for speed
        automatic=False,
        sam_kwargs=None
    )
    sam.set_image(image_path)

    # Convert pixel centroids to (col, row) point format expected by samgeo
    point_coords = [[c, r] for r, c, _ in centroids]
    point_labels = [1] * len(point_coords)   # 1 = foreground point

    sam.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        point_crs="pixel",            # or supply CRS coords if georeferenced
        output=output_vector.replace(".gpkg", ".tif")
    )
    sam.tiff_to_vector(
        output_vector.replace(".gpkg", ".tif"),
        output_vector
    )
    return output_vector


def run_sam_automatic(sea_tile_path: str,
                      output_vector: str = "vessels_auto.gpkg",
                      min_area_m2: float = 50,
                      max_area_m2: float = 25000):
    """
    SAM automatic mode over a sea-masked tile. No prompts needed.
    Filter resulting masks by area (3 m GSD → 1 px = 9 m²).
    """
    sam = SamGeo(
        model_type="vit_h",
        automatic=True,
        sam_kwargs={
            "points_per_side": 32,
            "pred_iou_thresh": 0.88,
            "stability_score_thresh": 0.95,
            "min_mask_region_area": int(min_area_m2 / 9),  # convert m² → px
        }
    )
    sam.generate(sea_tile_path, output=output_vector.replace(".gpkg", ".tif"))
    sam.tiff_to_vector(
        output_vector.replace(".gpkg", ".tif"),
        output_vector
    )

    import geopandas as gpd
    gdf = gpd.read_file(output_vector)
    gdf = gdf[(gdf.area >= min_area_m2) & (gdf.area <= max_area_m2)]

    # Elongation filter: vessels are typically elongated
    def elongation(geom):
        mbr = geom.minimum_rotated_rectangle
        coords = list(mbr.exterior.coords)
        sides = [
            ((coords[i][0]-coords[i+1][0])**2 +
             (coords[i][1]-coords[i+1][1])**2)**0.5
            for i in range(4)
        ]
        sides.sort()
        return sides[-1] / (sides[0] + 1e-9)

    gdf["elongation"] = gdf.geometry.apply(elongation)
    vessels = gdf[gdf["elongation"] > 1.5]
    vessels.to_file(output_vector.replace(".gpkg", "_filtered.gpkg"),
                    driver="GPKG")
    return vessels
```

### 3. YOLO pretrained on DOTA / xView (optical ship weights)

Good for vessels larger than ~5 pixels (≥15 m real-world).

```python
def run_yolo_ship_detection(image_path: str,
                             model_weights: str = "yolov8x-obb.pt",
                             conf: float = 0.25,
                             imgsz: int = 1024):
    """
    Run pretrained YOLOv8 OBB (oriented bounding box) on a scene tile.
    Model trained on DOTA-v2; ship class index = 8 in DOTA label set.

    For xView weights (60 cm imagery), ship-class indices vary —
    check the model's data.yaml for the correct index.
    """
    model = YOLO(model_weights)
    results = model.predict(
        source=image_path,
        conf=conf,
        imgsz=imgsz,
        classes=[8],          # DOTA ship class; adjust for xView weights
        device=0 if torch.cuda.is_available() else "cpu"
    )

    detections = []
    for r in results:
        if r.obb is not None:
            for box_coords, conf_score in zip(r.obb.xyxyxyxy, r.obb.conf):
                detections.append({
                    "coords": box_coords.cpu().numpy().tolist(),
                    "conf": float(conf_score)
                })
    return detections


# Alternative: standard axis-aligned boxes with YOLOv8
def run_yolo_standard(image_path: str, conf: float = 0.25):
    model = YOLO("yolov8x.pt")   # pretrained COCO; boat class = 8
    results = model.predict(source=image_path, conf=conf,
                             classes=[8])   # COCO 'boat'
    return results[0].boxes.xyxy.cpu().numpy()
```

### 4. Kaggle Dataset Loading (Chips mode)

The Kaggle dataset delivers 80×80 px chips. Use this loader for evaluation.

```python
import json, os
from pathlib import Path
from PIL import Image

def load_kaggle_chips(data_dir: str = "/kaggle/input/ships-in-satellite-imagery/shipsnet"):
    """
    Load PlanetScope ship chips from the Kaggle dataset.
    JSON file: { "data": [[r,g,b,...], ...], "labels": [0/1, ...],
                 "locations": [[lon,lat], ...], "scene_ids": [...] }

    Returns: images (N, 80, 80, 3) uint8, labels (N,) int, locations list
    """
    json_path = Path(data_dir) / "shipsnet.json"
    with open(json_path) as f:
        dataset = json.load(f)

    data   = np.array(dataset["data"], dtype=np.uint8)   # (N, 19200)
    labels = np.array(dataset["labels"], dtype=np.int32) # 1=ship, 0=no-ship
    locs   = dataset.get("locations", [])

    # Reshape: 3 channels × 80 × 80 → 80 × 80 × 3
    images = data.reshape(-1, 3, 80, 80).transpose(0, 2, 3, 1)
    return images, labels, locs


def evaluate_on_chips(detect_fn, images, labels, threshold=0.5):
    """
    Evaluate a detection function on chip images.
    detect_fn(img_rgb) should return a score in [0,1] or bool.
    """
    from sklearn.metrics import classification_report, roc_auc_score
    scores = np.array([detect_fn(img) for img in images])
    preds  = (scores > threshold).astype(int)
    print(classification_report(labels, preds,
                                  target_names=["no-ship", "ship"]))
    print(f"AUC: {roc_auc_score(labels, scores):.4f}")
    return scores
```

---

## Full Pipeline — Putting It Together

```python
def vessel_detection_pipeline(tif_path: str,
                               use_sam: bool = True,
                               use_yolo: bool = False):
    """
    Full zero-shot vessel detection pipeline for a PlanetScope 4-band GeoTIFF.

    Band order assumed: [Blue=1, Green=2, Red=3, NIR=4]
    """
    # --- Step 1: Load image ---
    with rasterio.open(tif_path) as src:
        blue  = src.read(1).astype(float)
        green = src.read(2).astype(float)
        red   = src.read(3).astype(float)
        nir   = src.read(4).astype(float)
        profile = src.profile
        transform = src.transform

    # --- Step 2: Sea mask ---
    sea = sea_mask(green, nir, threshold=0.05)
    print(f"Sea pixels: {sea.sum():,} / {sea.size:,}")

    # --- Step 3: Sunglint correction ---
    blue_c, green_c, red_c = sunglint_correction(blue, green, red, nir)

    # --- Step 4a: CFAR detection on NIR ---
    cfar_hits = detect_cfar(nir, sea, guard=3, bg=21, pfa=1e-4,
                             min_area_px=2, max_area_px=200)
    print(f"CFAR detections: {len(cfar_hits)}")

    # --- Step 4b: Wake detection (parallel) ---
    wake_hits = detect_wakes(nir, sea, patch_size=256, step=128)
    print(f"Wake detections: {len(wake_hits)}")

    # --- Step 4c: Merge ---
    all_centroids = merge_detections(cfar_hits, wake_hits)
    print(f"Merged candidates: {len(all_centroids)}")

    # --- Step 5: SAM refinement (optional, GPU) ---
    if use_sam and len(all_centroids) > 0:
        # Write RGB visual tile for SAM
        rgb_path = tif_path.replace(".tif", "_rgb.tif")
        with rasterio.open(rgb_path, "w", **{**profile, "count": 3}) as dst:
            for i, band in enumerate([red_c, green_c, blue_c], start=1):
                dst.write(np.clip(band, 0, 10000).astype(np.uint16), i)

        sam_output = run_sam_with_prompts(
            rgb_path,
            [(r, c, a) for r, c, src, a in all_centroids],
            output_vector=tif_path.replace(".tif", "_vessels.gpkg")
        )
        print(f"SAM output: {sam_output}")

    # --- Step 6: YOLO (optional, for large vessels) ---
    if use_yolo:
        yolo_hits = run_yolo_ship_detection(tif_path)
        print(f"YOLO detections: {len(yolo_hits)}")

    # --- Step 7: Return centroids with geo-coordinates ---
    results = []
    for r, c, src, area in all_centroids:
        lon, lat = transform * (c, r)
        results.append({"row": r, "col": c, "lon": lon, "lat": lat,
                         "area_px": area, "source": src})
    return results


# --- Quick chip-level evaluation (Kaggle dataset) ---
def chip_score(img_rgb: np.ndarray) -> float:
    """
    Score a single 80×80 RGB chip from the Kaggle dataset.
    Returns probability-like score for 'ship'.
    No NIR available in the Kaggle chip dataset — use green channel as proxy.
    """
    r = img_rgb[:, :, 0].astype(float)
    g = img_rgb[:, :, 1].astype(float)
    # Proxy: vessels tend to be brighter than surrounding water
    center = img_rgb[30:50, 30:50]
    border = np.concatenate([img_rgb[:10].ravel(), img_rgb[-10:].ravel()])
    brightness_ratio = center.mean() / (border.mean() + 1e-9)
    return float(np.clip((brightness_ratio - 1.0) / 3.0, 0.0, 1.0))
```

---

## Implementation Notes for Claude Code

1. **Band order:** The Kaggle chip dataset is **RGB only** (no NIR). For full-pipeline testing with NIR, download a raw PSScene 4-band analytic asset from the Planet API. The chip dataset is useful for evaluating chip-level classifiers.

2. **Tile size:** Process large GeoTIFFs in 512×512 px tiles with 64 px overlap to avoid CFAR edge effects; stitch detections after NMS.

3. **CFAR tuning knobs:**
   - `pfa=1e-4` is a good start; lower (e.g. `1e-5`) reduces false alarms at the cost of missed detections
   - Increase `bg_cells` in open ocean; decrease near coastlines where background is more heterogeneous
   - `min_area_px=2` catches 1–2 px vessels; raise to 5 for fewer false positives from glint

4. **SAM model choice:**
   - `vit_h` — best accuracy, ~2.4 GB VRAM
   - `vit_l` — balanced, ~1.7 GB VRAM
   - `vit_b` — fastest, ~0.4 GB VRAM, adequate for point-prompt mode

5. **YOLO weights to try (in order of likely transfer quality):**
   - `yolov8x-obb.pt` pretrained on DOTA-v2 (ship class 8) — best for oriented detection
   - Search HuggingFace for `yolov8-ships` or `xview-ships` for domain-specific weights
   - COCO `yolov8x.pt` with class 8 (boat) — lower precision but zero setup

6. **Evaluation:** Use the Kaggle `shipsnet.json` chip dataset for a quick quantitative check. Target metrics: precision ≥ 0.80, recall ≥ 0.75 at the chosen threshold.

7. **Dependencies (add to first Kaggle cell):**
```
!pip install -q segment-geospatial ultralytics rasterio scikit-image geopandas shapely
```

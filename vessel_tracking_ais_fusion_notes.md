# Vessel Tracking and AIS Fusion — Implementation Notes for Claude Code

Extends: `vessel_detection_impl_notes.md`

---

## Problem statement

PlanetScope provides one image per day at best over a given location. AIS receivers (satellite or terrestrial) update every 2–10 seconds for moving vessels. Radar may update every few seconds to minutes. The goal is to:

1. **Track** vessels across multiple satellite passes using only detections (no AIS required)
2. **Bridge** the gap between passes by propagating known AIS positions forward in time
3. **Fuse** the propagated AIS position with the satellite detection to confirm identity or flag anomalies

Three outcomes from fusion:
- **Matched** — satellite detection aligns with a propagated AIS position → confirmed vessel + identity
- **Dark vessel** — satellite detection has no nearby AIS position → unregistered or transponder-off vessel
- **AIS spoof** — AIS position present but no satellite detection at that location → false broadcast

---

## Layer 1 — Satellite-only tracking across multiple passes

### Concept

Between two satellite passes (say, 24 h apart), a 10-knot vessel travels ~240 km. Given a 50 km × 50 km scene, there is no direct pixel-level continuity — tracking must be done by state propagation, not optical flow.

The approach: build a **track state** `(lat, lon, sog_est, cog_est, timestamp)` per detected vessel. On each new pass, associate new detections to existing tracks via a cost matrix (distance + heading consistency), and update states with a Kalman filter.

### 1.1 Vessel state and Kalman filter

```python
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class VesselTrack:
    """
    State for a single tracked vessel across satellite passes.
    State vector: [lat, lon, vn, ve]  (position + velocity in m/s, N/E components)
    """
    track_id: int
    state: np.ndarray         # shape (4,): [lat_m, lon_m, vn, ve]
    covariance: np.ndarray    # shape (4,4): state uncertainty
    last_seen: float          # Unix timestamp of last update
    detection_count: int = 1
    mmsi: Optional[str] = None   # filled in after AIS fusion
    status: str = "unknown"      # 'matched', 'dark', 'lost'

    # Kalman filter matrices (constant-velocity model)
    # State transition: x_{k+1} = F * x_k
    # Measurement:      z_k     = H * x_k + noise

    def predict(self, dt_seconds: float,
                process_noise_m: float = 500.0):
        """
        Propagate state forward by dt_seconds.
        process_noise_m: position uncertainty added per second (metres).
        A 10-knot vessel covers ~5 m/s; allow ~500 m/s² process noise
        over a 24-h gap to capture course changes.
        """
        # Convert lat/lon to local metres (equirectangular approx)
        # For proper geo use pyproj: Proj("epsg:4326") -> local UTM
        dt = dt_seconds
        F = np.array([
            [1, 0, dt, 0 ],
            [0, 1, 0,  dt],
            [0, 0, 1,  0 ],
            [0, 0, 0,  1 ],
        ], dtype=float)

        # Process noise covariance (Singer acceleration model)
        q = process_noise_m**2
        Q = np.array([
            [q*dt**4/4, 0, q*dt**3/2, 0],
            [0, q*dt**4/4, 0, q*dt**3/2],
            [q*dt**3/2, 0, q*dt**2,   0],
            [0, q*dt**3/2, 0, q*dt**2],
        ])

        self.state = F @ self.state
        self.covariance = F @ self.covariance @ F.T + Q
        return self

    def update(self, measurement: np.ndarray,
               meas_noise_m: float = 100.0):
        """
        Update state with a position measurement [lat_m, lon_m].
        meas_noise_m: satellite geolocation accuracy in metres.
        PlanetScope ortho accuracy is typically 3–10 m CE90.
        """
        H = np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0]], dtype=float)
        R = np.eye(2) * meas_noise_m**2

        z = measurement  # (2,)
        y = z - H @ self.state                  # innovation
        S = H @ self.covariance @ H.T + R       # innovation covariance
        K = self.covariance @ H.T @ np.linalg.inv(S)  # Kalman gain

        self.state = self.state + K @ y
        self.covariance = (np.eye(4) - K @ H) @ self.covariance
        self.detection_count += 1
        return self
```

### 1.2 Geographic helpers

```python
import math

EARTH_RADIUS_M = 6_371_000.0

def latlon_to_metres(lat, lon, ref_lat, ref_lon):
    """Convert lat/lon to local metres relative to a reference point."""
    dlat = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    dlon = math.radians(lon - ref_lon) * EARTH_RADIUS_M * math.cos(math.radians(ref_lat))
    return dlat, dlon

def metres_to_latlon(dn, de, ref_lat, ref_lon):
    dlat = dn / EARTH_RADIUS_M
    dlon = de / (EARTH_RADIUS_M * math.cos(math.radians(ref_lat)))
    return ref_lat + math.degrees(dlat), ref_lon + math.degrees(dlon)

def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres between two lat/lon points."""
    R = EARTH_RADIUS_M
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return 2 * R * math.asin(math.sqrt(a))
```

### 1.3 Multi-pass data association (Hungarian algorithm)

```python
from scipy.optimize import linear_sum_assignment

def associate_detections_to_tracks(
        tracks: list,          # list of VesselTrack (already predicted forward)
        detections: list,      # list of dicts: {lat, lon, conf, ...}
        ref_lat: float,
        ref_lon: float,
        max_dist_m: float = 50_000,  # 50 km gate for 24-h gap at 15 kn
) -> tuple:
    """
    Hungarian (Jonker-Volgenant) assignment of detections to existing tracks.

    Returns:
        matches     : list of (track_idx, det_idx)
        unmatched_tracks : list of track_idx (no detection found)
        unmatched_dets   : list of det_idx   (new vessel candidate)
    """
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    n_t, n_d = len(tracks), len(detections)
    cost = np.full((n_t, n_d), fill_value=1e9)

    for i, track in enumerate(tracks):
        pred_lat, pred_lon = metres_to_latlon(
            track.state[0], track.state[1], ref_lat, ref_lon)
        for j, det in enumerate(detections):
            dist = haversine_m(pred_lat, pred_lon, det["lat"], det["lon"])
            if dist < max_dist_m:
                cost[i, j] = dist

    row_ind, col_ind = linear_sum_assignment(cost)
    matches, unmatched_tracks, unmatched_dets = [], [], []

    matched_tracks, matched_dets = set(), set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < max_dist_m:
            matches.append((r, c))
            matched_tracks.add(r)
            matched_dets.add(c)

    unmatched_tracks = [i for i in range(n_t) if i not in matched_tracks]
    unmatched_dets   = [j for j in range(n_d) if j not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets
```

### 1.4 Track manager (handles one satellite pass)

```python
import time

class TrackManager:
    def __init__(self, max_lost_seconds: float = 86400 * 3):
        self.tracks: list[VesselTrack] = []
        self._next_id = 0
        self.max_lost_seconds = max_lost_seconds
        self.ref_lat = 0.0
        self.ref_lon = 0.0

    def process_pass(self, detections: list, pass_timestamp: float):
        """
        Call once per satellite pass.
        detections: list of {lat, lon, conf, bbox, ...}
        pass_timestamp: Unix timestamp of image acquisition
        """
        if not self.tracks:
            # First pass: initialise a track per detection
            self._init_from_detections(detections, pass_timestamp)
            return

        # Step 1: predict all tracks forward to pass time
        for track in self.tracks:
            dt = pass_timestamp - track.last_seen
            track.predict(dt)

        # Step 2: associate
        matches, unmatched_t, unmatched_d = associate_detections_to_tracks(
            self.tracks, detections, self.ref_lat, self.ref_lon)

        # Step 3: update matched tracks
        for t_idx, d_idx in matches:
            det = detections[d_idx]
            dn, de = latlon_to_metres(
                det["lat"], det["lon"], self.ref_lat, self.ref_lon)
            self.tracks[t_idx].update(np.array([dn, de]))
            self.tracks[t_idx].last_seen = pass_timestamp

        # Step 4: create new tracks for unmatched detections
        for d_idx in unmatched_d:
            self._init_from_detections([detections[d_idx]], pass_timestamp)

        # Step 5: drop stale tracks
        cutoff = pass_timestamp - self.max_lost_seconds
        self.tracks = [t for t in self.tracks if t.last_seen >= cutoff]

    def _init_from_detections(self, detections, timestamp):
        for det in detections:
            dn, de = latlon_to_metres(
                det["lat"], det["lon"], self.ref_lat, self.ref_lon)
            track = VesselTrack(
                track_id=self._next_id,
                state=np.array([dn, de, 0.0, 0.0]),
                covariance=np.diag([1000**2, 1000**2, 5**2, 5**2]),
                last_seen=timestamp,
            )
            self.tracks.append(track)
            self._next_id += 1
```

---

## Layer 2 — AIS position propagation

### 2.1 The core problem

AIS has up to 30-min gaps in satellite coverage and deliberately dark vessels. When a satellite image arrives at time `t_img`, the closest AIS message for a vessel may be from time `t_ais` where `|t_img - t_ais|` can be minutes to hours. The vessel must be propagated from `t_ais` to `t_img` before spatial matching.

### 2.2 Dead reckoning (classical, no ML)

```python
import math

KNOTS_TO_MS = 0.5144

def dead_reckon(lat0: float, lon0: float,
                sog_kn: float, cog_deg: float,
                dt_seconds: float) -> tuple[float, float]:
    """
    Propagate a vessel position by dead reckoning.

    lat0, lon0 : last known position (decimal degrees)
    sog_kn     : speed over ground (knots)
    cog_deg    : course over ground (degrees true, 0=N, 90=E)
    dt_seconds : time elapsed since last AIS fix

    Returns: (lat_new, lon_new)
    """
    speed_ms = sog_kn * KNOTS_TO_MS
    dist_m   = speed_ms * dt_seconds
    bearing  = math.radians(cog_deg)

    lat0_r = math.radians(lat0)
    lon0_r = math.radians(lon0)
    d_R    = dist_m / EARTH_RADIUS_M

    lat1_r = math.asin(
        math.sin(lat0_r) * math.cos(d_R) +
        math.cos(lat0_r) * math.sin(d_R) * math.cos(bearing)
    )
    lon1_r = lon0_r + math.atan2(
        math.sin(bearing) * math.sin(d_R) * math.cos(lat0_r),
        math.cos(d_R) - math.sin(lat0_r) * math.sin(lat1_r)
    )
    return math.degrees(lat1_r), math.degrees(lon1_r)


def propagation_uncertainty_m(sog_kn: float,
                               dt_seconds: float,
                               heading_error_deg: float = 5.0,
                               speed_error_frac: float = 0.05) -> float:
    """
    Estimate 1-sigma position uncertainty after dead reckoning.
    Grows with time and speed. Returns radius in metres.
    """
    speed_ms = sog_kn * KNOTS_TO_MS
    dist_m   = speed_ms * dt_seconds
    # Lateral error from heading uncertainty
    lateral  = dist_m * math.sin(math.radians(heading_error_deg))
    # Along-track error from speed uncertainty
    along    = dist_m * speed_error_frac
    return math.sqrt(lateral**2 + along**2) + 100  # +100 m GPS noise floor
```

### 2.3 LSTM trajectory prediction (ML approach for curvy/manoeuvring vessels)

Use this when `dt > 30 min` or the vessel is known to manoeuvre (ferry, fishing vessel).

```python
import torch
import torch.nn as nn

class VesselLSTM(nn.Module):
    """
    Sequence-to-one vessel trajectory predictor.
    Input: last N AIS points as (delta_lat, delta_lon, sog, cog_sin, cog_cos)
    Output: predicted (delta_lat, delta_lon) at t + dt
    """
    def __init__(self, input_dim=5, hidden_dim=64, n_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, n_layers,
                            batch_first=True, dropout=dropout)
        self.fc   = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def prepare_ais_sequence(ais_records: list, window: int = 10) -> torch.Tensor:
    """
    ais_records: list of dicts with keys lat, lon, sog, cog, timestamp
                 sorted by timestamp ascending, at least `window` records.
    Returns tensor of shape (1, window, 5).
    """
    seq = ais_records[-window:]
    rows = []
    for i in range(1, len(seq)):
        prev, curr = seq[i-1], seq[i]
        dlat = curr["lat"] - prev["lat"]
        dlon = curr["lon"] - prev["lon"]
        sog  = curr["sog"] / 30.0   # normalise to ~[0,1]
        cog_r = math.radians(curr["cog"])
        rows.append([dlat, dlon, sog, math.sin(cog_r), math.cos(cog_r)])
    while len(rows) < window:
        rows.insert(0, [0.0, 0.0, 0.0, 0.0, 1.0])
    return torch.tensor(rows, dtype=torch.float32).unsqueeze(0)


# Pretrained weights are available from:
# https://github.com/ikostrikov/trajectory-prediction  (maritime LSTM)
# or train on any AIS history dataset (MarineTraffic, Global Fishing Watch, etc.)
```

### 2.4 Propagation driver

```python
def propagate_ais_to_image_time(ais_records: list,
                                 image_timestamp: float,
                                 lstm_model=None,
                                 max_dr_seconds: float = 3600) -> dict:
    """
    Given AIS history for one vessel, compute the expected position
    at image_timestamp.

    Returns dict with keys:
        lat, lon        : propagated position
        sigma_m         : 1-sigma uncertainty radius
        method          : 'dead_reckon' | 'lstm' | 'last_known'
        dt_seconds      : time gap bridged
    """
    if not ais_records:
        return None

    # Sort and find closest record before image time
    sorted_records = sorted(ais_records, key=lambda r: r["timestamp"])
    before = [r for r in sorted_records if r["timestamp"] <= image_timestamp]
    if not before:
        return None

    last = before[-1]
    dt = image_timestamp - last["timestamp"]

    if dt < 60:
        # Close enough — use last position directly
        return {
            "lat": last["lat"], "lon": last["lon"],
            "sigma_m": 50.0, "method": "last_known", "dt_seconds": dt
        }

    if lstm_model is not None and len(before) >= 5:
        # Use LSTM for longer gaps
        seq = prepare_ais_sequence(before)
        with torch.no_grad():
            delta = lstm_model(seq).squeeze().numpy()
        lat_pred = last["lat"] + delta[0]
        lon_pred = last["lon"] + delta[1]
        sigma = propagation_uncertainty_m(last["sog"], dt) * 1.5  # LSTM adds uncertainty
        return {
            "lat": lat_pred, "lon": lon_pred,
            "sigma_m": sigma, "method": "lstm", "dt_seconds": dt
        }

    # Default: dead reckoning
    lat_dr, lon_dr = dead_reckon(
        last["lat"], last["lon"], last["sog"], last["cog"], dt)
    sigma = propagation_uncertainty_m(last["sog"], dt)
    return {
        "lat": lat_dr, "lon": lon_dr,
        "sigma_m": sigma, "method": "dead_reckon", "dt_seconds": dt
    }
```

---

## Layer 3 — Spatial association and identity fusion

### 3.1 Match satellite detections to propagated AIS positions

```python
def fuse_detections_with_ais(
        sat_detections: list,       # [{lat, lon, track_id, ...}]
        ais_propagated: list,       # [{mmsi, lat, lon, sigma_m, vessel_name, ...}]
        match_threshold_sigma: float = 3.0,   # match if dist < N * sigma
        absolute_cap_m: float = 10_000,       # hard cap regardless of speed
) -> list:
    """
    Associate satellite detections with AIS-propagated positions.

    Match condition:  haversine_distance < min(sigma * threshold, absolute_cap)

    Returns list of result dicts with status:
        'matched'  : sat detection + AIS identity confirmed
        'dark'     : sat detection with no AIS match → potential dark vessel
        'spoof'    : AIS position with no sat detection → possible spoofing
    """
    results = []
    used_ais = set()
    used_det = set()

    # Build cost matrix
    n_s, n_a = len(sat_detections), len(ais_propagated)
    if n_s == 0 and n_a == 0:
        return results

    cost = np.full((n_s, n_a), fill_value=1e9) if n_s > 0 and n_a > 0 else None

    if cost is not None:
        for i, det in enumerate(sat_detections):
            for j, ais in enumerate(ais_propagated):
                dist = haversine_m(det["lat"], det["lon"],
                                    ais["lat"], ais["lon"])
                gate = min(ais["sigma_m"] * match_threshold_sigma,
                           absolute_cap_m)
                if dist < gate:
                    cost[i, j] = dist

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 1e9:
                det, ais = sat_detections[r], ais_propagated[c]
                results.append({
                    "status": "matched",
                    "track_id": det.get("track_id"),
                    "mmsi": ais["mmsi"],
                    "vessel_name": ais.get("vessel_name", ""),
                    "ship_type": ais.get("ship_type", ""),
                    "fused_lat": (det["lat"] + ais["lat"]) / 2,  # simple blend
                    "fused_lon": (det["lon"] + ais["lon"]) / 2,
                    "match_dist_m": cost[r, c],
                    "ais_sigma_m": ais["sigma_m"],
                    "ais_method": ais.get("method", ""),
                    "sat_conf": det.get("conf", None),
                })
                used_ais.add(c)
                used_det.add(r)

    # Unmatched satellite detections → dark vessels
    for i, det in enumerate(sat_detections):
        if i not in used_det:
            results.append({
                "status": "dark",
                "track_id": det.get("track_id"),
                "mmsi": None,
                "fused_lat": det["lat"],
                "fused_lon": det["lon"],
                "sat_conf": det.get("conf", None),
            })

    # Unmatched AIS positions → possible spoofing or missed detection
    for j, ais in enumerate(ais_propagated):
        if j not in used_ais:
            results.append({
                "status": "spoof_or_missed",
                "mmsi": ais["mmsi"],
                "vessel_name": ais.get("vessel_name", ""),
                "ais_lat": ais["lat"],
                "ais_lon": ais["lon"],
                "ais_sigma_m": ais["sigma_m"],
            })

    return results
```

### 3.2 Optional: vessel size cross-check

AIS static data includes vessel dimensions (LOA, beam). The satellite bounding box provides a pixel-based length estimate. Cross-checking adds another confirmation signal.

```python
def size_consistency_score(bbox_pixels: list,
                            gsd_m: float,
                            ais_length_m: float,
                            ais_beam_m: float,
                            tolerance_frac: float = 0.4) -> float:
    """
    Return a consistency score [0, 1] between satellite bbox and AIS dimensions.
    bbox_pixels: [x1, y1, x2, y2] in pixels
    gsd_m: ground sample distance (metres per pixel); PlanetScope = 3.0
    """
    px_w = abs(bbox_pixels[2] - bbox_pixels[0])
    px_h = abs(bbox_pixels[3] - bbox_pixels[1])
    est_len_m = max(px_w, px_h) * gsd_m
    est_beam_m = min(px_w, px_h) * gsd_m

    len_ratio  = min(est_len_m, ais_length_m) / max(est_len_m, ais_length_m + 1e-9)
    beam_ratio = min(est_beam_m, ais_beam_m)  / max(est_beam_m, ais_beam_m + 1e-9)

    return (len_ratio + beam_ratio) / 2.0
```

---

## Full fusion pipeline

```python
def full_fusion_pipeline(
        sat_passes: list,          # [{timestamp, detections: [{lat,lon,conf,bbox}]}]
        ais_history: dict,         # {mmsi: [{lat,lon,sog,cog,timestamp,vessel_name,...}]}
        gsd_m: float = 3.0,
        lstm_model=None,
) -> list:
    """
    End-to-end: multiple satellite passes + continuous AIS history → fused vessel list.

    sat_passes: sorted ascending by timestamp
    ais_history: keyed by MMSI string
    """
    manager = TrackManager()
    all_results = []

    for pass_data in sorted(sat_passes, key=lambda p: p["timestamp"]):
        t_img = pass_data["timestamp"]
        detections = pass_data["detections"]

        # Step A: update satellite tracks
        manager.process_pass(detections, t_img)

        # Add track_id to detection dicts (manager assigns in-place implicitly;
        # in practice, pair detections to tracks via manager.tracks after process_pass)

        # Step B: propagate all AIS vessels to image time
        ais_propagated = []
        for mmsi, records in ais_history.items():
            prop = propagate_ais_to_image_time(
                records, t_img, lstm_model=lstm_model)
            if prop is not None:
                # Only include vessels that could plausibly be in this scene
                # (crude bounding box check omitted here for brevity)
                prop["mmsi"] = mmsi
                meta = records[-1] if records else {}
                prop["vessel_name"] = meta.get("vessel_name", "")
                prop["ship_type"]   = meta.get("ship_type", "")
                ais_propagated.append(prop)

        # Step C: spatial fusion
        fusion_results = fuse_detections_with_ais(
            detections, ais_propagated)

        for r in fusion_results:
            r["pass_timestamp"] = t_img
        all_results.extend(fusion_results)

    return all_results
```

---

## AIS data sources

| Source | Coverage | Cost | Format |
|--------|----------|------|--------|
| [Global Fishing Watch](https://globalfishingwatch.org/data-download/datasets/public-ais-messages) | Global, ~daily batch | Free (research) | CSV / BigQuery |
| [AISHub](https://www.aishub.net/) | Global real-time | Free (share back) | TCP/UDP NMEA |
| [Spire Maritime](https://spire.com/maritime/) | Satellite AIS, global | Commercial API | JSON REST |
| [MarineTraffic API](https://www.marinetraffic.com/en/ais-api-services) | Global | Pay-per-call | JSON REST |
| [NOAA AIS archive](https://marinecadastre.gov/ais/) | US coastal waters | Free | CSV |

For testing in Kaggle, use NOAA AIS CSV archives (US coastal waters, daily files, free download).

---

## Implementation notes for Claude Code

1. **Coordinate system:** All internal state is in metres relative to a `ref_lat, ref_lon` (scene centre). Convert to/from lat/lon only at I/O boundaries. For scenes > 500 km wide, switch to UTM via `pyproj`.

2. **Kalman process noise tuning:**
   - `process_noise_m = 500` is appropriate for a 24-h gap and open-ocean vessels
   - For port/coastal areas (slower, more manoeuvring), use `process_noise_m = 200`
   - Reduce `max_dist_m` gate for shorter revisit intervals (e.g., 5000 m for 1-h gap)

3. **AIS time window:** Fuse all AIS messages within ±30 min of image capture. The data fusion step synthesizes satellite and AIS data by aligning the satellite image time with AIS data from 30 minutes before and after image capture.

4. **Dead reckoning accuracy:** Uncertainty grows as `σ ≈ speed × dt × sin(heading_error)`. At 10 kn and 1-h gap with 5° heading error, uncertainty is ~900 m — still matchable with a 3σ gate.

5. **Dark vessel threshold:** If `match_dist_m > sigma * 5` for all AIS vessels, label as dark. Tune conservatively (high threshold = fewer false dark labels).

6. **Kaggle-compatible AIS test data:**
   ```python
   # Download NOAA AIS for testing (US Gulf/East Coast)
   import urllib.request
   url = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/AIS_2023_01_01.zip"
   # urllib.request.urlretrieve(url, "/kaggle/working/ais_sample.zip")
   # Columns: MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading, VesselName, IMO, ...
   ```

7. **Dependencies (add to first Kaggle cell):**
   ```
   !pip install -q scipy torch pyproj
   ```

8. **Key references:**
   - Galdelli et al. (2021) — AIS + SAR integration with blackout handling. PMC8070621
   - Dead reckoning + image fusion: Lu et al. (2023). arXiv 2312.05270
   - CNN-LSTM track association: PMC10386167
   - YOLO + AIS fusion for inland waterways: arXiv 2510.11449 (2025)
   - Uncertainty propagation window: Fruct vol.34 dark-activity paper

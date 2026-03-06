"""
How to run:
sudo mkdir -p /tmp/csi_live   #Creates directory to store .pcaps temporarily
sudo tcpdump -i wlan0 dst port 5500 -vv -U -G 1 -w "/tmp/csi_live/csi_%Y%m%d_%H%M%S.pcap" -#Creates a pcap file every second

Might be able to read a stream from csikit instead of repeatedly creating .pcap files - not sure if possible


"""

import os
import time
import glob
import numpy as np
from datetime import datetime, timezone
from typing import List, Tuple, Optional
import traceback

from CSIKit.reader import get_reader
from CSIKit.util import csitools
from CSIKit.filters.statistical import running_mean

import joblib




# ----------------------------
# CONFIG
# ----------------------------
PCAP_DIR = "/tmp/csi_live"

# Put your latest model here
MODEL_PATH = "fall_detection_svm_pca79_2026-02-26_18-32-06.joblib"

SUBCARRIERS_TO_REMOVE = [1,2,3,4,5,6,7,8,9,10,245,246,247,248,249,250,251,252,253,254,255]

WIN_S = 2.0
HOP_S = 0.5
BUFFER_SECONDS = 10.0

# Alert behavior
COOLDOWN_SECONDS = 2.0

# If you want thresholding with decision_function:
USE_DECISION_THRESHOLD = True
DECISION_THRESHOLD = 0.0   # 0.0 is the natural SVM boundary; tune upward for fewer false positives


# ----------------------------
# WINDOWING
# ----------------------------
def make_time_windows(t: np.ndarray, win_s=2.0, hop_s=0.5) -> List[Tuple[int, int]]:
    """
    csi_amp: (n_frames, n_subcarriers) or similar
    t:       (n_frames,) timestamps in seconds (monotonic)
    returns: list of (start_idx, end_idx) frame index ranges
    """
    windows = []
    if t.size == 0:
        return windows

    start_t = float(t[0])
    end_t = float(t[-1])

    cur = start_t
    while cur + win_s <= end_t:
        idx = np.where((t >= cur) & (t < cur + win_s))[0]
        if len(idx) > 0:
            windows.append((int(idx[0]), int(idx[-1]) + 1))
        cur += hop_s
    return windows

# ----------------------------
# FEATURE EXTRACTION (same as training)
# ----------------------------
def compute_features_for_windows(filtered_csi: np.ndarray, wins: List[Tuple[int,int]]) -> np.ndarray:
    features = []

    for start, end in wins:
        Xw = filtered_csi[start:end, :]  # (frames, subcarriers)

        mean_sc = np.nanmean(Xw, axis=0)
        std_sc = np.nanstd(Xw, axis=0)

        norm_std_sc = std_sc / (mean_sc + 1e-8)

        offset_sc = np.nanpercentile(Xw, 95, axis=0)

        median_sc = np.nanmedian(Xw, axis=0)
        mad_sc = np.nanmedian(np.abs(Xw - median_sc), axis=0)

        q75_sc = np.nanpercentile(Xw, 75, axis=0)
        q25_sc = np.nanpercentile(Xw, 25, axis=0)
        iqr_sc = q75_sc - q25_sc

        entropy_sc = []
        for sc in range(Xw.shape[1]):
            col = Xw[:, sc]
            col = col[np.isfinite(col)]
            if col.size < 2:
                entropy_sc.append(0.0)
                continue
            hist, _ = np.histogram(col, bins=20, density=True)
            hist = hist[hist > 0]
            entropy_sc.append(-np.sum(hist * np.log(hist)))

        
        feature_vector = np.concatenate([
            norm_std_sc,
            offset_sc,
            mad_sc,
            iqr_sc,
            np.array(entropy_sc, dtype=np.float64)
        ])
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

        features.append(feature_vector)

    return np.asarray(features, dtype=np.float32)


# ----------------------------
# READ + CLEAN PCAP CHUNK
# ----------------------------
def read_chunk(pcap_path: str, subcarriers_to_remove: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    my_reader = get_reader(pcap_path)
    csi_data = my_reader.read_file(pcap_path, scaled=True)
    csi_matrix, _, _ = csitools.get_CSI(csi_data, metric="amplitude")

    csi_matrix = np.asarray(csi_matrix)
    csi_matrix = np.squeeze(csi_matrix)
    if csi_matrix.ndim != 2:
        raise ValueError(f"Unexpected CSI shape after squeeze: {csi_matrix.shape}")

    # Remove subcarriers
    csi_matrix = np.delete(csi_matrix, subcarriers_to_remove, axis=1)

    # Clean non-finite
    csi_matrix = csi_matrix.astype(np.float64)
    csi_matrix[~np.isfinite(csi_matrix)] = np.nan

    # Timestamps
    t = np.asarray(getattr(csi_data, "timestamps", None))
    if t is None:
        raise AttributeError("Couldn't find timestamps on csi_data; check CSIData fields.")
    t = np.asarray(t).reshape(-1)

    # Remove negative timestamps and corresponding rows (same as your code)
    mask = (0 - t) < 0
    t = t[mask]
    csi_matrix = csi_matrix[mask, :]

    # Running mean per subcarrier
    filtered_csi = csi_matrix.copy()
    """for sc in range(filtered_csi.shape[1]):
        ts = filtered_csi[:, sc].astype(np.float64)
        ts = running_mean(ts, 5)
        filtered_csi[:, sc] = ts"""

    return t.astype(np.float64), filtered_csi.astype(np.float64)


# ----------------------------
# LIVE LOOP
# ----------------------------
def live_loop():
    clf = joblib.load(MODEL_PATH)
    print("Loaded model pipeline:", MODEL_PATH)
    print("Watching for new PCAP chunks in:", PCAP_DIR)

    seen = set()

    # Rolling buffers
    t_buf = np.array([], dtype=np.float64)
    csi_buf = np.empty((0, 0), dtype=np.float64)

    last_window_end_time: Optional[float] = None
    last_alert_time: float = 0.0

    while True:
        pcaps = sorted(glob.glob(os.path.join(PCAP_DIR, "*.pcap")))
        new_files = [p for p in pcaps if p not in seen]

        if not new_files:
            time.sleep(0.1)
            continue

        for pcap_path in new_files:
            seen.add(pcap_path)
            # 1) Skip tiny pcaps (often "no packets captured this second")
            MIN_BYTES = 1024  # tune if needed
            try:
                if os.path.getsize(pcap_path) < MIN_BYTES:
                    continue
            except OSError:
                continue

            # 2) Ensure file is "stable" (size not changing) before reading
            def file_is_stable(path, checks=3, delay=0.05):
                try:
                    last = os.path.getsize(path)
                    for _ in range(checks):
                        time.sleep(delay)
                        cur = os.path.getsize(path)
                        if cur != last:
                            last = cur
                            continue
                    return True
                except OSError:
                    return False

            if not file_is_stable(pcap_path):
                continue

            # avoid reading file while it's still being written
            if time.time() - os.path.getmtime(pcap_path) < 0.2:
                continue

            try:
                t_chunk, csi_chunk = read_chunk(pcap_path, SUBCARRIERS_TO_REMOVE)
                if t_chunk.size == 0:
                    continue

                # init buffer shape
                if csi_buf.size == 0:
                    csi_buf = csi_chunk
                    t_buf = t_chunk
                else:
                    csi_buf = np.vstack([csi_buf, csi_chunk])
                    t_buf = np.concatenate([t_buf, t_chunk])

                # keep last BUFFER_SECONDS
                newest_t = float(t_buf[-1])
                keep_mask = t_buf >= (newest_t - BUFFER_SECONDS)
                t_buf = t_buf[keep_mask]
                csi_buf = csi_buf[keep_mask, :]

                wins = make_time_windows(t_buf, win_s=WIN_S, hop_s=HOP_S)
                if not wins:
                    continue

                # only infer brand-new windows
                candidate = []
                for (s, e) in wins:
                    w_end = float(t_buf[e - 1])
                    if last_window_end_time is None or w_end > last_window_end_time + 1e-6:
                        candidate.append((s, e, w_end))

                if not candidate:
                    continue

                wins_se = [(s, e) for (s, e, _) in candidate]
                X = compute_features_for_windows(csi_buf, wins_se)

                # Predict
                if hasattr(clf, "decision_function"):
                    scores = clf.decision_function(X)  # shape (n_windows,)
                    yhat = (scores >= DECISION_THRESHOLD).astype(int)

                    # Convert SVM score to pseudo-probability using logistic function
                    probs = 1 / (1 + np.exp(-scores))

                else:
                    yhat = clf.predict(X)
                    probs = yhat.astype(float)  # fallback: 0 or 1
                    scores = None

                print("Processing Chunks")
                for idx, ((s, e, w_end), pred) in enumerate(zip(candidate, yhat)):
                    prob = probs[idx]
                    ts = datetime.fromtimestamp(w_end, tz=timezone.utc)

                    #print(f"Window ending {ts.isoformat()} → fall_prob={prob:.3f} score={scores[idx] if scores is not None else 'NA'}")
                    last_window_end_time = w_end

                    if pred == 1:
                        now = time.time()
                        if now - last_alert_time >= COOLDOWN_SECONDS:
                            ts = datetime.fromtimestamp(w_end, tz=timezone.utc)
                            if scores is not None:
                                print(f"🚨 FALL DETECTED @ {ts.isoformat()} | score={scores[idx]:.3f}")
                            else:
                                print(f"🚨 FALL DETECTED @ {ts.isoformat()}")
                            last_alert_time = now

            except Exception as ex:
                print(f"Error processing {pcap_path}: {ex}")
                traceback.print_exc()

        # optional cleanup to avoid disk filling
        pcaps = sorted(glob.glob(os.path.join(PCAP_DIR, "*.pcap")))
        if len(pcaps) > 300:
            for old in pcaps[:-300]:
                try:
                    os.remove(old)
                    seen.discard(old)
                except:
                    pass


if __name__ == "__main__":
    live_loop()

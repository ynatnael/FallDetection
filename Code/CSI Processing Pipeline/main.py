import numpy as np
from CSIKit.reader import get_reader
from CSIKit.util import csitools
from datetime import datetime, timezone
from CSIKit.filters.statistical import running_mean
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
import os
from typing import *


from watch_data_extractor import get_unix_watch_falls

#This script takes a directory and opens all the .pcap files, somewhat cleans them and then creates windows from that data.
#Then it calculates features for each subcarrier, and also labels each windows as fall/no fall using falls.csv(watch)
#Then outputs the x features and y labels ready to train another model

#Path to directory containing the .pcap files
path = r"/Users/natnaeltekeste/Desktop/Final Year Project/Data/newpcap"
subcarriers_to_remove = [1,2,3,4,5,6,7,8,9,10,245,246,247,248,249,250,251,252,253,254,255]

def load_fall_stamps(directory: str) -> List[float]:
    all_falls: List[float] = []
    for filename in os.listdir(directory):
        if filename.endswith(".csv"):
            file_path = os.path.join(directory, filename)
            all_falls.extend(get_unix_watch_falls(file_path))
    return sorted(all_falls)

fallstamps_dir = "/Users/natnaeltekeste/Desktop/Final Year Project/Data/fallCSVs"
fallstamps = load_fall_stamps(fallstamps_dir)
print(f"Loaded {len(fallstamps)} fall timestamps from {fallstamps_dir}")


def make_time_windows(t: List[float], win_s=2.0, hop_s=0.5):
    """
    csi_amp: (n_frames, n_subcarriers) or similar
    t:       (n_frames,) timestamps in seconds (monotonic)
    returns: list of (start_idx, end_idx) frame index ranges
    """
    windows = []
    start_t: float = t[0]
    end_t: float = t[-1]

    cur = start_t
    while cur + win_s <= end_t:
        idx = np.where((t >= cur) & (t < cur + win_s))[0]
        if len(idx) > 0:
            windows.append((idx[0], idx[-1] + 1))
        cur += hop_s
    return windows


#Process file
def process_file(path: str,subcarriers_to_remove: List[int],fallstamps):
    def drop_post_fall_windows(
            wins,
            t,
            y,
            ignore_s: float = 10.0,
            ignore_n_windows: Optional[int] = None,
    ):
        """
        Drops windows for ignore_s seconds after the end of the last fall-window
        in each consecutive run of fall windows.

        If ignore_n_windows is provided, it overrides ignore_s.
        """
        n = len(wins)
        if n == 0:
            return wins, y

        # Precompute window start/end times
        w_start = np.array([t[s] for (s, e) in wins], dtype=float)
        w_end = np.array([t[e - 1] for (s, e) in wins], dtype=float)

        # Convert seconds -> number of windows to drop (approx via start times),
        # unless user explicitly provided ignore_n_windows.
        # We'll implement time-based precisely (preferred), but keep this for convenience.
        keep = np.ones(n, dtype=bool)

        i = 0
        while i < n:
            if y[i] != 1:
                i += 1
                continue

            # We are at the start of a fall run; find the end of this consecutive run
            j = i
            while j + 1 < n and y[j + 1] == 1:
                j += 1

            # j is the last fall window in the run
            if ignore_n_windows is not None:
                drop_until_idx = min(n, j + 1 + ignore_n_windows)
                keep[j + 1: drop_until_idx] = False
            else:
                ignore_until_time = w_end[j] + float(ignore_s)
                # Drop windows whose start time is in (end_of_last_fall, end_of_last_fall + ignore_s]
                post = (w_start > w_end[j]) & (w_start <= ignore_until_time)
                keep[post] = False

            i = j + 1

        wins_kept = [w for k, w in zip(keep, wins) if k]
        y_kept = [lbl for k, lbl in zip(keep, y) if k]
        return wins_kept, y_kept


    my_reader = get_reader(path)
    csi_data = my_reader.read_file(path, scaled=True)
    csi_matrix, no_frames, no_subcarriers = csitools.get_CSI(csi_data, metric="amplitude")

    #Remove subcarriers along axis 1 (the subcarrier axis)
    csi_matrix = np.delete(csi_matrix, subcarriers_to_remove, axis=1)
    # Update the no_subcarriers variable to reflect the new shape (optional, but good for tracking)
    no_subcarriers = csi_matrix.shape[1]

    # Ensure CSI is 2D: (frames, subcarriers)
    csi_matrix = np.asarray(csi_matrix)
    csi_matrix = np.squeeze(csi_matrix)
    if csi_matrix.ndim != 2:
        raise ValueError(f"Unexpected CSI shape after squeeze: {csi_matrix.shape}")

    # remove non-finite CSI values (nan/inf) and turn inf/-inf into nan
    csi_matrix = np.asarray(csi_matrix, dtype=np.float64)
    csi_matrix[~np.isfinite(csi_matrix)] = np.nan

    #Extract Timestamps - maybe another function
    t = np.asarray(getattr(csi_data, "timestamps", None))
    if t is None:
        raise AttributeError("Couldn't find timestamps on csi_data; check CSIData fields.")

    t = np.asarray(t).reshape(-1)

    # Removing negative timestamps and corresponding csi rows
    mask = 0 - t < 0
    t = t[mask]
    csi_matrix = csi_matrix[mask, :]

    # Remove noise (running mean) — now guaranteed 1D per subcarrier
    filtered_csi = csi_matrix.copy()
    for sc in range(no_subcarriers):
        timeseries = filtered_csi[:, sc]  # shape (frames,)
        timeseries = timeseries.astype(np.float64)  # ensure numeric
        timeseries = running_mean(timeseries, 5)  # ok now
        filtered_csi[:, sc] = timeseries

    wins = make_time_windows( t, win_s=2.0, hop_s=0.5)



    y = []  # labels: 1 = fall, 0 = no fall

    tol = 0.5

    for i, (start, end) in enumerate(wins):
        start_time = t[start]
        end_time = t[end - 1]  # inclusive

        # label as fall if any fall_stamp is within ±tol seconds of the window
        # i.e. fall_stamp ∈ [start_time - tol, end_time + tol]
        left = bisect_left(fallstamps, start_time - tol)
        right = bisect_right(fallstamps, end_time + tol)

        has_fall = left < right
        y.append(1 if has_fall else 0)

        print(
            f"Window {i}: {datetime.fromtimestamp(start_time, tz=timezone.utc)} "
            f"→ {datetime.fromtimestamp(end_time, tz=timezone.utc)} "
            f"label={'FALL' if has_fall else 'NO FALL'}"
        )

    # ---- Drop "standing back up" windows after each fall cluster
    wins, y = drop_post_fall_windows(
        wins, t, y,
        ignore_s=10.0,  # <-- change to whatever seconds you want
        ignore_n_windows=None,  # or set e.g. 20 and then ignore_s is ignored
    )

    # Calculate stats for each window
    features = []

    for start, end in wins:
        Xw = filtered_csi[start:end, :]  # (frames, subcarriers)

        mean_sc = np.mean(Xw, axis=0)
        std_sc = np.std(Xw, axis=0)
        norm_std_sc = std_sc / (mean_sc + 1e-8)

        offset_sc = np.percentile(Xw, 95, axis=0)

        median_sc = np.median(Xw, axis=0)
        mad_sc = np.median(np.abs(Xw - median_sc), axis=0)

        q75_sc = np.percentile(Xw, 75, axis=0)
        q25_sc = np.percentile(Xw, 25, axis=0)
        iqr_sc = q75_sc - q25_sc

        entropy_sc = []
        for sc in range(Xw.shape[1]):
            col = Xw[:, sc]
            col = col[np.isfinite(col)]          # drop nan/inf so histogram has a real range

            if col.size < 2:                     # not enough data to build a meaningful histogram
                entropy_sc.append(0.0)           # pick a safe default
                continue

            hist, _ = np.histogram(col, bins=20, density=True)
            hist = hist[hist > 0]
            entropy_sc.append(-np.sum(hist * np.log(hist)))

        feature_vector = np.concatenate([
            norm_std_sc,
            offset_sc,
            mad_sc,
            iqr_sc,
            entropy_sc
        ])

        features.append(feature_vector)

    X_features = np.array(features)
    print("Feature matrix shape:", X_features.shape)
    print(y)

    #-----
    return X_features,y


#Versioning outputs
OUTPUT_DIR = "/Users/natnaeltekeste/Desktop/Final Year Project/Data/Model Inputs/per_pcap"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------
# Process each PCAP -> save one NPZ per file
# ----------------------------


for file in os.listdir(path):
    filename = os.fsdecode(file)
    if not filename.endswith(".pcap"):
        print(f"Skipped non-pcap: {filename}")
        continue

    pcap_path = os.path.join(path, filename)
    stem, _ = os.path.splitext(filename)

    # Output filename: one npz per pcap
    out_name = f"csi_features_labels__{stem}.npz"
    out_path = os.path.join(OUTPUT_DIR, out_name)

    # Skip if already processed
    if os.path.exists(out_path):
        print(f"Already processed, skipping: {filename}")
        continue

    print(f"Processing: {filename}")
    try:
        X_features, y = process_file(pcap_path, subcarriers_to_remove,fallstamps)

        X_features = np.asarray(X_features, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        # meta: (pcap_filename, window_index)
        meta = np.array([(filename, i) for i in range(len(y))], dtype=object)

        np.savez_compressed(
            out_path,
            X=X_features,
            y=y,
            meta=meta
        )
        print(f"Saved: {out_path} | X={X_features.shape} y={y.shape}")

    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")
        continue









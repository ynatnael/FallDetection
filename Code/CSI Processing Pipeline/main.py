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
path = r"/Users/natnaeltekeste/Desktop/Final Year Project/Data/pcapfiles/NEW"
subcarriers_to_remove = [1,2,3,4,5,6,7,8,9,10,245,246,247,248,249,250,251,252,253,254,255]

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
def process_file(path: str,subcarriers_to_remove: List[int]):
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

    # Get falls from watch and create empty label array
    fall_stamps = sorted(get_unix_watch_falls("/Users/natnaeltekeste/Desktop/Final Year Project/Data/falls.csv"))
    y = []  # labels: 1 = fall, 0 = no fall

    tol = 0.5

    for i, (start, end) in enumerate(wins):
        start_time = t[start]
        end_time = t[end - 1]  # inclusive

        # label as fall if any fall_stamp is within ±tol seconds of the window
        # i.e. fall_stamp ∈ [start_time - tol, end_time + tol]
        left = bisect_left(fall_stamps, start_time - tol)
        right = bisect_right(fall_stamps, end_time + tol)

        has_fall = left < right
        y.append(1 if has_fall else 0)

        print(
            f"Window {i}: {datetime.fromtimestamp(start_time, tz=timezone.utc)} "
            f"→ {datetime.fromtimestamp(end_time, tz=timezone.utc)} "
            f"label={'FALL' if has_fall else 'NO FALL'}"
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




X_all = []
y_all = []
meta  = []   # optional: keep track of which file each window came from


#Read each file in the above directory and process features and labels
for file in os.listdir(path):
    filename = os.fsdecode(file)
    if filename.endswith(".pcap") :
        #print(os.path.join(path, filename))
        print(filename)
        x,y = process_file(os.path.join(path, filename),subcarriers_to_remove)

        X_all.append(x)
        y_all.append(y)
        meta.extend([(path, i) for i in range(len(y))])  # (filename, window_index)

    else:
        print(f"The following file is not in the .pcap format so has been skipped: {filename}")
        continue

X_all = np.vstack(X_all) if X_all else np.empty((0, 1175))
y_all = np.concatenate(y_all) if y_all else np.empty((0,), dtype=np.int64)
print("X_all:", X_all.shape)  # (total_windows, 1175)
print("y_all:", y_all.shape)  # (total_windows,)

X_all = np.asarray(X_all, dtype=np.float32)
y_all = np.asarray(y_all, dtype=np.int64)

#Versioning outputs
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

base_path = "/Users/natnaeltekeste/Desktop/Final Year Project/Data/Model Inputs"
base_filename = "csi_features_labels"

filename = f"{base_filename}_{timestamp}.npz"
full_path = os.path.join(base_path, filename)

np.savez_compressed(
    full_path,
    X=X_all,
    y=y_all,
    meta=np.array(meta, dtype=object)  # optional
)


import os
import time
import numpy as np
from CSIKit.reader import get_reader
from CSIKit.util import csitools
from CSIKit.filters.statistical import running_mean
from typing import *
import joblib



model_path= "/Users/natnaeltekeste/Desktop/Final Year Project/Data/Model Files/fall_detection_svm_pca92_2026-02-28_19-19-47.joblib"
subcarriers_to_remove = [1,2,3,4,5,6,7,8,9,10,245,246,247,248,249,250,251,252,253,254,255]
file_path = ("/Users/natnaeltekeste/Desktop/Final Year Project/Data/testpcaps/testfall2.pcap")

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

    return X_features




try:
    clf = joblib.load(model_path)
    print(f"Model {model_path} loaded successfully")
except Exception as e:
    print(e)



sampleFeatures = process_file(file_path,subcarriers_to_remove)
probs = clf.predict_proba(sampleFeatures)[:, 1]

threshold = 0.25 #default 0
scores = clf.decision_function(sampleFeatures)
predictions = (scores >= threshold).astype(int)

print("Max fall prob(not true probability):", probs.max())
print("Prediction:", predictions)


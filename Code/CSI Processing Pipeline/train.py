import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

import os
from glob import glob
import joblib
from datetime import datetime
from skops.io import dump

# ----------------------------
# CONFIG
# ----------------------------
input_path = "/Users/natnaeltekeste/Desktop/Final Year Project/Data/Model Inputs/per_pcap"
model_dir = "/Users/natnaeltekeste/Desktop/Final Year Project/Data/Model Files"
os.makedirs(model_dir, exist_ok=True)

CV_FOLDS = 5
RANDOM_STATE = 42

# PCA search bounds
# Lower bound: must be >= 1
# Upper bound: cannot exceed min(n_samples - 1, n_features)
PCA_MIN = 10              # you can set 1, but 10 avoids silly tiny PCA
PCA_MAX_CAP = 100         # optional cap to avoid huge PCA on a small dataset
LOCAL_SWEEP_RADIUS = 4    # after search, test +/- this many around best

# SVM params
SVM_KWARGS = dict(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    class_weight="balanced",
    probability=True
)

# ----------------------------
# Load latest features file
# ----------------------------

def load_many_npz(npz_paths):
    X_list = []
    y_list = []
    meta_list = []

    for p in sorted(npz_paths):
        try:
            d = np.load(p, allow_pickle=True)
            Xi = d["X"]
            yi = d["y"]

            # basic sanity
            if Xi.ndim != 2 or yi.ndim != 1:
                print(f"Skipping {p} (bad shapes X={Xi.shape}, y={yi.shape})")
                continue
            if Xi.shape[0] != yi.shape[0]:
                print(f"Skipping {p} (row mismatch X={Xi.shape[0]} y={yi.shape[0]})")
                continue
            if Xi.shape[0] == 0:
                print(f"Skipping {p} (empty)")
                continue

            X_list.append(np.asarray(Xi, dtype=np.float64))
            y_list.append(np.asarray(yi, dtype=np.int64))

            if "meta" in d.files:
                meta_list.append(d["meta"])
        except Exception as e:
            print(f"Skipping {p} (load error: {e})")

    if not X_list:
        raise FileNotFoundError("No usable .npz files were loaded.")

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    meta = np.concatenate(meta_list) if meta_list else None
    return X, y, meta

# ----------------------------
# Load ALL features files
# ----------------------------
# Example: if your per-pcap npzs are here:



files = glob(os.path.join(input_path, "*.npz"))
if not files:
    raise FileNotFoundError(f"No .npz files found in: {input_path}")

print(f"Found {len(files)} NPZ files. Loading and combining...")
X, y, meta = load_many_npz(files)

# Convert inf -> nan (important for imputer)
X[~np.isfinite(X)] = np.nan

print("Combined X shape:", X.shape)
print("Combined y shape:", y.shape)
print("NaNs in X:", np.isnan(X).sum())
print("Infs in X:", np.isinf(X).sum())


# Split for final evaluation only (CV uses full X,y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ----------------------------
# Helpers
# ----------------------------
def make_pipeline(n_components: int) -> Pipeline:
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
        ("svm", SVC(**SVM_KWARGS)),
    ]
    return Pipeline(steps)

def cv_score_for_n(n_components: int) -> float:
    clf = make_pipeline(n_components)
    scores = cross_val_score(clf, X, y, cv=CV_FOLDS, n_jobs=None)  # keep None for Pi compatibility
    mean_score = float(np.nanmean(scores))
    print(f"n={n_components:4d} | fold={np.round(scores, 4)} | mean={mean_score:.6f}")
    return mean_score

# ----------------------------
# Binary-search-style search for best n (discrete ternary hill-climb)
# ----------------------------
n_samples, n_features = X.shape
max_possible = min(n_samples - 1, n_features)
hi = min(max_possible, PCA_MAX_CAP)
lo = max(1, PCA_MIN)

if lo > hi:
    lo = 1
    hi = max_possible

print(f"Searching PCA n_components in [{lo}, {hi}] (max_possible={max_possible})")

# Cache scores to avoid recomputing same n
score_cache = {}

def get_score(n: int) -> float:
    if n not in score_cache:
        score_cache[n] = cv_score_for_n(n)
    return score_cache[n]

# Discrete ternary search (works well if score is roughly unimodal)
while hi - lo > 2:
    m1 = lo + (hi - lo) // 3
    m2 = hi - (hi - lo) // 3

    s1 = get_score(m1)
    s2 = get_score(m2)

    # If right point is better, best lies in [m1+1, hi]
    if s2 > s1:
        lo = m1 + 1
    else:
        hi = m2 - 1

# Evaluate remaining candidates in the narrowed range
candidates = list(range(lo, hi + 1))
best_n = None
best_score = -1.0

for n in candidates:
    s = get_score(n)
    if s > best_score:
        best_score = s
        best_n = n

# Local sweep around best_n to be safe
sweep_lo = max(1, best_n - LOCAL_SWEEP_RADIUS)
sweep_hi = min(max_possible, best_n + LOCAL_SWEEP_RADIUS)
print(f"Local sweep in [{sweep_lo}, {sweep_hi}] around best_n={best_n}")

for n in range(sweep_lo, sweep_hi + 1):
    s = get_score(n)
    if s > best_score:
        best_score = s
        best_n = n

print(f"\n✅ Best PCA n_components = {best_n} with mean CV accuracy = {best_score:.6f}\n")

# ----------------------------
# Train final model with best_n and evaluate on held-out test set
# ----------------------------
best_clf = make_pipeline(best_n)
best_clf.fit(X_train, y_train)

y_pred = best_clf.predict(X_test)
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=4))

# ----------------------------
# Save ONLY best model
# ----------------------------
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
base = f"fall_detection_svm_pca{best_n}_{timestamp}"

joblib_path = os.path.join(model_dir, base + ".joblib")
joblib.dump(best_clf, joblib_path)
print(f"Model saved to: {joblib_path}")


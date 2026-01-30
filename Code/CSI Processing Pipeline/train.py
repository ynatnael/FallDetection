import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

import os
from glob import glob
import joblib
from datetime import datetime

folder_path = "/Users/natnaeltekeste/Desktop/Final Year Project/Data/Model Inputs"

# Loads latest features file
files = glob(os.path.join(folder_path, "csi_features_labels_*.npz"))
if not files:
    raise FileNotFoundError("No saved CSI feature files found.")
latest_file = max(files, key=os.path.getmtime)

print(f"Loading latest file: {latest_file}")

data = np.load(latest_file, allow_pickle=True)
X = data["X"]
y = data["y"]


# Split (stratify keeps fall/no-fall ratio similar in train/test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Pipeline: scaling is essential for SVM
clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",          # good default
        C=1.0,
        gamma="scale",
        class_weight="balanced"  # helpful if falls are rare
    ))
])

# Train
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=4))

#save model
model_dir = "/Users/natnaeltekeste/Desktop/Final Year Project/Data/Model Files"
os.makedirs(model_dir, exist_ok=True)  # creates folder if it doesn't exist
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
model_filename = f"fall_detection_svm_{timestamp}.joblib"
model_path = os.path.join(model_dir, model_filename)

joblib.dump(clf, model_path)
print(f"Model saved to: {model_path}")


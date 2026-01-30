# WiFi CSI Fall Detection

This project uses **WiFi Channel State Information (CSI)** and
**smartwatch fall timestamps** to train a machine learning model that
detects human falls.

## Project Pipeline

1.  Extract CSI data from `.pcap` files\
2.  Clean and window the signal\
3.  Label each window as **fall / no-fall** using smartwatch data\
4.  Train an **SVM classifier** for fall detection



## Requirements

Install dependencies first:

``` bash
pip install -r requirements.txt
```

Main libraries used: - NumPy - SciPy - scikit-learn - CSIKit (for
reading CSI from pcap files) - pandas - matplotlib (optional, for
analysis/plots)

------------------------------------------------------------------------

## Data Needed

You need **two types of data**:

### 1. CSI `.pcap` Files

WiFi CSI captures stored as `.pcap` files in a folder.

Set the folder path inside **`main.py`**:

``` python
path = r"/path/to/your/pcap/files"
```

------------------------------------------------------------------------

### 2. Smartwatch Fall Data (`falls.csv`)

A CSV file containing timestamps of real fall events as recorded by an Apple Watch.
You can use the Swift app in Fall_logger to extract this CSV

**Format example:**

  timestamp
  ----------------------
  2024-01-01T12:34:56Z
  2024-01-02T09:12:10Z

Set its path in **`main.py`**:

``` python
get_unix_watch_falls("/path/to/falls.csv")
```

------------------------------------------------------------------------

## Step 1 --- Feature Extraction & Labeling

Run:

``` bash
python main.py
```

### What this script does

For each `.pcap` file:

1.  Reads CSI using CSIKit\
2.  Removes noisy subcarriers\
3.  Cleans invalid values (NaN/Inf)\
4.  Applies a running mean filter\
5.  Splits data into **time windows**
    -   Window size: **2 seconds**
    -   Hop size: **0.5 seconds**
6.  Labels each window:
    -   **1 = fall**
    -   **0 = no fall**
    -   A window is labeled as a fall if a watch timestamp occurs within
        ±0.5s of it

### Output

It saves a file like:

    csi_features_labels_YYYY-MM-DD_HH-MM-SS.npz

Containing: - `X` → Feature matrix - `y` → Labels (fall / no fall)

------------------------------------------------------------------------

## Step 2 --- Train the Fall Detection Model

Run:

``` bash
python train.py
```

### What this script does

1.  Loads the **latest** saved feature file\
2.  Splits data into:
    -   80% training
    -   20% testing
3.  Trains an **SVM classifier** with:
    -   RBF kernel\
    -   Feature scaling\
    -   Class balancing

### Evaluation Output

You'll see:

-   Confusion Matrix\
-   Precision / Recall / F1-score

### Model Output

The trained model is saved as:

    fall_detection_svm_YYYY-MM-DD_HH-MM-SS.joblib

You can later load it with:

``` python
import joblib
model = joblib.load("your_model_path.joblib")
```

------------------------------------------------------------------------

## End-to-End Workflow

``` bash
pip install -r requirements.txt
python main.py
python train.py
```

------------------------------------------------------------------------

## More Coming Soon

-   Try deep learning models (LSTM / CNN on CSI windows)
-   Real-time fall detection pipeline
-   Feature selection per subcarrier
-   Cross-room / cross-person generalization tests

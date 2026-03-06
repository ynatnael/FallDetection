import numpy as np
import matplotlib.pyplot as plt
from CSIKit.reader import get_reader
from CSIKit.util import csitools


def ask_list(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    if raw == "":
        raw = default
    return [int(x.strip()) for x in raw.split(",") if x.strip() != ""]


def ask_int(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return int(raw) if raw != "" else default


def ask_bool(prompt, default):
    raw = input(f"{prompt} (y/n) [{'y' if default else 'n'}]: ").strip().lower()
    if raw == "":
        return default
    return raw.startswith("y")


def main():
    print("=== CSI Subcarrier Amplitude Plotter ===\n")

    pcap_path = input("Enter path to .pcap file: ").strip().strip('"')

    subcarriers = ask_list("Subcarriers to plot (comma separated)", "25")
    rx_idx = ask_int("RX antenna index", 0)
    tx_idx = ask_int("TX antenna index", 0)
    scaled = ask_bool("Use scaled CSI?", True)

    print("\nReading CSI data...")
    reader = get_reader(pcap_path)
    csi_data = reader.read_file(pcap_path, scaled=scaled)

    csi_matrix, no_frames, no_subcarriers = csitools.get_CSI(csi_data, metric="amplitude")

    # Handle antenna selection safely
    csi_matrix = np.asarray(csi_matrix)
    if csi_matrix.ndim == 4:
        csi_matrix = csi_matrix[:, :, rx_idx, tx_idx]
    elif csi_matrix.ndim != 2:
        raise ValueError(f"Unexpected CSI shape: {csi_matrix.shape}")

    print(f"Frames: {csi_matrix.shape[0]}, Subcarriers: {csi_matrix.shape[1]}")

    # Validate subcarriers
    for sc in subcarriers:
        if sc < 0 or sc >= csi_matrix.shape[1]:
            raise IndexError(f"Subcarrier {sc} out of range (0–{csi_matrix.shape[1]-1})")

    # Time axis
    t = np.asarray(csi_data.timestamps, dtype=float)
    t_rel = t - t[0]

    print("Plotting...")
    plt.figure(figsize=(12, 6))
    for sc in subcarriers:
        plt.plot(t_rel, csi_matrix[:, sc], label=f"SC {sc}")

    plt.xlabel("Time (s, relative)")
    plt.ylabel("Amplitude")
    plt.title("CSI Subcarrier Amplitude Over Time")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

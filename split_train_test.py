import os
import shutil
from tqdm import tqdm
import random

def split_train_test_new(root_ns="./dataset/Raw_dataset/",
                         dst_wr="./dataset/XRF_dataset/",
                         train_ratio=0.8,
                         seed=42):
    """
    Splits dataset into training and testing sets.
    
    Args:
        root_ns (str): Path to raw dataset folder containing RFID, WiFi, mmWave subfolders.
        dst_wr (str): Path where the split dataset will be saved.
        train_ratio (float): Fraction of data to keep for training (e.g., 0.8 for 80%).
        seed (int): Random seed for reproducibility.
    """

    random.seed(seed)  # ensure reproducibility

    # Define train/test folders
    dst_train_rfid = os.path.join(dst_wr, "train_data", "RFID")
    dst_train_wifi = os.path.join(dst_wr, "train_data", "WiFi")
    dst_train_mmwave = os.path.join(dst_wr, "train_data", "mmWave")
    dst_test_rfid = os.path.join(dst_wr, "test_data", "RFID")
    dst_test_wifi = os.path.join(dst_wr, "test_data", "WiFi")
    dst_test_mmwave = os.path.join(dst_wr, "test_data", "mmWave")

    # Create folders if not exist
    for folder in [dst_train_rfid, dst_train_wifi, dst_train_mmwave,
                   dst_test_rfid, dst_test_wifi, dst_test_mmwave]:
        os.makedirs(folder, exist_ok=True)

    # Get all files in RFID folder (assuming same filenames exist in all modalities)
    all_files = [f for f in os.listdir(os.path.join(root_ns, "RFID")) if f.endswith(".npy")]
    random.shuffle(all_files)  # shuffle before splitting

    # Compute split index
    split_idx = int(len(all_files) * train_ratio)
    train_files = all_files[:split_idx]
    test_files = all_files[split_idx:]

    # Copy files to respective folders
    for file in tqdm(train_files, desc="Copying training files"):
        filename = file.split(".")[0]
        shutil.copy(os.path.join(root_ns, 'RFID', filename + ".npy"), os.path.join(dst_train_rfid, filename + ".npy"))
        shutil.copy(os.path.join(root_ns, 'WiFi', filename + ".npy"), os.path.join(dst_train_wifi, filename + ".npy"))
        shutil.copy(os.path.join(root_ns, "mmWave", filename + ".npy"), os.path.join(dst_train_mmwave, filename + ".npy"))

    for file in tqdm(test_files, desc="Copying testing files"):
        filename = file.split(".")[0]
        shutil.copy(os.path.join(root_ns, 'RFID', filename + ".npy"), os.path.join(dst_test_rfid, filename + ".npy"))
        shutil.copy(os.path.join(root_ns, 'WiFi', filename + ".npy"), os.path.join(dst_test_wifi, filename + ".npy"))
        shutil.copy(os.path.join(root_ns, "mmWave", filename + ".npy"), os.path.join(dst_test_mmwave, filename + ".npy"))

    print(f"Train files: {len(train_files)}, Test files: {len(test_files)}")
if __name__ == "__main__":
    split_train_test_new()
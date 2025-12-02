import pandas as pd
import os
import cv2
import pydicom
import shutil
import numpy as np
from pydicom.pixel_data_handlers.util import apply_voi_lut
from tqdm import tqdm

# ================= CONFIGURATION =================
CSV_TO_FOLDER_MAP = {
    "Foraminal stenosis": "Foraminal_stenosis",
    "Vertebral collapse": "Vertebral_collapse",
    "Spondylolysthesis": "Spondylolysthesis"
}

def convert_primary_lut(ds):
    """Method 1: Try applying standard VOI LUT."""
    try:
        data = apply_voi_lut(ds.pixel_array, ds)
        if hasattr(ds, 'PhotometricInterpretation') and ds.PhotometricInterpretation == "MONOCHROME1":
            data = np.amax(data) - data

        # Normalize
        data = data - np.min(data)
        data = data / np.max(data)
        data = (data * 255).astype(np.uint8)
        return data
    except Exception:
        return None

def convert_fallback_hist(ds):
    """Method 2: Fallback Histogram Equalization."""
    try:
        if hasattr(ds, 'BitsStored') and ds.BitsStored in (10, 12):
            ds.BitsStored = 16

        data = ds.pixel_array
        if data.max() != 0:
            scale = 255.0 / data.max()
            data = cv2.convertScaleAbs(data, alpha=scale)
        else:
            data = np.zeros_like(data).astype(np.uint8)

        if hasattr(ds, 'PhotometricInterpretation') and ds.PhotometricInterpretation == "MONOCHROME1":
            data = cv2.bitwise_not(data)

        return cv2.equalizeHist(data)
    except Exception:
        return None

def process_dicom(dicom_path):
    """Reads DICOM and tries both conversion methods."""
    try:
        ds = pydicom.dcmread(dicom_path, force=True)
        img = convert_primary_lut(ds)
        if img is None:
            img = convert_fallback_hist(ds)
        return img
    except Exception:
        return None

def create_dataset_crops():
    print("🚀 Starting Crop Pipeline...")

    # Output folder for ready-to-train images
    output_base = "dataset_crops"
    if os.path.exists(output_base): shutil.rmtree(output_base)

    success_count = 0
    error_count = 0

    # Process both CSV files
    # NOTE: Ensure your local file is actually named 'train(1).csv' 
    tasks = [("train(1).csv", "train"), ("test.csv", "test")]

    for csv_file, split_name in tasks:
        if not os.path.exists(csv_file):
            print(f"⚠️ Skipping {split_name} - CSV file '{csv_file}' not found in current directory.")
            continue

        print(f"\nProcessing {split_name} using {csv_file}...")
        df = pd.read_csv(csv_file)

        # Filter for our 3 target lesions
        df = df[df['lesion_type'].isin(CSV_TO_FOLDER_MAP.keys())]

        root_dicom_folder = os.path.join("dataset", split_name)

        # Iterate through annotations
        for _, row in tqdm(df.iterrows(), total=len(df)):
            image_id = row['image_id']
            lesion_type = row['lesion_type']
            
            if lesion_type not in CSV_TO_FOLDER_MAP: continue
            
            folder_name = CSV_TO_FOLDER_MAP[lesion_type]

            # Path to the downloaded DICOM
            dicom_path = os.path.join(root_dicom_folder, folder_name, f"{image_id}.dicom")

            if not os.path.exists(dicom_path):
                # Silent skip if file missing (common in partial datasets)
                continue

            # 1. Convert DICOM to Numpy Image
            img = process_dicom(dicom_path)
            if img is None:
                error_count += 1
                continue

            # 2. Crop
            h, w = img.shape[:2]
            x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])

            # Ensure coordinates are within image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 > x1 and y2 > y1:
                crop = img[y1:y2, x1:x2]

                # Resize for model 
                crop = cv2.resize(crop, (224, 224))

                # Save path
                save_dir = os.path.join(output_base, split_name, folder_name)
                os.makedirs(save_dir, exist_ok=True)

                # Use coordinates in filename to make it unique per lesion
                save_name = f"{image_id}_{x1}_{y1}.jpg"
                cv2.imwrite(os.path.join(save_dir, save_name), crop)
                success_count += 1
            else:
                error_count += 1

    print(f"\n✅ DONE! Generated {success_count} crops in folder '{output_base}'.")
    print(f"⚠️ Failures: {error_count}")

if __name__ == "__main__":
    create_dataset_crops()
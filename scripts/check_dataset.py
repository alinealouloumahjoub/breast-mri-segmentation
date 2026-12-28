# check_dataset.py
# Check that every image has a correct mask

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--patients", type=int, nargs="+")  # empty = all the patients
args = parser.parse_args()
data = Path(args.data)

errors = []
empty_masks = 0


# ===== 1. List the images and the masks =====
# we keep the names without .jpg or .png so we can compare them
def list_names(folder, extension):
    names = []
    for file in folder.glob("*" + extension):
        patient = int(file.stem.split("_")[1])
        if args.patients is None or patient in args.patients:
            names.append(file.stem)
    return sorted(names)


images = list_names(data / "images", ".jpg")
masks = list_names(data / "masks", ".png")

for name in masks:
    if name not in images:
        errors.append(f"{name}: mask without image")


# ===== 2. Read annotations.csv =====
table = pd.read_csv(data / "annotations.csv")
is_empty = {}
for i, row in table.iterrows():
    name = row["image_file"].replace(".jpg", "")
    if name in is_empty:
        errors.append(f"{name}: two times in annotations.csv")
    is_empty[name] = row["is_empty"]
    if args.patients is None or row["patient_id"] in args.patients:
        if name not in images:
            errors.append(f"{name}: in annotations.csv but there is no image")


# ===== 3. Check every image with its mask =====
for name in images:
    if name not in masks:
        errors.append(f"{name}: no mask")
        continue

    try:
        image = np.array(Image.open(data / "images" / (name + ".jpg")).convert("L"))
        mask = np.array(Image.open(data / "masks" / (name + ".png")))
    except OSError:
        errors.append(f"{name}: cannot open the file")
        continue

    if mask.shape != image.shape:
        errors.append(f"{name}: not the same size")

    # a mask has only 0 (background) and 255 (lesion)
    for value in np.unique(mask):
        if value not in [0, 255]:
            errors.append(f"{name}: wrong value {value}")

    empty = mask.sum() == 0
    if empty:
        empty_masks += 1

    if name not in is_empty:
        errors.append(f"{name}: not in annotations.csv")
    elif is_empty[name] != empty:
        errors.append(f"{name}: is_empty is wrong in annotations.csv")


# ===== 4. Show the result =====
print(f"Images: {len(images)}, masks: {len(masks)}, empty masks: {empty_masks}")
if len(errors) == 0:
    print("Everything is correct")
else:
    for error in errors[:30]:
        print("ERROR", error)
    print(f"{len(errors)} errors")

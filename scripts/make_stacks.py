# make_stacks.py
# Put all the slices of one patient in one file, so we can open it in 3D Slicer

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image


# ===== 1. Find the slices to annotate =====
# we only draw on the W2 series because the lesion is easy to see there
def get_slices(images_dir, patient):
    numbers = []
    for file in images_dir.glob(f"ACR5_{patient}_W2_*.jpg"):
        number = file.stem.split("_")[-1]
        numbers.append(int(number))
    numbers.sort()

    slices = []
    # patient 4: the first slice of W6 is not in the other series, so we add it
    if patient == 4:
        slices.append((6, 1))
    for number in numbers:
        slices.append((2, number))
    return slices


# ===== 2. Save the slices in one file =====
def make_stack(images_dir, output_dir, patient):
    slices = get_slices(images_dir, patient)
    if len(slices) == 0:
        print(f"No W2 images found for patient {patient}")
        return

    stack = []
    for series, number in slices:
        image = Image.open(images_dir / f"ACR5_{patient}_W{series}_{number}.jpg")
        stack.append(np.array(image.convert("L")))  # L = grayscale

    volume = sitk.GetImageFromArray(np.array(stack))
    output_file = output_dir / f"patient_{patient:02d}_W2.nrrd"
    sitk.WriteImage(volume, str(output_file))
    print(f"Patient {patient}: {len(slices)} slices saved in {output_file.name}")


# ===== 3. Run =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--patients", type=int, nargs="+", required=True)
    args = parser.parse_args()

    images_dir = Path(args.data) / "images"
    output_dir = Path(args.data) / "slicer_annotations"
    output_dir.mkdir(exist_ok=True)

    for patient in args.patients:
        make_stack(images_dir, output_dir, patient)

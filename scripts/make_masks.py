# make_masks.py
# Turn our 3D Slicer drawings into PNG masks and copy them on the 8 series

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image
from scipy import ndimage

from make_stacks import get_slices


# ===== 1. Find which drawing goes with an image =====
# normally slice 10 of W5 uses the drawing of slice 10 of W2
# but two series are shifted by one slice, we saw it when we checked the overlays
def get_source(patient, series, number):
    if patient == 4 and series == 6:
        if number == 1:
            return (6, 1)
        return (2, number - 1)
    if patient == 23 and series == 0:
        if number == 1:
            return (2, 1)
        return (2, number - 1)
    return (2, number)


# ===== 2. Read the drawing saved in 3D Slicer =====
def read_drawing(slicer_dir, patient, labels):
    drawing = sitk.ReadImage(str(slicer_dir / f"patient_{patient:02d}.seg.nrrd"))
    volume = sitk.ReadImage(str(slicer_dir / f"patient_{patient:02d}_W2.nrrd"))

    # Slicer gives a number to each segment, we look for the number of ours
    values = []
    for key in drawing.GetMetaDataKeys():
        if key.endswith("_Name"):
            name = drawing.GetMetaData(key)
            value = drawing.GetMetaData(key.replace("_Name", "_LabelValue"))
            if name in labels:
                values.append(int(value))
    if len(values) == 0:
        raise SystemExit(f"Patient {patient}: no segment named {labels}")

    # same size as the volume, nearest neighbor keeps the values 0, 1, 2
    drawing = sitk.Resample(drawing, volume, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    return np.isin(sitk.GetArrayFromImage(drawing), values)


# ===== 3. Draw the border of the mask in red =====
def make_overlay(image, mask):
    rgb = np.stack([image, image, image], axis=-1)
    bigger = ndimage.binary_dilation(mask)
    border = bigger & ~mask
    rgb[border] = [255, 0, 0]
    return rgb


# ===== 4. Make all the masks of one patient =====
def process_patient(data, patient, labels, annotator):
    drawing = read_drawing(data / "slicer_annotations", patient, labels)

    # masks[(2, 10)] is the mask we drew on slice 10 of W2
    masks = {}
    for i, source in enumerate(get_slices(data / "images", patient)):
        masks[source] = drawing[i]

    rows = []
    empty = 0
    for image_file in (data / "images").glob(f"ACR5_{patient}_W*_*.jpg"):
        # ACR5_3_W2_10 gives series 2 and number 10
        parts = image_file.stem.split("_")
        series = int(parts[2].replace("W", ""))
        number = int(parts[3])
        mask_name = image_file.stem + ".png"

        source = get_source(patient, series, number)
        mask = masks[source]
        if source == (series, number):
            origin = "drawn"
        else:
            origin = "copied"

        # if we made a better mask by hand for this image, we use it
        corrected_file = data / "masks_corrected" / mask_name
        if corrected_file.exists():
            mask = np.array(Image.open(corrected_file).convert("L")) > 0
            origin = "corrected"

        image = np.array(Image.open(image_file).convert("L"))
        if mask.shape != image.shape:
            raise SystemExit(f"{mask_name}: the mask and the image do not have the same size")

        # 255 = lesion, 0 = background
        mask_png = (mask * 255).astype(np.uint8)
        Image.fromarray(mask_png).save(data / "masks" / mask_name)
        Image.fromarray(make_overlay(image, mask)).save(data / "overlays" / mask_name)

        if mask.sum() == 0:
            empty += 1
        rows.append({
            "image_file": image_file.name,
            "mask_file": mask_name,
            "patient_id": patient,
            "series": f"W{series}",
            "slice": number,
            "annotator": annotator,
            "mask_origin": origin,
            "source_image": f"ACR5_{patient}_W{source[0]}_{source[1]}.jpg",
            "is_empty": int(mask.sum() == 0),
            "mask_pixels": int(mask.sum()),
            "width": image.shape[1],
            "height": image.shape[0],
        })

    table = pd.DataFrame(rows).sort_values(["series", "slice"])
    table.to_csv(data / "annotations_parts" / f"patient_{patient:02d}.csv", index=False)
    print(f"Patient {patient}: {len(rows)} masks, {empty} are empty")


# ===== 5. Run =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--patients", type=int, nargs="+", required=True)
    parser.add_argument("--annotator", required=True)
    # 1 = lesion, 2 = doute (the areas we are not sure about)
    parser.add_argument("--labels", type=int, nargs="+", default=[1])
    args = parser.parse_args()

    names = {1: "lesion", 2: "doute"}
    labels = [names[number] for number in args.labels]

    data = Path(args.data)
    for folder in ["masks", "overlays", "annotations_parts"]:
        (data / folder).mkdir(exist_ok=True)

    for patient in args.patients:
        process_patient(data, patient, labels, args.annotator)

    # put all the patients in one csv file
    tables = []
    for file in sorted((data / "annotations_parts").glob("patient_*.csv")):
        tables.append(pd.read_csv(file))
    all_rows = pd.concat(tables)
    all_rows.to_csv(data / "annotations.csv", index=False)
    print(f"annotations.csv: {len(all_rows)} rows")

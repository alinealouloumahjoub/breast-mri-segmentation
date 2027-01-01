# Second version of the app, with examples and a comparison with our masks
# Run it from the project folder: streamlit run app/app_v2.py

import io
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn

PROJECT = Path(__file__).parent.parent
MODEL_PATH = PROJECT / "checkpoints" / "unet.pt"
THRESHOLD = 0.5
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ===== 1. The model, the same as in notebook 02 =====
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, classes=1):
        super().__init__()
        self.down1 = Block(in_channels, 32)
        self.down2 = Block(32, 64)
        self.down3 = Block(64, 128)
        self.down4 = Block(128, 256)
        self.bottom = Block(256, 512)

        self.up4 = Block(512 + 256, 256)
        self.up3 = Block(256 + 128, 128)
        self.up2 = Block(128 + 64, 64)
        self.up1 = Block(64 + 32, 32)

        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.output = nn.Conv2d(32, classes, 1)

    def forward(self, x):
        # down
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.down4(self.pool(x3))
        x5 = self.bottom(self.pool(x4))

        # up, with the skip connections
        x = self.up4(torch.cat([self.upsample(x5), x4], dim=1))
        x = self.up3(torch.cat([self.upsample(x), x3], dim=1))
        x = self.up2(torch.cat([self.upsample(x), x2], dim=1))
        x = self.up1(torch.cat([self.upsample(x), x1], dim=1))
        return self.output(x)


# we load the model only one time, not at each click
@st.cache_resource
def load_model():
    model = UNet()
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


# ===== 2. Clean the image, the same steps as in notebook 01 =====
def clean_image(image):
    image = image.astype(np.float32)

    # erase the text written on the MRI
    image[299:, :] = 0
    if image.shape[1] == 226:
        image[283:294, 198:] = 0

    # fix the brightness
    low = np.percentile(image, 1)
    high = np.percentile(image, 99)
    image = np.clip((image - low) / (high - low + 1e-6), 0, 1)

    # add black borders to get 320 x 256
    result = np.zeros((320, 256), dtype=np.float32)
    result[:image.shape[0], :image.shape[1]] = image

    # the model learned on PNG files, so we use the same precision
    return np.round(result * 255) / 255


# ===== 3. Predict the mask =====
def predict_mask(image):
    clean = clean_image(image)
    x = np.stack([clean, clean, clean], axis=-1)
    x = (x - MEAN) / STD
    x = torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        probability = torch.sigmoid(load_model()(x))[0, 0].numpy()

    # remove the black borders to go back to the size of the original image
    height, width = image.shape
    return probability[:height, :width] >= THRESHOLD


def draw_overlay(image, mask, opacity):
    overlay = np.stack([image, image, image], axis=-1).astype(np.float32)
    overlay[mask] = (1 - opacity) * overlay[mask] + opacity * np.array([255, 0, 0])
    return overlay.astype(np.uint8)


# ===== 4. Compare with our mask =====
def find_dataset():
    # the folder has our group number in its name
    folders = sorted(PROJECT.glob("Groupe_*_ACR5"))
    return folders[0] if folders else None


def find_our_mask(name, image):
    dataset = find_dataset()
    if dataset is None:
        return None
    image_path = dataset / "images" / (Path(name).stem + ".jpg")
    mask_path = dataset / "masks" / (Path(name).stem + ".png")
    if not image_path.exists() or not mask_path.exists():
        return None

    # another image can have the same name, so we also check the pixels
    if not np.array_equal(np.array(Image.open(image_path).convert("L")), image):
        return None
    return np.array(Image.open(mask_path)) > 0


def get_dice(prediction, our_mask):
    total = prediction.sum() + our_mask.sum()
    if total == 0:
        return 1.0
    return 2 * (prediction & our_mask).sum() / total


def draw_comparison(image, prediction, our_mask):
    result = np.stack([image, image, image], axis=-1)
    result[prediction & our_mask] = [60, 170, 90]     # found
    result[our_mask & ~prediction] = [240, 180, 40]   # missed
    result[prediction & ~our_mask] = [220, 50, 50]    # false alarm
    return result


# ===== 5. The page =====
EXAMPLES = {
    "Good result (patient 19, test)": "ACR5_19_W5_9.jpg",
    "Difficult case (patient 25, test)": "ACR5_25_W2_7.jpg",
    "No lesion (patient 19, test)": "ACR5_19_W2_25.jpg",
    "False alarm (patient 25, test)": "ACR5_25_W2_18.jpg",
}

st.set_page_config(page_title="Breast MRI segmentation", page_icon="🩺", layout="wide")

if not MODEL_PATH.exists():
    st.error("The model file is missing. Put unet.pt in the checkpoints folder.")
    st.stop()

dataset = find_dataset()

with st.sidebar:
    st.header("Image")
    choices = ["Upload an image"]
    if dataset is not None:
        choices = ["Use an example", "Upload an image"]
    choice = st.radio("Image", choices, label_visibility="collapsed")

    file = None
    if choice == "Use an example":
        example = st.selectbox("Example", list(EXAMPLES))
        file = dataset / "images" / EXAMPLES[example]
        name = file.name
    else:
        file = st.file_uploader("Choose a breast MRI image", type=["jpg", "jpeg", "png"])
        name = file.name if file is not None else ""

    opacity = st.slider("Color of the mask", 0, 100, 40, format="%d%%") / 100

    st.divider()
    st.header("Model")
    st.markdown("""
U-Net, 7.9 million parameters

Trained on 5 patients, threshold 0.5

**Mean Dice on the test (2 patients)**
- all the images: 0.53
- images with a lesion: 0.58
- patient 19: 0.73
- patient 25: 0.28
""")
    st.divider()
    st.caption("Aline Aloulou Mahjoub, Amira Farrah and Mohammed Taher Ferchichi, École Polytechnique de Sousse, 2026/2027")

st.title("Breast MRI lesion segmentation")
st.write("The model looks at one MRI image and colors the pixels where it sees a lesion.")
st.warning("Academic project only. This app is not a medical device and must not be used for a diagnosis.")

if file is None:
    st.info("Choose an image on the left. Use an original image of the ACR5 dataset, for example ACR5_3_W2_11.jpg")
    st.stop()

try:
    image = np.array(Image.open(file).convert("L"))
except OSError:
    st.error("This file is not a valid image.")
    st.stop()

# the model only knows the images of our dataset
if image.shape not in [(311, 226), (311, 227)]:
    st.error(f"This image is {image.shape[1]} x {image.shape[0]} pixels. "
             "The model only works with the original ACR5 images (226 or 227 x 311).")
    st.stop()

with st.spinner("The model is looking for the lesion"):
    mask = predict_mask(image)

our_mask = find_our_mask(name, image)
mask_image = Image.fromarray((mask * 255).astype(np.uint8))
pixels = int(mask.sum())

# the numbers
first, second, third, fourth = st.columns(4)
first.metric("Prediction", "Area found" if pixels > 0 else "Nothing found", border=True)
second.metric("Size", f"{pixels:,} pixels", border=True)
third.metric("Part of the image", f"{100 * pixels / mask.size:.1f}%", border=True)
if our_mask is None:
    fourth.metric("Dice with our mask", "no mask", border=True)
else:
    fourth.metric("Dice with our mask", f"{get_dice(mask, our_mask):.2f}", border=True)

if pixels == 0:
    st.info("The model did not find a lesion on this image. This does not mean that there is no lesion.")

# the images
result_tab, comparison_tab = st.tabs(["Result", "Comparison with our mask"])

with result_tab:
    left, middle, right = st.columns(3)
    left.image(image, caption=f"Original image: {name}", width="stretch")
    middle.image(mask_image, caption="Predicted mask", width="stretch")
    right.image(draw_overlay(image, mask, opacity), caption="Mask on the image", width="stretch")

    buffer = io.BytesIO()
    mask_image.save(buffer, format="PNG")
    st.download_button("Download the mask", buffer.getvalue(),
                       file_name=Path(name).stem + "_mask.png", mime="image/png")

with comparison_tab:
    if our_mask is None:
        st.info("We do not have a mask for this image, so we cannot compare.")
    else:
        left, middle, right = st.columns(3)
        left.image((our_mask * 255).astype(np.uint8), caption="Our mask", width="stretch")
        middle.image(mask_image, caption="Predicted mask", width="stretch")
        right.image(draw_comparison(image, mask, our_mask), caption="Comparison", width="stretch")
        st.markdown(":green[**Green**]: lesion found. :orange[**Orange**]: lesion missed. "
                    ":red[**Red**]: false alarm")
        if not our_mask.any():
            st.write("Our mask is empty: there is no lesion on this slice.")
        st.caption("Our masks were drawn by students, not by a doctor")

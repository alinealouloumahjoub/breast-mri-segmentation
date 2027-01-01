# Small app to find the lesion on a breast MRI image
# Run it from the project folder: streamlit run app/app.py

import io
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn

MODEL_PATH = Path(__file__).parent.parent / "checkpoints" / "unet.pt"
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


def draw_overlay(image, mask):
    overlay = np.stack([image, image, image], axis=-1).astype(np.float32)
    overlay[mask] = 0.6 * overlay[mask] + 0.4 * np.array([255, 0, 0])
    return overlay.astype(np.uint8)


# ===== 4. The page =====
st.set_page_config(page_title="Breast MRI segmentation", layout="wide")
st.title("Breast MRI lesion segmentation")
st.warning("Academic project only. This app is not a medical device and must not be used for a diagnosis.")

if not MODEL_PATH.exists():
    st.error("The model file is missing. Put unet.pt in the checkpoints folder.")
    st.stop()

file = st.file_uploader("Choose a breast MRI image", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Use an original image of the ACR5 dataset, for example ACR5_3_W2_11.jpg")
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

mask_image = Image.fromarray((mask * 255).astype(np.uint8))

left, middle, right = st.columns(3)
left.image(image, caption="Original image", width="stretch")
middle.image(mask_image, caption="Predicted mask", width="stretch")
right.image(draw_overlay(image, mask), caption="Mask on the image", width="stretch")

pixels = int(mask.sum())
if pixels == 0:
    st.info("The model did not find a lesion on this image. This does not mean that there is no lesion.")
else:
    st.write(f"Predicted lesion: {pixels:,} pixels, {100 * pixels / mask.size:.1f}% of the image")

buffer = io.BytesIO()
mask_image.save(buffer, format="PNG")
st.download_button("Download the mask", buffer.getvalue(),
                   file_name=Path(file.name).stem + "_mask.png", mime="image/png")

st.caption("Model: U-Net trained on 5 patients. Threshold: 0.5")

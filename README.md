# Breast MRI lesion segmentation (ACR5)

Semester project in Computer Vision, École Polytechnique de Sousse, 2026/2027

Students: Aline Aloulou Mahjoub, Amira Farrah and Mohammed Taher Ferchichi

The model gets one breast MRI image and gives a mask: for each pixel, lesion or background

This is an academic project. It is not a medical device and it must not be used for a diagnosis

## Data

- 2,041 images, 9 patients, 8 series for each patient
- no mask was given, so we drew the lesions in 3D Slicer (257 slices) and copied the masks on the 8 series
- split by patient: train 1, 4, 5, 9, 23, validation 3, 24, test 19, 25

The images and the masks are private medical data, so they are not in this repository. The trained models are not here either

## Folders

| Folder | Content |
|---|---|
| `scripts/` | make the volumes for 3D Slicer, make the masks, check the dataset |
| `notebooks/` | exploration, cleaning, training, comparison |
| `app/` | Streamlit app |
| `experiments/` | scores of all the models |

| Notebook | What it does |
|---|---|
| `00_eda` | look at the data |
| `01_data_preprocessing` | clean the images, make the folder `cleaned` |
| `02_unet` | U-Net |
| `03_unetpp` | U-Net++ |
| `04_unet_resnet34` | U-Net with a ResNet34 encoder already trained on ImageNet |
| `05_comparison` | compare the 3 models, choose one, final test |
| `06_finetuning` | extra experiment: unfreeze ResNet34 step by step |
| `07_pretraining` | extra experiment: pretraining on a public breast MRI dataset |

## Install

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

1. Put the data in `Groupe_XX_ACR5/`, with the folders `images` and `slicer_annotations`
2. Make the masks. Example for patients 3 and 4

```
python scripts/make_masks.py --data Groupe_XX_ACR5 --patients 3 4 --annotator aline
```

For patient 9 we add `--labels 1 2`, because the second segment is also a lesion

3. Check the dataset

```
python scripts/check_dataset.py --data Groupe_XX_ACR5
```

4. Run the notebooks `00` and `01` on the PC
5. Run the notebooks `02`, `03`, `04` on Kaggle with a GPU, and put the models in `checkpoints/`
6. Run the notebook `05` on the PC
7. Start the app. It needs `checkpoints/unet.pt`

```
python -m streamlit run app/app.py
```

`app/app_v2.py` is a second version, with example images and a comparison with our masks. It uses the same model

## Results

Dice is between 0 and 1. We give it on all the images, and on the images with a lesion only

| Model | Validation, all | Validation, with lesion | Test, all | Test, with lesion |
|---|---|---|---|---|
| **U-Net (final model)** | 0.800 | 0.685 | 0.526 | 0.576 |
| U-Net++ | 0.784 | 0.616 | 0.518 | 0.587 |
| U-Net + ResNet34 | 0.769 | 0.587 | 0.548 | 0.372 |

We chose the U-Net on the validation, before the test

Extra experiments, validation only. We did not use the test for them, so we do not know their test score

| Model | Validation, all | Validation, with lesion |
|---|---|---|
| ResNet34, step by step | 0.825 | 0.654 |
| U-Net pretrained on I-SPY1 | 0.768 | 0.552 |

## Limits

- only 9 patients, and only 2 for the test
- the masks were drawn by students, not by a doctor
- we used the test two times: before and after we corrected the masks of patient 9
- one training for each model, so small differences can be luck
- the result is good on patient 19 (Dice 0.73 with lesion) and weak on patient 25 (0.28)

## Public dataset used in notebook 07

BreastDCEDL, Fridman et al., Scientific Data, 2026, https://doi.org/10.1038/s41597-026-06589-6, licence CC BY-NC 4.0

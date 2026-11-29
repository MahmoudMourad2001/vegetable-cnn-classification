# Vegetable Image Classification using CNN

A from-scratch Convolutional Neural Network (CNN) for classifying images into the 15 vegetable categories in the Kaggle Vegetable Image Dataset.

## Dataset

Download the **Vegetable Image Dataset** from Kaggle:

https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset

The extracted folder should contain:

```text
Vegetable Images/
├── train/
│   ├── Bean/
│   ├── Bitter Gourd/
│   └── ...
├── validation/
│   ├── Bean/
│   └── ...
└── test/
    ├── Bean/
    └── ...
```

On Kaggle, the expected root path is:

```text
/kaggle/input/vegetable-image-dataset/Vegetable Images/
```

The dataset images are **not included** in this repository. Add the Kaggle dataset as a Notebook input or download it locally. Do not commit the full image dataset to GitHub.

## Project notebook

Open `Vegetable_CNN_Assignment_Pythonic_MyWay.ipynb` in Kaggle, Jupyter, or VS Code.

The notebook includes:

1. Dataset path setup and folder exploration.
2. Image counts per class and a combined summary DataFrame.
3. Class distribution visualization.
4. ImageDataGenerator with training augmentation.
5. `flow_from_directory` training and validation generators.
6. A Sequential CNN with three convolutional blocks.
7. Training with EarlyStopping.
8. Training/validation evaluation and accuracy/loss curves.
9. Optional independent evaluation on the provided validation and test folders.

## CNN architecture

- Conv2D: 32 filters, 3×3, ReLU + MaxPooling2D
- Conv2D: 64 filters, 3×3, ReLU + MaxPooling2D
- Conv2D: 128 filters, 3×3, ReLU + MaxPooling2D
- Flatten
- Dense: 512 neurons, ReLU
- Dropout: 0.5
- Output: 15 neurons, Softmax

## Run locally

```bash
python -m venv .venv
```

Activate the virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Place the extracted `Vegetable Images` folder beside the notebook (or update the candidate paths in the notebook), then open Jupyter:

```bash
jupyter notebook
```

## Notes

- Input image size: `224 × 224`.
- Batch size: `32`.
- Maximum epochs: `20`.
- EarlyStopping monitors `val_loss`, uses `patience=5`, and restores the best weights.
- The training directory is split into training and validation subsets as required by the assignment. The dataset's separately provided `validation/` and `test/` folders are also loaded for additional evaluation.
- No metrics are included as fixed claims; run the notebook to generate results for your environment.

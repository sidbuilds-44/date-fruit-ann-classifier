# Date Fruit Variety Classification (PyTorch ANN)

A deep learning notebook using **PyTorch** to classify 7 date fruit varieties from `DateFruit_Dataset.csv` based on morphological, shape, and color/wavelet features, achieving **95.0% test accuracy**.

## Dataset
- **File:** `DateFruit_Dataset.csv` (898 rows, 35 columns: 34 features + 1 target)
- **Target:** `Class` (7 varieties: `BERHI`, `DEGLET`, `DOKOL`, `IRAQI`, `ROTANA`, `SAFAVI`, `SOGAY`, label-encoded to `0–6`)[cite: 10]
- **Features:** Includes geometric and RGB/wavelet descriptors such as `AREA`, `PERIMETER`, `MAJOR_AXIS`, `MINOR_AXIS`, `ECCENTRICITY`, `EQDIASQ`, `SOLIDITY`, `CONVEX_AREA`, `EXTENT`, `ASPECT_RATIO`, `KurtosisRR/RG/RB`, `EntropyRR/RG/RB`, and `ALLdaub4RR/RG/RB`[cite: 10]

## Preprocessing & Split
- **Train/Test Split:** `80/20` split (`test_size=0.2, random_state=42`), resulting in **180 test samples**[cite: 10]
- **Scaling:** `StandardScaler` fit on `x_train` and applied to `x_test`[cite: 10]
- **DataLoaders:** Wrapped in `TensorDataset` and `DataLoader` with `batch_size=32` (shuffled for training)[cite: 10]

## Model & Training
- **Architecture:** Feedforward ANN (`Linear(34, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, 7)`)[cite: 10]
- **Loss & Optimizer:** `CrossEntropyLoss` with `Adam` optimizer[cite: 10]
- **Training:** 100 epochs, with average training loss decreasing from `1.6864` (epoch 1) to `0.0265` (epoch 100)[cite: 10]

## Evaluation
- **Test Accuracy:** `95.0%` (evaluated with `torch.no_grad()` on 180 test samples)[cite: 10]

## Project Structure
```text
├── notebooks/
│   └── date_fruit_ann.ipynb
├── data/
│   └── DateFruit_Dataset.csv
├── requirements.txt
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt
jupyter notebook notebooks/date_fruit_ann.ipynb
```

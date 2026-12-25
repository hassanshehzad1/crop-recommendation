# Data Directory

This directory contains the dataset for the crop recommendation project.

## Dataset Source

The dataset is the **Crop Recommendation Dataset** from Kaggle.

## Download Instructions

1. Visit the Kaggle dataset page: https://www.kaggle.com/datasets/akashramko/crop-recommendation-dataset
2. Download the dataset file
3. Save it as `Crop_recommendation.csv` in this directory (`data/`)

The final path should be: `data/Crop_recommendation.csv`

## Dataset Information

- **Task**: Multi-class classification (22 crop classes)
- **Features**: 7 numeric features (N, P, K, temperature, humidity, ph, rainfall)
- **Target**: Crop label

## Notes

- The dataset files (`*.csv`) are ignored by git to prevent committing large data files
- Ensure the dataset is downloaded before running any notebooks or scripts
- EDA notebook (`notebooks/01_eda.ipynb`) explores the dataset and generates figures in `reports/figures/`

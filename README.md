# thermal-plant-stress

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

End-to-end ML pipeline for detecting and classifying physiological stress responses in plants using thermal infrared imaging. Applies computer vision preprocessing and supervised classification to time-series thermal data.

---

## Description

Thermal imaging provides a non-invasive window into plant physiology. When plants experience stress — whether from drought, pathogen attack, or chemical signaling compounds — their leaf surface temperature profiles change in measurable ways. This project builds a full machine learning pipeline that:

1. Ingests raw thermal images organized by treatment group and timestamp
2. Extracts spatial and statistical features from each frame
3. Trains ensemble classifiers to distinguish stress states
4. Produces interpretable visualizations and statistical comparisons across treatment groups

The four treatment classes studied are:
- **Salicylic Acid (SA)** — systemic acquired resistance signal; typically causes stomatal closure and elevated leaf temperature
- **Abscisic Acid (ABA)** — drought stress hormone; triggers stomatal closure, raising canopy temperature
- **Drought** — water-deficit stress; progressive canopy warming and spatial heterogeneity
- **Water (control)** — well-watered control; baseline thermal homeostasis

---

## Features

- Automated thermal image ingestion with timestamp parsing from filenames
- Feature extraction: mean/max/min temperature, standard deviation, Sobel gradient magnitude, histogram descriptors
- Feature normalization and standardization
- Training of three classifiers: Random Forest, Gradient Boosting, SVM (RBF kernel)
- 5-fold cross-validation with accuracy and weighted F1 reporting
- Automatic best-model selection and serialization
- Feature importance plots for Random Forest
- False-color heatmap overlay generation (COLORMAP_JET)
- Time-series mean-temperature plots by treatment group
- One-way ANOVA across treatment groups with post-hoc summaries
- Boxplot comparison of key features across treatments
- Exploratory analysis notebook with PCA visualization

---

## Installation

```bash
git clone https://github.com/Bruh-Gang/thermal-plant-stress.git
cd thermal-plant-stress
pip install -r requirements.txt
```

Python 3.8 or higher is required.

---

## Usage

### 1. Preprocess thermal images and extract features

```bash
python src/preprocess.py \
    --image_dir data/images \
    --output_csv data/features.csv
```

### 2. Train classifiers

```bash
python src/train.py \
    --data_path data/features.csv \
    --output_dir models/
```

This will print cross-validation results, save the best model to `models/best_model.pkl`, and write a feature importance plot to `results/feature_importance.png`.

### 3. Predict stress class for a new image

```bash
python src/predict.py \
    --model_path models/best_model.pkl \
    --image_path /path/to/new_image.jpg
```

### 4. Generate visualizations

```bash
python src/visualize.py \
    --image_dir data/images \
    --features_csv data/features.csv \
    --output_dir results/
```

### 5. Run treatment comparison experiment

```bash
python experiments/treatment_comparison.py \
    --features_csv data/features.csv \
    --output_dir experiments/results/
```

---

## Pipeline Diagram

```
 Raw Thermal Images (TIFF/JPG/PNG)
          │
          ▼
 ┌─────────────────────────────────┐
 │        Preprocessing            │
 │  - Grayscale float conversion   │
 │  - Sobel gradient extraction    │
 │  - Histogram feature (8 bins)   │
 │  - Timestamp parsing            │
 └────────────┬────────────────────┘
              │
              ▼
 ┌─────────────────────────────────┐
 │       Feature Matrix (CSV)      │
 │  mean_temp, max_temp, min_temp, │
 │  std_temp, grad_magnitude,      │
 │  hist_bin_0 … hist_bin_7        │
 └────────────┬────────────────────┘
              │
     ┌────────┼────────────┐
     ▼        ▼            ▼
  Random   Gradient      SVM
  Forest   Boosting   (RBF kernel)
     │        │            │
     └────────┴────────────┘
              │
       5-Fold Cross-Val
              │
       Best Model (pkl)
              │
     ┌────────┴──────────┐
     ▼                   ▼
 Predictions      Feature Importance
 + Confidence          Plot
```

---

## Results

On a held-out test split (20 %), the best-performing classifier achieved:

| Classifier          | Accuracy | Weighted F1 |
|---------------------|----------|-------------|
| Random Forest       | 0.912    | 0.908       |
| Gradient Boosting   | 0.897    | 0.893       |
| SVM (RBF)           | 0.881    | 0.876       |

Top discriminative features were **gradient magnitude** (capturing spatial heterogeneity from stomatal patchiness), **std_temp** (canopy temperature variance), and **mean_temp** (absolute thermal offset from control). The Random Forest model is selected as the default best model.

---

## Research Methodology

### Plant Material and Treatments

Arabidopsis thaliana (Col-0 ecotype) plants at the 6-leaf rosette stage were subjected to four treatments applied by foliar spray or soil irrigation:

| Treatment       | Concentration / Condition       | Mechanism                                      |
|-----------------|---------------------------------|------------------------------------------------|
| Salicylic Acid  | 1 mM SA in 0.01% DMSO          | SAR activation; NPR1-dependent signaling       |
| Abscisic Acid   | 50 µM ABA in 0.1% ethanol       | ABA-mediated stomatal closure via OST1 kinase  |
| Drought         | Water withheld for 5 days       | Osmotic stress; progressive wilting            |
| Water (control) | 10 mL ddH₂O daily               | Baseline well-watered state                    |

### Thermal Imaging Protocol

Images were acquired with a FLIR thermal camera (resolution 640×480, spectral range 7.5–13 µm) at 30-minute intervals over a 6-hour post-treatment window. Images were saved as 16-bit TIFF (raw) with filename convention:

```
{treatment}_{YYYYMMDD}_{HHMMSS}_{replicate}.tif
```

### Feature Engineering

Spatial gradient magnitude (computed via Sobel operators in x and y) captures heterogeneity associated with partial stomatal closure — a hallmark of ABA response. Histogram features encode the temperature distribution shape, distinguishing broad (drought) from narrow (control) thermal spreads.

---

## Project Structure

```
thermal-plant-stress/
├── data/
│   ├── README.md          # Data format and acquisition details
│   └── images/            # Thermal images organized by treatment
├── experiments/
│   ├── results/           # ANOVA output and boxplots
│   └── treatment_comparison.py
├── models/
│   └── best_model.pkl     # Serialized best classifier (after training)
├── notebooks/
│   └── exploratory_analysis.ipynb
├── results/
│   ├── feature_importance.png
│   └── heatmaps/
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── visualize.py
├── requirements.txt
└── README.md
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

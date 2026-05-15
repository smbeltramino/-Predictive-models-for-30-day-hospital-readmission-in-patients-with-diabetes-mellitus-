# Predictive Models for 30-Day Hospital Readmission in Patients with Diabetes Mellitus

**Master's Thesis (TFM) — Máster Universitario en Bioinformática y Bioestadística (MUBiB)**  
Universitat Oberta de Catalunya (UOC) / Universitat de Barcelona (UB)  
**Author:** Sofía Micaela Beltramino  
**Supervisor:** Romina Astrid Rebrij  
**Year:** 2026

---

## Project Description

This project develops and evaluates machine learning models to predict 30-day hospital readmission in diabetic patients, with a specific focus on assessing the incremental predictive contribution of pharmacological variables.

Four supervised classification algorithms are compared — Logistic Regression, Random Forest, XGBoost, and LightGBM — across three feature subsets:
- **Base model:** clinical, demographic, and administrative variables (83 features)
- **Compact model:** base + 3 pharmacological summary variables (86 features)
- **Extended model:** base + 76 individual pharmacological variables (159 features)

Model interpretability is analysed using SHAP (SHapley Additive exPlanations).

**Dataset:** Diabetes 130-US Hospitals for Years 1999–2008 (UCI ML Repository)  
Original source: Strack, B. et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*, 2014, 781670. https://doi.org/10.1155/2014/781670

---

## Repository Structure

```
.
├── data/
│   └── diabetic_data.csv          # Original dataset (download from UCI — see below)
├── notebooks/
│   ├── 01_data_loading.ipynb                          # Data loading and initial exploration
│   ├── 02_data_preparation_splitting_preprocessing.ipynb  # Cleaning, splitting, preprocessing
│   ├── 03_modelo_base.ipynb                           # Base model (CV + hyperparameter tuning)
│   ├── 04_modelo_extendido.ipynb                      # Extended and compact models
│   ├── 05_evaluacion_final.ipynb                      # Final evaluation on test set
│   └── 06_shap.ipynb                                  # SHAP interpretability analysis
├── outputs/
│   ├── models/                    # Serialised objects (.pkl, .npy)
│   │   ├── preprocessor.pkl
│   │   ├── preprocessor_base.pkl
│   │   ├── preprocessor_compact.pkl
│   │   ├── X_train_raw.pkl
│   │   ├── X_test_raw.pkl
│   │   ├── y_train.npy
│   │   └── y_test.npy
│   └── figures/                   # Generated plots
│       ├── roc_best_opt.png
│       ├── pr_best_opt.png
│       ├── shap_summary_opt.png
│       ├── shap_bar_opt.png
│       ├── shap_waterfall_positive.png
│       └── shap_waterfall_negative.png
├── requirements.txt               # Python dependencies
└── README.md
```

---

## Requirements

- **Python:** 3.11 or higher
- **Operating system:** Linux, macOS, or Windows

### Main libraries

| Library | Version |
|---|---|
| pandas | 3.0.1 |
| numpy | 2.4.2 |
| scikit-learn | 1.8.0 |
| xgboost | 3.2.0 |
| lightgbm | 4.6.0 |
| shap | 0.51.0 |
| matplotlib | 3.10.8 |
| seaborn | 0.13.2 |
| jupyter | latest |
| ipykernel | latest |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/smbeltramino/-Predictive-models-for-30-day-hospital-readmission-in-patients-with-diabetes-mellitus-.git
cd Predictive-models-for-30-day-hospital-readmission-in-patients-with-diabetes-mellitus-
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv tfm_env
source tfm_env/bin/activate        # Linux/macOS
tfm_env\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Register the kernel in Jupyter

```bash
python -m ipykernel install --user --name=tfm_env --display-name "Python (TFM)"
```

### 5. Download the dataset

The dataset is not included in this repository due to its size. Download it from:

**UCI ML Repository:** https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

Place the file `diabetic_data.csv` in the `data/` folder before running the notebooks.

---

## Usage

The notebooks must be run **in order**, as each one generates output files used by subsequent notebooks.

```
01 → 02 → 03 → 04 → 05 → 06
```

### Notebook descriptions

| Notebook | Description | Key outputs |
|---|---|---|
| `01_data_loading.ipynb` | Load dataset, inspect structure, initial exploration | — |
| `02_data_preparation_splitting_preprocessing.ipynb` | Data cleaning, patient-level train/test split (70/30), feature engineering, preprocessing pipeline | `preprocessor.pkl`, `X_train_raw.pkl`, `X_test_raw.pkl`, `y_train.npy`, `y_test.npy` |
| `03_modelo_base.ipynb` | Base model: 5-fold stratified CV (default + RandomizedSearchCV, 20 iterations), AUC-PR as primary metric | CV results table |
| `04_modelo_extendido.ipynb` | Extended model (10 iter) and compact model (20 iter): same CV scheme | CV results tables |
| `05_evaluacion_final.ipynb` | Final evaluation of 12 optimised models on independent test set, ROC and PR curves | `results_final_opt.csv`, `roc_best_opt.png`, `pr_best_opt.png` |
| `06_shap.ipynb` | SHAP analysis (TreeExplainer) on best model (optimised XGBoost, extended subset): summary plot, bar plot, pharmacological variable table, waterfall plots | SHAP figures |

---

## Reproducibility

All experiments use a fixed random seed (`random_state=42`) in:
- Train/test split (`train_test_split`)
- Cross-validation (`StratifiedKFold`)
- Hyperparameter search (`RandomizedSearchCV`)
- All model initialisations (LR, RF, XGBoost, LightGBM)

To reproduce results exactly, ensure the same library versions listed above are installed.

---

## Main Results

| Subset | Best model | ROC-AUC | PR-AUC | F1 | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| Base | XGBoost (opt.) | 0.659 | 0.212 | 0.260 | 0.627 | 0.595 |
| Compact | XGBoost (opt.) | 0.661 | 0.213 | 0.263 | 0.630 | 0.601 |
| Extended | XGBoost (opt.) | 0.660 | 0.212 | 0.261 | 0.622 | 0.602 |

**Key finding:** The compact model (3 pharmacological summary variables) achieves equivalent performance to the extended model (76 pharmacological variables), demonstrating that a parsimonious representation captures most of the treatment-related predictive signal.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

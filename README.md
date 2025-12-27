# Wine Prediction Demo

A machine learning project for predicting wine quality using Random Forest regression, integrated with MLflow for experiment tracking and DVC for data version control.

## Project Overview

This project demonstrates a complete ML workflow including:
- **Data Management**: Wine quality dataset tracked with DVC and S3 remote storage
- **Model Training**: Random Forest regressor for wine quality prediction
- **Experiment Tracking**: MLflow integration for logging parameters, metrics, and model artifacts
- **Version Control**: Git and DVC for reproducible ML workflows

## Project Structure

```
wine-prediction-demo/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── train.py              # Main training script
├── utils.py              # Utility functions for data handling
└── data/
    └── wine_sample.csv.dvc # DVC-tracked wine dataset
```

## Dependencies

- **pandas**: Data loading and manipulation
- **scikit-learn**: Machine learning models and metrics
- **joblib**: Model serialization
- **numpy**: Numerical computations
- **mlflow**: Experiment tracking and model registry

See `requirements.txt` for the full list.

## Setup

### 1. Create Virtual Environment

```bash
python -m venv .venv
# On Windows:
.\.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull Data (if using DVC)

```bash
dvc pull
```

This will download `wine_sample.csv` from the configured S3 remote storage.

## Usage

### Training a Model

Run the training script with default parameters:

```bash
python train.py
```

### Customizing Training Parameters

```bash
python train.py \
    --csv data/wine_sample.csv \
    --target quality \
    --experiment wine-prediction \
    --run run-2 \
    --n-estimators 50 \
    --max-depth 5 \
    --test-size 0.2 \
    --random-state 42
```

### Available Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--csv` | `data/wine_sample.csv` | Path to the CSV dataset |
| `--target` | `quality` | Target column name |
| `--experiment` | `wine-prediction` | MLflow experiment name |
| `--run` | `run-2` | MLflow run name |
| `--n-estimators` | `50` | Number of trees in the forest |
| `--max-depth` | `5` | Maximum depth of trees |
| `--test-size` | `0.2` | Fraction of data to use for testing |
| `--random-state` | `42` | Random seed for reproducibility |

## MLflow Integration

The training script automatically logs:

### Parameters
- Model hyperparameters (`n_estimators`, `max_depth`)
- Data split parameters (`test_size`, `random_state`)
- Dataset sizes (`train_rows`, `test_rows`)

### Metrics
- **MSE**: Mean Squared Error on test set
- **RMSE**: Root Mean Squared Error on test set
- **R²**: Coefficient of determination (R-squared)

### MLflow Tracking

Set the MLflow tracking URI via environment variable:

```bash
# Default: http://localhost:7006
export MLFLOW_TRACKING_URI=http://your-mlflow-server:5000
python train.py
```

View experiments and runs in the MLflow UI:

```bash
mlflow ui
```

## Utility Functions

The `utils.py` module provides helper functions:

### `load_data(path)`
Loads a CSV file and validates the presence of a 'quality' column.

```python
from utils import load_data
df = load_data('data/wine_sample.csv')
```

### `features_and_target(df)`
Separates features (X) and target variable (y) from a DataFrame.

```python
from utils import load_data, features_and_target
df = load_data('data/wine_sample.csv')
X, y = features_and_target(df)
```

## Data Management with DVC

This project uses DVC (Data Version Control) to manage the wine dataset:

### Initialize DVC (one-time)

```bash
dvc init
dvc remote add -d myremote s3://your-bucket/path
```

### Add data to DVC tracking

```bash
dvc add data/wine_sample.csv
git add data/wine_sample.csv.dvc data/.gitignore
git commit -m "Track wine dataset with DVC"
```

### Pull data from remote

```bash
dvc pull
```

### Push data to remote

```bash
dvc push
```

## Model Evaluation

The Random Forest model is evaluated on a held-out test set using:

- **Mean Squared Error (MSE)**: Penalizes larger prediction errors
- **Root Mean Squared Error (RMSE)**: In the same units as the target variable
- **R² Score**: Proportion of variance explained by the model (0-1 scale)

## Example Workflow

```bash
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Pull data
dvc pull

# 3. Train model with custom parameters
python train.py \
    --n-estimators 100 \
    --max-depth 10 \
    --experiment wine-prediction \
    --run experiment-v1

# 4. View results in MLflow UI
mlflow ui
```

## Notes

- The dataset must contain a 'quality' column which serves as the target variable
- Train/test split is 80/20 by default (configurable with `--test-size`)
- Random seed is fixed by default (42) for reproducibility
- MLflow requires a tracking server running (default: http://localhost:7006)

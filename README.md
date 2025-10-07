# AutoGPR

Automatic model selection and training for tabular regression with Gaussian Processes, Lasso, and XGBoost — including uncertainty estimation for GPR. Built on top of `gpflow`, `scikit-learn`, and `xgboost`.

### TL;DR: Quickstart (Excel ➜ Best GPR ➜ Predictions)
If you have an Excel file with your data, you can train the best GPR model and predict in a few lines.

Assumptions:
- Your `.xlsx` has numeric feature columns and a numeric target column named `target`.
- If you don’t have `target` yet, skip the training part and only run predictions on new rows.
 - For reading Excel files, you may need `openpyxl` (install with `pip install openpyxl`).

```python
import pandas as pd
from autogpr.data import TabularData
from autogpr.model_selection import AutoGPRModel, GPRSelectionConfig

# 1) Load data from Excel
df = pd.read_excel("data.xlsx", sheet_name=0)  # change filename/sheet if needed

# 2) Split features/target (assumes a column named "target")
X_df = df.drop(columns=["target"])            # all other columns are features
y_s = df["target"]                            # numeric target values

# 3) Wrap into TabularData
train = TabularData.from_pandas(X=X_df, y=y_s)

# 4) Auto-select and train best GPR (fast preset)
auto_gpr = AutoGPRModel(config=GPRSelectionConfig.get_faster_config(data=train)).fit()

# 5) Predict on new data (Excel without target)
new_df = pd.read_excel("new_data.xlsx")       # same feature columns, no target column
new_tab = TabularData.from_pandas(X=new_df)
pred = auto_gpr.predict(new_tab)

print(pred.y)       # predicted values
print(pred.y_std)   # predicted uncertainty (standard deviation)
```

Tips:
- Make sure the feature columns in `new_data.xlsx` have the same names and order as in the training file.
- If your target column has a different name, replace `"target"` accordingly.

### Key features
- Automatic model selection via cross-validation
- Gaussian Process Regression with kernel search (+ optional white noise)
- Classic baselines: Lasso and XGBoost regressors
- Simple `Pipeline` with scalers (`standard`, `minmax`)
- Consistent `TabularData` container and metric API (R2, MSE, MAE, mean std)

### Install

Prerequisites:
- Python 3.9+

Install options:
- From source (recommended during development):
```bash
python -m pip install -e .
```

- From GitHub (latest main):
```bash
python -m pip install git+https://github.com/IvanBespalov64/autogpr.git
```

- From a local wheel you built:
1) Build the wheel:
```bash
python -m pip install build
python -m build
```
2) Install the produced wheel:
```bash
python -m pip install dist/autogpr-*.whl
```

Notes:
- `gpflow` depends on TensorFlow, which may not be pulled in automatically on all platforms. If installation fails with TensorFlow-related errors, install a compatible TensorFlow package first (CPU or GPU), then reinstall `autogpr`.
- This project’s runtime dependencies (e.g., `scikit-learn`, `xgboost`) are installed automatically when you install `autogpr`. 

### Quickstart

Create `TabularData`, run automatic selection, predict, and score.

```python
import numpy as np
from autogpr.data import TabularData
from autogpr.model_selection import (
    AutoGPRModel, GPRSelectionConfig,
    AutoLassoModel, LassoSelectionConfig,
    AutoXGBRegressorModel, XGBoostRegressorSelectionConfig,
)
from autogpr.metrics import R2Metric, NegMSEMetric, NegMeanStdMetric

# Toy data
X = np.random.randn(500, 20)
y = X.mean(axis=1) * 3 + 0.1 * np.random.randn(X.shape[0])

train_idx = np.arange(0, 400)
test_idx = np.arange(400, 500)

train = TabularData(X=X[train_idx], y=y[train_idx])
test = TabularData(X=X[test_idx], y=y[test_idx])

# 1) Auto GPR (with kernel search)
auto_gpr = AutoGPRModel(config=GPRSelectionConfig.get_faster_config(data=train)).fit()
pred_gpr = auto_gpr.predict(test)
print("GPR R2:", R2Metric()(predicted_values=pred_gpr, true_values=test))
print("GPR MSE:", -NegMSEMetric()(predicted_values=pred_gpr, true_values=test))
print("GPR mean std:", -NegMeanStdMetric()(predicted_values=pred_gpr))

# 2) Auto Lasso (alpha grid)
auto_lasso = AutoLassoModel(config=LassoSelectionConfig(data=train, num_of_splits=4)).fit()
pred_lasso = auto_lasso.predict(test)
print("Lasso R2:", R2Metric()(predicted_values=pred_lasso, true_values=test))

# 3) Auto XGBoost (depth/trees grid)
auto_xgb = AutoXGBRegressorModel(
    config=XGBoostRegressorSelectionConfig(data=train, num_of_splits=4)
).fit()
pred_xgb = auto_xgb.predict(test)
print("XGB R2:", R2Metric()(predicted_values=pred_xgb, true_values=test))
```

### Data container: `TabularData`
- Create from numpy:
```python
from autogpr.data import TabularData
tab = TabularData.from_numpy(X=X, y=y)  # y and/or y_std can be omitted for transform-only
```
- Create from pandas:
```python
tab = TabularData.from_pandas(X=df_features, y=series_target)
```
- Utilities:
  - `subset(idxs)` — returns a subset as `TabularData`
  - `cross_val(num_of_splits=5)` — generator yielding dicts with `train` and `val` folds

Constraints:
- `X` is 2D, `y` and `y_std` are 1D, lengths must match when provided.

### Metrics
All metrics implement `__call__(predicted_values: TabularData, true_values: Optional[TabularData]) -> float`.
- `R2Metric()` — coefficient of determination
- `NegMSEMetric()` — negative MSE (higher is better)
- `NegMAEMetric()` — negative MAE (higher is better)
- `NegMeanStdMetric()` — negative mean predictive std (for GPR uncertainty)

### Pipeline and scalers
`Pipeline(models: List[BaseModel])` applies scalers then a predictor.

```python
from autogpr.pipeline import Pipeline
from autogpr.scalers import StandardScaler
from autogpr.gpr_model import GPRModel

pipe = Pipeline(models=[StandardScaler(), GPRModel()])
pipe.fit(train)
pred = pipe.predict(test)
```

Available scalers via `ScalerParams` keys used in auto selection:
- `"none"`, `"standard"`, `"minmax"`

### Automatic model selection

GPR kernel search with optional sums/products of kernels and optional white-noise kernel.
```python
from autogpr.model_selection import GPRSelectionConfig, AutoGPRModel

cfg = GPRSelectionConfig(
    data=train,
    num_of_splits=5,
    max_num_of_kernels=3,
    use_sums=True,
    use_products=True,
    kernels_to_exclude=("matern52",),
    force_add_white_kernel=False,
    white_noise_level=None,
)
best_model = AutoGPRModel(config=cfg).fit()  # returns a trained best Pipeline or GPRModel
```

Lasso selection over alpha grid:
```python
from autogpr.model_selection import LassoSelectionConfig, AutoLassoModel

best_lasso = AutoLassoModel(
    config=LassoSelectionConfig(data=train, alpha_values=(0.1, 1.0, 10.0), num_of_splits=4)
).fit()
```

XGBoost selection over trees/depth grid:
```python
from autogpr.model_selection import XGBoostRegressorSelectionConfig, AutoXGBRegressorModel

best_xgb = AutoXGBRegressorModel(
    config=XGBoostRegressorSelectionConfig(data=train, n_estimators_values=(100, 500), max_depth_values=(4, 6))
).fit()
```

All auto selectors support `fit(return_scores=True)` to also get aggregated CV scores.

#### Preset configs for GPR
- `GPRSelectionConfig.get_faster_config(data)`:
  - Sets `max_num_of_kernels=2`
  - Disables kernel products (`use_products=False`)
  - Keeps kernel sums enabled (default)
  - Use when you need a quicker model search on medium/large datasets

- `GPRSelectionConfig.get_fuller_config(data)`:
  - Sets `max_num_of_kernels=3`
  - Excludes `"matern52"` from candidates
  - Adds a white-noise kernel with `white_noise_level=0.01` in addition to searched kernels
  - Use when you want a broader search and slightly more regularized GPR via white noise

### Dependencies
Core runtime dependencies (installed via `setup.py`):
- gpflow (TensorFlow based)
- numpy (< 2.0)
- psutil, tqdm, pandas
- scikit-learn, xgboost

For development/examples:
- See `requirements.txt`

### Examples
- `test.py` — Boston Housing dataset workflow with Auto GPR/Lasso/XGBoost
- `inner_test.py` — module-by-module smoke tests and examples

### Notes and tips
- Ensure your TensorFlow/GPU stack matches `gpflow` requirements.
- Cross-validation uses Python multiprocessing with `spawn` context; avoid interactive notebooks for the selection step on Windows.
- `TabularData` validates shapes and will raise if inputs are inconsistent.
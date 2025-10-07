import pandas as pd
import numpy as np

from autogpr.data import TabularData
from autogpr.model_selection import AutoGPRModel, GPRSelectionConfig, AutoLassoModel, LassoSelectionConfig, AutoXGBRegressorModel, XGBoostRegressorSelectionConfig
from autogpr.metrics import R2Metric, NegMSEMetric, NegMeanStdMetric

#Loading Boston Dataset
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

#Splitting data on train and test
np.random.seed(42)

train_size = int(0.9 * data.shape[0])

train_idxs = np.random.choice(np.arange(data.shape[0]), train_size, replace=False)
test_mask = [True for _ in range(data.shape[0])]
for cur in train_idxs:
    test_mask[cur] = False
test_idxs = np.asarray(np.arange(data.shape[0])[test_mask])

assert np.intersect1d(test_idxs, train_idxs).shape[0] == 0
assert test_idxs.shape[0] + train_idxs.shape[0] == data.shape[0]

train_data = TabularData(X=data[train_idxs, :], y=target[train_idxs])
test_data = TabularData(X=data[test_idxs, :], y=target[test_idxs])

import time

if __name__ == "__main__":

    lasso_model = AutoLassoModel(
        config=LassoSelectionConfig(
            data=train_data,
            num_of_splits=4
        )
    ).fit()

    predictions_lasso = lasso_model.predict(test_data)

    xgboost_model = AutoXGBRegressorModel(
        config=XGBoostRegressorSelectionConfig(
            data=train_data,
            num_of_splits=4
        )
    ).fit()

    predictions_xgboost = xgboost_model.predict(test_data)

    start = time.perf_counter()
    auto_model = AutoGPRModel(
        config=GPRSelectionConfig.get_faster_config(data=train_data)
    ).fit()
    end = time.perf_counter()
    elapsed = end - start
    print(f'Time taken: {elapsed:.6f} seconds')

    predictions_gpr = auto_model.predict(test_data)
    
    print(f"lasso r2 score - {R2Metric()(true_values=test_data, predicted_values=predictions_lasso)}")
    print(f"lasso mse - {-NegMSEMetric()(true_values=test_data, predicted_values=predictions_lasso)}")
    print(f"xgboost r2 score - {R2Metric()(true_values=test_data, predicted_values=predictions_xgboost)}")
    print(f"xgboost mse - {-NegMSEMetric()(true_values=test_data, predicted_values=predictions_xgboost)}")
    print(f"gpr r2 score - {R2Metric()(true_values=test_data, predicted_values=predictions_gpr)}")
    print(f"gpr mse - {-NegMSEMetric()(true_values=test_data, predicted_values=predictions_gpr)}")
    print(f"gpr mean std of model - {-NegMeanStdMetric()(true_values=test_data, predicted_values=predictions_gpr)}")



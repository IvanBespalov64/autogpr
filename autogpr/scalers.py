from typing import Self
import numpy as np

from .base import BaseModel
from .data import TabularData

class BaseScaler(BaseModel):
    pass

class MinMaxScaler(BaseScaler):
    def __init__(
        self,
        tolerance : float = 1e-9
    ) -> None:
        """
            MinMaxScaler performs scaling data in next way: 
                \hat{x_i} = \frac{x_i - \min(x)}{\max(x) - \min(x)}
        """
        self.min_value = None
        self.scaling_value = None
        self.tolerance = tolerance

    def fit(
        self,
        train_data : TabularData
    ) -> None:
        self.min_value = np.min(train_data.X, axis=0)
        self.scaling_value = np.max(train_data.X, axis=0) - self.min_value
        
        self.scaling_value[np.where(np.abs(self.scaling_value) < self.tolerance)] = 1.

    def predict(
        self,
        test_data
    ) -> None:
        return TabularData(
            X=(test_data.X - self.min_value) / self.scaling_value,
            y=test_data.y,
            y_std=test_data.y_std,
            feature_labels=test_data.feature_labels,
            verbose=test_data.verbose
        )

    def copy(
        self
    ) -> Self:
        copy_scaler = type(self)()
        copy_scaler.min_value = self.min_value
        copy_scaler.scaling_value = self.scaling_value
        return copy_scaler

class StandardScaler(BaseScaler):
    def __init__(
        self,
        tolerance : float = 1e-9
    ) -> None:
        """
            StandardScaler performs scaling data in next way:
                \hat{x_i} = \frac{x_i - avg(x)}{std(x)}
        """
        self.mean_value = None
        self.std_value = None
        self.tolerance = tolerance

    def fit(
        self,
        train_data : TabularData
    ) -> None:
        self.mean_value = np.mean(train_data.X, axis=0)
        self.std_value = np.std(train_data.X, axis=0)

        self.std_value[np.where(np.abs(self.std_value) < self.tolerance)] = 1.

    def predict(
        self,
        test_data : TabularData
    ) -> None:
        return TabularData(
            X=(test_data.X - self.mean_value) / self.std_value,
            y=test_data.y,
            y_std=test_data.y_std,
            feature_labels=test_data.feature_labels,
            verbose=test_data.verbose
        )

    def copy(
        self
    ) -> Self:
        copy_scaler = type(self)()
        copy_scaler.mean_value = self.mean_value
        copy_scaler.std_value = self.std_value
        return copy_scaler

class ScalerParams:
    scalers = { 
        "none" : None,
        "minmax" : MinMaxScaler,
        "standard" : StandardScaler
    } 

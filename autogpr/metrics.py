import numpy as np

from .data import TabularData
from .base import BaseMetric

class NegMeanStdMetric(BaseMetric):
    def __call__(
        self,
        predicted_values : TabularData,
        true_values : None = None
    ) -> float:
        
        if predicted_values.y_std is None:
            raise ValueError("Expected not-None y_std field")

        return -predicted_values.y_std.mean()

class NegMSEMetric(BaseMetric):
    def __call__(
        self,
        predicted_values : TabularData,
        true_values : TabularData
    ) -> float:
        
        if predicted_values.y is None:
            raise ValueError("Expected not-None y field in predicted_values")

        if true_values.y is None:
            raise ValueError("Expected not-None y filed in true_values")

        return -np.sum((predicted_values.y - true_values.y)**2)

class NegMAEMetric(BaseMetric):
    def __call__(
        self,
        predicted_values : TabularData,
        true_values : TabularData
    ) -> float:
        
        if predicted_values.y is None:
            raise ValueError("Expected not-None y field in predicted_values")

        if true_values.y is None:
            raise ValueError("Expected not-None y filed in true_values")

        return -np.sum(np.abs(predicted_values.y - true_values.y))

class R2Metric(BaseMetric):
    def __call__(
        self,
        predicted_values : TabularData,
        true_values : TabularData
    ) -> float:
        
        if predicted_values.y is None:
            raise ValueError("Expected not-None y field in predicted_values")

        if true_values.y is None:
            raise ValueError("Expected not-None y filed in true_values")

        ss_res = np.sum((predicted_values.y - true_values.y)**2)
        ss_tot = np.sum((true_values.y - np.mean(true_values.y))**2)
        return 1 - (ss_res / ss_tot)

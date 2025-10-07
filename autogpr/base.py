from typing import Union, List, Self
import numpy as np
from abc import ABC, abstractmethod

from .data import TabularData

class BaseModel(ABC):
    
    def __init__(
        self
    ) -> None:
        """
            Abstract class for models in autogpr
        """
        pass

    @abstractmethod
    def fit(
        self,
        train_data : TabularData
    ) -> None:
        pass

    @abstractmethod
    def predict(
        self,
        test_data : TabularData
    ) -> TabularData:
        pass

    @abstractmethod
    def copy(
        self
    ) -> Self:
        pass

    def fit_transform(
        self,
        data : TabularData
    ) -> TabularData:
        self.fit(train_data=data)
        return self.predict(test_data=data)

class BaseMetric(ABC):
    def __init__(
        self
    ) -> None:
        """
            ABC class for metrics
        """
        pass

    @abstractmethod
    def __call__(
        self,
        predicted_values : TabularData,
        true_values : Union[TabularData, None] = None
    ) -> float:
        pass

from typing import Self

from xgboost import XGBRegressor

from .base import BaseModel
from .data import TabularData


class XGBoostModel(BaseModel):
    def __init__(self, n_estimators: int = 100, max_depth: int = 6) -> None:
        """
        Wrapper for XGBoostRegressor model
        """
        self.model = XGBRegressor(n_estimators=n_estimators, max_depth=max_depth)

    def __str__(self) -> str:
        return f"XGBoostRegressor(n_estimators={self.model.n_estimators}, max_depth={self.model.max_depth})"

    def copy(self) -> Self:
        return XGBoostModel(
            n_estimators=self.model.n_estimators, max_depth=self.model.max_depth
        )

    def fit(self, train_data: TabularData) -> Self:
        """
        Trains internal model
        Args:
            train_data : data wrapped into TabularData
        Returns:
            self model
        """
        if (train_data.X is None) or (train_data.y is None):
            raise ValueError(f"Expects not-None X and y, got {train_data}")

        self.model.fit(X=train_data.X, y=train_data.y)
        return self

    def predict(self, test_data: TabularData) -> TabularData:
        return TabularData.from_numpy(y=self.model.predict(test_data.X))

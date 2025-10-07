from typing import Self

from sklearn.linear_model import Lasso

from .base import BaseModel
from .data import TabularData

class LassoModel(BaseModel):
    def __init__(
        self,
        alpha : float = 1.
    ) -> None:
        """
            Wrapper for sklearn Lasso model
        """
        self.model = Lasso(
            alpha=alpha,
            max_iter=10000
        )

    def __str__(
        self
    ) -> str:
        return f"Lasso(alpha={self.model.alpha})"

    def copy(
        self
    ) -> Self:
        return LassoModel(alpha=self.model.alpha)

    def fit(
        self,
        train_data : TabularData
    ) -> Self:
        """
            Trains internal model
            Args: 
                train_data : data wrapped into TabularData
            Returns:
                self model
        """
        if (train_data.X is None) or (train_data.y is None):
            raise ValueError(f"Expects not-None X and y, got {train_data}")
        self.model.fit(train_data.X, train_data.y)
        return self

    def predict(
        self,
        test_data : TabularData
    ) -> TabularData:
        return TabularData.from_numpy(
            y=self.model.predict(test_data.X)
        )

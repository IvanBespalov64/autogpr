from typing import List, Self

from .base import BaseModel
from .data import TabularData
from .scalers import BaseScaler

class Pipeline(BaseModel):
    def __init__(
        self,
        models : List[BaseModel]
    ) -> None:
        """
            Model that sequentially evaluates given set of models
            Args:
                models : list of models
        """
        self.models = models

    def copy(
        self
    ) -> Self:
        return Pipeline(
            models=[
                cur_model.copy() for cur_model in self.models
            ]
        )

    def fit(
        self,
        train_data : TabularData
    ) -> Self:
        """
            Fits all internal models
            Args: 
                train_data : train TabularData
            Returns:
                self
        """

        data = train_data

        for idx in range(len(self.models) - 1):
            if not issubclass(type(self.models[idx]), BaseScaler):
                raise NotImplementedError("Do not know how to treat non-scalers in prefix of the pipeline")
            data = self.models[idx].fit_transform(data)

        self.models[-1].fit(data)
        return self

    def predict(
        self,
        test_data : TabularData
    ) -> TabularData:
        """
            Predicts result
            Args:
                test_data : test TabularData
            Returns:
                precitions
        """

        predictions = test_data
        
        for idx in range(len(self.models)):
            predictions = self.models[idx].predict(predictions)

        return predictions

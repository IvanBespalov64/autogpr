from typing import Self
import tensorflow as tf
import gpflow 
import numpy as np

from .base import BaseModel
from .data import TabularData

class GPRParams:
    kernels = {
        "rbf" : gpflow.kernels.RBF,
        "matern12" : gpflow.kernels.Matern12,
        "matern32" : gpflow.kernels.Matern32,
        "matern52" : gpflow.kernels.Matern52,
        "linear" : gpflow.kernels.Linear,
        "constant" : gpflow.kernels.Constant,
#        "periodic" : gpflow.kernels.Periodic TODO: add support of periodic kernels
    }
    standalone_kernels = [
        "rbf",
        "matern12",
        "matern32",
        "matern52",
        "linear"
    ]

class GPRModel(BaseModel):
    def __init__(
        self,
        kernel : gpflow.kernels.Kernel = gpflow.kernels.RBF()
    ) -> None:
        """
            Wrapper for gpflow GPR model
            Args:
                kernel : kernel of current model
        """
        self.kernel = kernel
        self.model = None

    #TODO: write with kernel params
    def __str__(
        self
    ) -> str:
        return f"GPRModel(kernel={self.kernel})"

    def copy(
        self,
    ) -> Self:
        """
            Make a deepcopy of kernel and returns copy of the model
            Returns:
                copy of the model
        """
        return GPRModel(
            kernel=gpflow.utilities.deepcopy(self.kernel)
        )

    def fit(
        self,
        train_data : TabularData
    ) -> Self:
        """
            Trains internal model with default Scipy optimizer
            Args: 
                train_data : train_data wrapped into TabularData
            Returns:
                self model
        """
        
        if (train_data.X is None) or (train_data.y is None):
            raise ValueError(f"Expects not-None X and y, got {train_data}")

        self.model = gpflow.models.GPR(
            data=(
                train_data.X.astype('double'),
                tf.reshape(
                    train_data.y.astype('double'),
                    [-1, 1]
                )
            ),
            kernel=self.kernel
        )
        gpflow.optimizers.Scipy().minimize(
            self.model.training_loss,
            variables=self.model.trainable_variables
        )

        return self

    def predict(
        self,
        test_data : TabularData
    ) -> TabularData:
        y_pred, y_pred_var = self.model.predict_f(
            tf.constant(
                test_data.X,
                dtype=tf.float64
            )
        )

        return TabularData.from_numpy(
            y=y_pred.numpy().flatten(),
            y_std=np.sqrt(y_pred_var.numpy().flatten())
        )

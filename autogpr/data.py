from typing import Union, List, Dict, Self
import numpy as np
import pandas as pd

class TabularData:
    def __init__(
        self,
        X : Union[np.ndarray, None] = None,
        y : Union[np.ndarray, None] = None,
        y_std : Union[np.ndarray, None] = None,
        feature_labels : Union[List[str]] = None,
        verbose : int = 0 
    ) -> None:
        """
            Class for tabular data.
            Args: 
                X : features 
                y : target values
                feature_labels : represents name for each feature
                verbose : defines logging messages volume
        """

        if (X is not None) and (len(X.shape) != 2):
            raise InvalidShapeException(f"X expected to be 2-dim, got {X.shape}")

        if (y is not None) and (len(y.shape) != 1):
            raise InvalidShapeException(f"y expected to be 1-dim, got {y.shape}")

        if (y_std is not None) and (len(y_std.shape) != 1):
            raise InvalidShapeException(f"y_std expected to be 1-dim, got {y.shape}")
        
        if (feature_labels is not None) and (X.shape[-1] != len(feature_labels)):
            raise InvalidShapeException(
                f"feature_labels expected to be same length as X last dim, got {len(feature_labels)} and {X.shape[-1]}"
            )

        if (y is not None) and (y_std is not None) and (y.shape[0] != y_std.shape[0]):
            raise InvalidShapeException(f"y and y_std should be the same size, got {y.shape[0]} and {y_std.shape[0]}")

        if (X is not None) and (y is not None) and (X.shape[0] != y.shape[0]):
            raise InvalidShapeException(f"X and y should be the same size, got {X.shape[0]} and {y.shape[0]}")

        if (X is None) and (y is None) and (y_std is None):
            raise ValueError("Trying to create empty TabularData")

        self.X = X 
        self.y = y 
        self.y_std = y_std
        self.feature_labels = feature_labels
        self.verbose = verbose

        if (self.feature_labels is None) and (self.verbose > 0): 
            print(f"{self} has no feature labels!")

    def __len__(
        self
    ) -> int:
        """
            Default method to get length of dataset
            Returns:
                length of dataset
        """

        if self.X is not None:
            return self.X.shape[0]
        
        if self.y is not None:
            return self.y.shape[0]

        return self.y_std.shape[0]

    def __repr__(
        self
    ) -> str:
        """
            Constructs string, that represents TabularData
            Returns:
                representation string
        """

        return f"TabularData(X={self.X}, y={self.y}, y_std={self.y_std}, feature_labels={self.feature_labels}, verbose={self.verbose})"

    @classmethod
    def from_numpy(
        cls,
        X : Union[np.ndarray, None] = None,
        y : Union[np.ndarray, None] = None,
        y_std : Union[np.ndarray, None] = None,
        feature_labels : Union[List[str], None] = None
    ) -> Self:
        """
            Configures TabularData from numpy arrays
            Args:
                X : numpy array with feature values
                y : numpy array with target values
                y_std : numpy array with target values' stds
                feature_labels : list of feature names in same 
                                 order as in X
            Returns:
                Configured TabularData object
        """

        return cls(X=X, y=y, y_std=y_std, feature_labels=feature_labels)

    @classmethod
    def from_pandas(
        cls,
        X : Union[pd.DataFrame, None] = None,
        y : Union[pd.Series, None] = None,
        y_std : Union[pd.Series, None] = None,
    ) -> Self:
        """
            Configures TabularData from pandas DataFrame
            Args:
                X : pandas DataFrame with feature values
                y : pandas Series with target values
                y_std : pandas Series with target values
            Returns:
                Configured TabularData object
        """
        
        return cls(
            X=None if X is None else X.to_numpy(), 
            y=None if y is None else y.to_numpy(), 
            y_std=None if y_std is None else y_std.to_numpy(), 
            feature_labels=None if X is None else X.columns.to_list()
        )

    def subset(
        self,
        idxs : List[int]
    ) -> Self:
        """
            Constructs subset of current TabularData w.r.t. `idxs`
            Args:
                idxs : list of required indexes
            Returns:
                TabularData consists of required elements
        """

        if max(idxs) >= len(self):
            raise ValueError(f"Invalid max index {max(idxs)}")

        if min(idxs) < 0:
            raise ValueError(f"Invalid min index {min(idxs)}")

        return TabularData(
            X=None if self.X is None else self.X[idxs],   
            y=None if self.y is None else self.y[idxs],   
            y_std=None if self.y_std is None else self.y_std[idxs],
            feature_labels=self.feature_labels,
            verbose=self.verbose
        )
                
    def __get_cross_val_idxs(
        self,
        num_of_splits : int
    ) -> List[List[int]]:
        """
            Splits all data into `num_of_splits` folds
            Args:
                num_of_splits - number of splits
            Returns:
                List of length `num_of_splits`, consits of lists
                of indexes for each fold
        """

        fold_size = len(self) // num_of_splits
        fold_idxs = []
        last_idx = 0
        while last_idx < len(self):
            cur_fold_idxs = [last_idx + i for i in range(fold_size) if (last_idx + i) < len(self)]
            last_idx += fold_size
            if len(fold_idxs) == num_of_splits:
                fold_idxs[-1].extend(cur_fold_idxs)
            else:
                fold_idxs.append(cur_fold_idxs)

        return fold_idxs


    def cross_val(
        self,
        num_of_splits : int = 5
    ) -> Dict[str, Self]:

        cross_val_idxs = self.__get_cross_val_idxs(num_of_splits=num_of_splits)
     
        for idx, cur_val_fold in enumerate(cross_val_idxs):
            train_idxs = []
            for fold_idx in range(len(cross_val_idxs)):
                if fold_idx != idx:
                    train_idxs.extend(cross_val_idxs[fold_idx])
            yield {
                "train" : self.subset(train_idxs),
                "val" : self.subset(cur_val_fold)
            }
        
#TODO: write tests

class InvalidShapeException(Exception):
    pass

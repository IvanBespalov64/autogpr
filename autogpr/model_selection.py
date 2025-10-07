from typing import List, Dict, Tuple, Callable, Union, Self
from dataclasses import dataclass
from itertools import product
import multiprocessing
import psutil
from tqdm import tqdm

import numpy as np
import gpflow

from .base import BaseModel, BaseMetric
from .data import TabularData
from .metrics import NegMeanStdMetric, NegMSEMetric, R2Metric
from .gpr_model import GPRModel, GPRParams
from .pipeline import Pipeline
from .scalers import ScalerParams
from .lasso import LassoModel
from .xgboost import XGBoostModel


@dataclass
class ModelSelectionConfig:
    """
        Default config for model selction
        Fields:
            data : train data
            metrics : list of metrics to compute, given order of importance
            num_of_splits : number of cv folds
            n_jobs : number of processes for cv
            scalers_to_ues : list of scalers' ids from autogpr.scaler.ScalerParams
    """
    data : TabularData
    metrics : Tuple[BaseMetric]
    num_of_splits : int = 5
    n_jobs : int = -1
    scalers_to_use : Tuple[str] = (
        "none",
        "standard"
    )
    nan_value : float = -1e9

@dataclass
class GPRSelectionConfig(ModelSelectionConfig):
    """
        Config for GPRModel selection
        Fields:
            max_num_of_kernels : number of kernels in single model
            use_products : whether to use products of kernels during selection
            use_sums : whether to use sums of kernels during selection
            kernels_to_exclude : list of kernels' keys not to use
            force_add_white_kernel : if true - adds gpflow.kerenls.White
                                     to all kernels
            white_noise_level : variance of white kernel
    """

    metrics : Tuple[BaseMetric] = (
        R2Metric(),
        NegMSEMetric(),
        NegMeanStdMetric()
    )
    max_num_of_kernels : int = 3
    use_products: bool = True
    use_sums: bool = True
    kernels_to_exclude : Tuple[gpflow.kernels.Kernel] = (
        "matern32",
        "matern52"
    )
    force_add_white_kernel : bool = False
    white_noise_level : Union[float, None] = None

    def __post_init__(
        self
    ) -> None:
        if self.force_add_white_kernel and (self.white_noise_level is None):
            raise ValueError("Set force_add_white_kernel but white_noise_level is None")
        if (self.white_noise_level is not None) and (self.white_noise_level < 0):
            raise ValueError("white_noise_level should be positive!")
        if not (self.use_products or self.use_sums):
            raise ValueError("use_products and use_sums are both set to False")
    
    @classmethod
    def get_faster_config(
        cls,
        data : TabularData
    ) -> Self:
        return cls(
            data=data,
            max_num_of_kernels=2,
            use_products=False,
        )

    @classmethod
    def get_fuller_config(
        cls,
        data : TabularData
    ) -> Self:
        return cls(
            data=data,
            max_num_of_kernels=3,
            kernels_to_exclude=("matern52",),
            white_noise_level=0.01
        )


@dataclass
class LassoSelectionConfig(ModelSelectionConfig):
    alpha_values : Tuple[float] = (0.1, 1., 10)

    metrics : Tuple[BaseMetric] = (
        R2Metric(),
        NegMSEMetric(),
    )

    def __post_init__(
        self
    ) -> None:
        if any([cur < 0 for cur in self.alpha_values]):
            raise ValueError("Alpha should be non-negative")
  
@dataclass
class XGBoostRegressorSelectionConfig(ModelSelectionConfig):
    n_estimators_values: Tuple[int] = (10, 100, 1000)
    max_depth_values: Tuple[int] = (4, 6, 8)

    metrics : Tuple[BaseMetric] = (
        R2Metric(),
        NegMSEMetric(),
    )

    def __post_init__(
        self
    ) -> None:
        if any([cur < 0 for cur in self.n_estimators_values]):
            raise ValueError("Number of trees should be non-negative")
        if any([cur < 0 for cur in self.max_depth_values]):
            raise ValueError("Maximum depth should be non-negative")


class ModelRanker:
    def __init__(
        self,
        metrics : Tuple[BaseMetric],
        aggregation_func : Callable[[List[float]], float] = np.mean
    ) -> None:
        """
            Class for model ranking by defined metrics
            Args:
                metrics : list of metrics given in order of 
                          importance
                aggregate_func : function to aggregate metrics
                          from different folds
        """
        
        self.metrics = metrics
        self.aggregation_func = aggregation_func

    def compute_metrics(
        self,
        predicted_values : Dict[str, TabularData], 
        true_values : TabularData
    ) -> Dict[str, Tuple[float, ...]]:
        """
            Compute required metrics
            Args:
                predicted_values : dict, where key - model id,
                                   value - predicted_model_values
            Returns:
                dict, where key - model id and value - model scores
        """

        return { 
            key : tuple(
                metric(
                    predicted_values=cur_predicted_values,
                    true_values=true_values
                ) for metric in self.metrics
            ) for key, cur_predicted_values in predicted_values.items()
        }

    def aggregate_cross_val_metrics(
        self,
        computed_scores : List[Dict[str, Tuple[float, ...]]],
    ) -> Dict[str, Tuple[float, ...]]:
        """
            Aggregates metrics from cross validation folds
            Args:
                computed_scores : list of scores from self.compute_metrics
                aggregation_func : aggregation function (default - mean)
            Returns:
                self.compute_metrics style aggregated scores
        """
        
        if len(computed_scores) == 0:
            raise ValueError("computed_scores expected to be non-empyty")
        
        model_ids = computed_scores[0].keys()
        for cur_scores in computed_scores:
            if model_ids != cur_scores.keys():
                raise ValueError("all scores in computed_scores should have same keys")

        aggregated_metrics = {key : [] for key in model_ids}
        
        for metric_idx in range(len(self.metrics)):
            metric_values = {key : [] for key in model_ids}
            for cur_fold in computed_scores:
                for key, metrics in cur_fold.items():
                    metric_values[key].append(metrics[metric_idx])
            for key in model_ids:
                aggregated_metrics[key].append(self.aggregation_func(metric_values[key]))

        return aggregated_metrics

    def order_models(
        self,
        predicted_values : Union[Dict[str, TabularData], List[Dict[str, TabularData]]],
        true_values : Union[TabularData, List[TabularData]]
    ) -> List[str]:
        """
            Sorts models by their performance
            Args:
                predicted_values : dict, where key - model id,
                                   value - predicted_model_values
                                   or list of this dicts
                true_values : true_values or list of true_values
                              for each fold
            Returns:
                list of model_ids, ordered by their performance
                from the best to the worst
        """
    
        if isinstance(predicted_values, list) and (not isinstance(true_values, list)):
            raise ValueError("If prdiction_values given folded, true_values expects to be a list")

        if (not isinstance(predicted_values, list)) and isinstance(true_values, list):
            raise ValueError("If true_values given folded, predicted_values expects to be a list")

        if isinstance(predicted_values, list):
            model_scores = self.aggregate_cross_val_metrics(
                computed_scores=[
                    self.compute_metrics(
                        predicted_values=cur_predicted,
                        true_values=true_values[idx]
                    ) for idx, cur_predicted in enumerate(predicted_values)
                ],
            )
        else:
            model_scores = self.compute_metrics(
                predicted_values=predicted_values,
                true_values=true_values
            )
        return sorted(model_scores.keys(), key=lambda x: model_scores[x], reverse=True)

class ModelSelector:
    def __init__(
        self,
        config : ModelSelectionConfig
    ) -> None:
        """
            Performs model selection
            Args:
                config : config with current selector properties
        """
        self.data = config.data
        self.ranker = ModelRanker(metrics=config.metrics)
        self.num_of_splits = config.num_of_splits
        self.n_jobs = config.n_jobs
        self.nan_value = config.nan_value

    def fit_and_score(
        self,
        args: Tuple[Tuple[str, BaseModel], Tuple[int, Dict[str, TabularData]]]
    ) -> Tuple[int, Dict[str, Tuple[float, ...]]]:
        """
            Performs fit and score on a single CV fold for one model
            Args:
                args : tuple in the format (model_id, model, fold_id, fold)
            Returns:
                fold_id and metrics computed for the model on a CV fold
        """
        (key, model), (fold_id, fold) = args
        predicted_values = {
            key: model.copy().fit(fold["train"]).predict(fold["val"])
        }
        return (fold_id, self.ranker.compute_metrics(predicted_values, fold["val"]))

    def select_best_model_id(
        self,
        models : Dict[str, BaseModel]
    ) -> Tuple[str, Tuple[float]]:
        """
            Select best model and return its id
            Args:
                models : dict, where key - model id,
                        value - initialized model
            Returns:
                id of the best model and aggregated scores
        """

        arguments = product(models.items(), enumerate(self.data.cross_val(self.num_of_splits)))

        computed_scores_dict = dict()

        n_processes = psutil.cpu_count(logical=False)
        
        if self.n_jobs < 0:
            if n_processes + 1 + self.n_jobs < 1:
                raise ValueError(f"Invalid n_jobs. Given {self.n_jobs}, but cpu_count is {n_processes}")
            else:
                n_processes = n_processes + 1 + self.n_jobs
        else:
            if self.n_jobs == 0:
                raise ValueError("Invalid n_jobs. Given 0 n_jobs, expects at least 1")
            elif self.n_jobs > n_processes:
                raise ValueError(f"Invalid n_jobs. Given {self.n_jobs}, but cpu_count is {n_processes}")
            else:
                n_processes = self.n_jobs
        
        with multiprocessing.get_context('spawn').Pool(processes=n_processes) as pool:
            for fold_id, computed_score in tqdm(pool.imap_unordered(self.fit_and_score, arguments)):
                computed_scores_dict[fold_id] = computed_scores_dict.get(fold_id, dict())
                computed_scores_dict[fold_id].update(computed_score)

        model_scores = self.ranker.aggregate_cross_val_metrics(
            computed_scores=list(computed_scores_dict.values())
        )
        
        ordered_models = sorted(model_scores.keys(), key=lambda x: self.mask_nan_values(model_scores[x]), reverse=True)
        
        return ordered_models[0], model_scores[ordered_models[0]]

    def mask_nan_values(
        self,
        x : List[float]
    ) -> List[float]:
        return [i if not np.isnan(i) else self.nan_value for i in x]

    def get_best_model(
        self,
        models : Dict[str, BaseModel],
        return_scores : bool = False
    ) -> Union[BaseModel, Tuple[BaseModel, Tuple[float]]]:
        """
            Selects the best model from `self.select_best_model_id`
            and trains it one whole `self.data`
            Args:
                models: dict of models
                return_scores: whether or not to return a scores
            Returns:
                trained best model and scores (if return_scores)
        """
        best_model_id, scores = self.select_best_model_id(models=models)
        print(f"best model id is {best_model_id}")

        best_model = models[best_model_id].copy().fit(self.data)

        if return_scores:
            return best_model, scores
        return best_model

class AutoGPRModel:
    def __init__(
        self,
        config : GPRSelectionConfig
    ) -> None:
        """
            Defines automatically the best GPR model
            Args:
                config : config of model selection
        """
        self.data = config.data
        self.metrics = config.metrics
        self.num_of_splits = config.num_of_splits
        self.max_num_of_kernels = config.max_num_of_kernels
        self.use_sums = config.use_sums
        self.use_products = config.use_products
        
        self.allowed_kernels = list(GPRParams.kernels.keys())
        self.standalone_kernels = GPRParams.standalone_kernels.copy()

        if config.kernels_to_exclude:
            for exclude_kernel in config.kernels_to_exclude:
                self.allowed_kernels.remove(exclude_kernel)
                self.standalone_kernels.remove(exclude_kernel)

        self.force_add_white_kernel = config.force_add_white_kernel
        self.white_noise_level = config.white_noise_level

        self.scalers_to_use = config.scalers_to_use

        self.model_selector = ModelSelector(config=config)

    def generate_next_kernel(
        self,
        prefix_str : str = "",
        prefix_kernel : gpflow.kernels.Kernel = None,
        depth : int = 0
    ) -> Tuple[str, gpflow.kernels.Kernel]:
        """
            Generates all possible sum combinations of kernels
            Args:
                prefix_str : current kernel's key
                prefix_kernel : current kernel
                depth : number of currently collected kernels
            Yields:
                next kernel's key and the kernel
        """

        if depth == self.max_num_of_kernels:
            yield (prefix_str, prefix_kernel) 
        elif depth == 0:
            for first_kernel_key in self.standalone_kernels:
                if self.use_sums:
                    yield (
                        first_kernel_key if len(prefix_str) == 0 else prefix_str+"+"+first_kernel_key, 
                        GPRParams.kernels[first_kernel_key]() if prefix_kernel is None else prefix_kernel+GPRParams.kernels[first_kernel_key]()
                    )
                    yield from self.generate_next_kernel(
                        prefix_str=first_kernel_key if len(prefix_str) == 0 else prefix_str+"+"+first_kernel_key,
                        prefix_kernel=GPRParams.kernels[first_kernel_key]() if prefix_kernel is None else prefix_kernel+GPRParams.kernels[first_kernel_key](),
                        depth=depth+1
                    )
                if self.use_products:
                    yield (
                        first_kernel_key if len(prefix_str) == 0 else prefix_str+"*"+first_kernel_key,
                        GPRParams.kernels[first_kernel_key]() if prefix_kernel is None else prefix_kernel*GPRParams.kernels[first_kernel_key]()
                    )
                    yield from self.generate_next_kernel(
                        prefix_str=first_kernel_key if len(prefix_str) == 0 else prefix_str+"*"+first_kernel_key,
                        prefix_kernel=GPRParams.kernels[first_kernel_key]() if prefix_kernel is None else prefix_kernel*GPRParams.kernels[first_kernel_key](),
                        depth=depth+1
                    )
        else:
            for kernel_key in self.allowed_kernels:
                #TODO: rewrite when product also added
                if kernel_key in prefix_str:
                    continue
                if self.use_sums:
                    yield (
                        prefix_str+"+"+kernel_key,
                        prefix_kernel+GPRParams.kernels[kernel_key]()
                    )
                    yield from self.generate_next_kernel(
                        prefix_str=prefix_str+"+"+kernel_key,
                        prefix_kernel=prefix_kernel+GPRParams.kernels[kernel_key](),
                        depth=depth+1
                    )
                if self.use_products:
                    yield (
                        prefix_str+"*"+kernel_key,
                        prefix_kernel*GPRParams.kernels[kernel_key]()
                    )
                    yield from self.generate_next_kernel(
                        prefix_str=prefix_str+"*"+kernel_key,
                        prefix_kernel=prefix_kernel*GPRParams.kernels[kernel_key](),
                        depth=depth+1
                    )

    def fit(
        self,
        return_scores : bool = False
    ) -> Union[BaseModel, Tuple[BaseModel, Tuple[float]]]:
        """
            Selects the best model from formed by passed alpha values
            Args:
                return_scores: whether or not to return a scores
            Returns:
                selected model and scores (if return_scores)
        """
        if self.force_add_white_kernel:
            kernels = {
                key : kernel
                for key, kernel in self.generate_next_kernel(
                    prefix_str="white",
                    prefix_kernel=gpflow.kernels.White(variance=self.white_noise_level)
                )
            }
        elif self.white_noise_level is not None:
            kernels = {
                **{
                    key : kernel
                    for key, kernel in self.generate_next_kernel(
                        prefix_str="white",
                        prefix_kernel=gpflow.kernels.White(variance=self.white_noise_level)
                    )
                },
                **{
                    key : kernel
                    for key, kernel in self.generate_next_kernel()
                }
            }
        else:
            kernels = {
                key : kernel
                for key, kernel in self.generate_next_kernel()
            }

        models = {}

        for key, kernel in kernels.items():
            for scaler_key in self.scalers_to_use:
                if scaler_key == "none":
                    models[key] = Pipeline(models=[GPRModel(kernel=kernel)])
                else:
                    models[scaler_key+"_scaler+"+key] = Pipeline(
                        models=[
                            ScalerParams.scalers[scaler_key](),
                            GPRModel(kernel=kernel)
                        ]
                    )
        
        return self.model_selector.get_best_model(
            models=models,
            return_scores=return_scores
        )

class AutoLassoModel:
    def __init__(
        self,
        config : LassoSelectionConfig
    ) -> None:
        """
            Defines automatically the best Lasso model
            Args:
                config : config of model selection
        """
        self.data = config.data
        self.metrics = config.metrics
        self.num_of_splits = config.num_of_splits

        self.scalers_to_use = config.scalers_to_use

        self.alpha_values = config.alpha_values

        self.model_selector = ModelSelector(config=config)

    def fit(
        self,
        return_scores : bool = False
    ) -> Union[BaseModel, Tuple[BaseModel, Tuple[float]]]:
        """
            Selects the best model from formed by generated kernels
            Args:
                return_scores: whether or not to return a scores
            Returns:
                selected model and scores (if return_scores)
        """
        
        models = {}

        for alpha in self.alpha_values:
            key = f"lasso(alpha={alpha})"
            for scaler_key in self.scalers_to_use:
                if scaler_key == "none":
                    models[key] = Pipeline(models=[LassoModel(alpha=alpha)])
                else:
                    models[scaler_key + "+" + key] = Pipeline(
                        models=[
                            ScalerParams.scalers[scaler_key](),
                            LassoModel(alpha=alpha)
                        ]
                    )

        return self.model_selector.get_best_model(
            models=models,
            return_scores=return_scores
        )


class AutoXGBRegressorModel:
    def __init__(
        self,
        config : XGBoostRegressorSelectionConfig
    ) -> None:
        """
            Defines automatically the best XGBoostRegressor model
            Args:
                config : config of model selection
        """
        self.data = config.data
        self.metrics = config.metrics
        self.num_of_splits = config.num_of_splits

        self.n_estimators_values = config.n_estimators_values
        self.max_depth_values = config.max_depth_values

        self.model_selector = ModelSelector(config=config)

    def fit(
        self,
        return_scores : bool = False
    ) -> Union[BaseModel, Tuple[BaseModel, Tuple[float]]]:
        """
            Selects the best model from formed by maximum depth and number of estimators
            Args:
                return_scores: whether or not to return a scores
            Returns:
                selected model and scores (if return_scores)
        """

        models = {}

        for n_estimators in self.n_estimators_values:
            for max_depth in self.max_depth_values:
                key = f"XGBoostRegressor(n_estimators={n_estimators}, max_depth={max_depth})"
                models[key] = Pipeline(
                    models=[XGBoostModel(
                        n_estimators=n_estimators, max_depth=max_depth
                    )]
                )

        return self.model_selector.get_best_model(
            models=models,
            return_scores=return_scores
        )

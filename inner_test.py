import pandas as pd
import numpy as np
import gpflow

from autogpr.scalers import MinMaxScaler, StandardScaler
from autogpr.data import TabularData
from autogpr.gpr_model import GPRModel
from autogpr.metrics import NegMeanStdMetric, NegMSEMetric, NegMAEMetric, R2Metric
from autogpr.model_selection import ModelRanker, ModelSelector, GPRSelectionConfig, AutoGPRModel
from autogpr.pipeline import Pipeline

X = np.arange(20).reshape(10, 2)

y = np.mean(X, axis=1)

print("---Creating TabularData!")
data = TabularData.from_numpy(X=X, y=y)
print(data)
print("---Created!")

print("---Collecting subset with idxs 0, 3, 1")
print(data.subset([0, 3, 1]))
print("---Collected!")

print("---Performing cross validation split on 5 folds")
for cur in data.cross_val(num_of_splits=5):
    print(cur)
print("---Performed!")

print("---Testing MinMaxScaler")
print(MinMaxScaler().fit_transform(data))
print("---Testing StandardScaler")
print(StandardScaler().fit_transform(data))
print("---Scalers' test passed!")

X_test = np.arange(20, 40).reshape(10, 2)
y_test = np.mean(X_test, axis=1)
test_data = TabularData.from_numpy(X=X_test, y=y_test)
print(test_data)

print("---Creating, fitting and predicting with model")
model = GPRModel().fit(data)
print(model)
predictions = model.predict(test_data)
print(predictions)
print("---Model predicted!")


print("---Testing neg mean std metric")
print(NegMeanStdMetric()(predicted_values=predictions))
print("---Testing neg mse metric")
print(NegMSEMetric()(predicted_values=predictions, true_values=test_data))
print("---Testing neg mae metric")
print(NegMAEMetric()(predicted_values=predictions, true_values=test_data))
print("---Testing r2 metric")
print(R2Metric()(predicted_values=predictions, true_values=test_data))
print("---Metric tests completed!")

model_2 = GPRModel(kernel=gpflow.kernels.Constant()).fit(data)
predictions_2 = model_2.predict(test_data)

print("---Ranking models!")
ranker = ModelRanker(metrics=(
    R2Metric(),
    NegMSEMetric(),
    NegMeanStdMetric()
))
print(ranker.order_models(
    predicted_values={
        "model_1" : predictions,
        "model_2" : predictions_2,
    }, 
    true_values=test_data
))
print("---Ranking completed!")

print("---Aggregating scores")
print(predictions)
print(predictions_2)

print(ranker.aggregate_cross_val_metrics(computed_scores=[
    {
        "model_1" : (0, 1, 2),
        "model_2" : (3, 4, 5)
    },
    {
        "model_1" : (1, 2, 3),
        "model_2" : (4, 5, 6)
    }
]))
print("---Aggregation completed!")

print("---ModelSelector testing")
if __name__ == '__main__':
    model_selector = ModelSelector(config=GPRSelectionConfig(data=data))
    print(model_selector.select_best_model_id({
        "model_1" : model,
        "model_2" : model_2
    }))
print("---ModelSelector test completed!")

print("---Auto model selection")
if __name__ == '__main__':
    auto_model = AutoGPRModel(
        config=GPRSelectionConfig(
            data=data, 
            max_num_of_kernels=2,
            num_of_splits=4
        )
    ).fit()
    print(auto_model.predict(test_data=test_data))
    print(R2Metric()(
        predicted_values=auto_model.predict(test_data=test_data),
        true_values=test_data
    ))
print("---Auto model fitted and evaluated!")

print("---Pipeline testing")
pipe = Pipeline(models=[StandardScaler(), GPRModel()])
preds = pipe.fit(data).predict(test_data)
print(preds)
print(R2Metric()(
    predicted_values=preds,
    true_values=test_data
))
print("---Pipeline test completed!")

print("---Pandas TabularData testing")

print(
    TabularData.from_pandas(
        X=pd.DataFrame(
            {
                'a' : [1, 2, 3],
                'b' : [4, 5, 6]
            },
        ),
        y=pd.Series(
            [2.5, 3.5, 4.5]
        )
    )
)
print("---Pandas TabularData test completed!")

print("---All tests passed!")

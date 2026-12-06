# Deep Learning with PyTorch

My notebooks from the deep learning part of the AI Engineering course (JET Academy), written in PyTorch.

## first_dl_code.ipynb: California Housing, line vs network vs deep network

Predicting the median house value of a California district (in $100,000s) from 8 features.

What is inside:

- A `Dense` layer as an `nn.Module` (linear + activation)
- Train / validation / test split (56 % / 14 % / 30 %), `StandardScaler` fitted on the training part only
- Mini-batches with shuffling (`generate_batches`, batch size 32)
- `train_batch`: forward, MSE loss, backward
- A `Trainer` class: SGD, epochs, validation every 10 epochs, early stopping that restores the best weights
- Three models trained with the same settings (SGD, lr 0.01, 50 epochs) and compared on the test set

| Model | Hidden layers | Parameters | Test MAE | Test RMSE |
|---|---|---|---|---|
| line | 0 | 9 | 0.537 | 0.732 |
| network | 1 × 13 (sigmoid) | 131 | **0.454** | **0.636** |
| deep | 2 × 13 (sigmoid) | 313 | 0.455 | 0.640 |

An MAE of 0.454 means about $45,000 off per district on average.

Takeaways:

- One hidden layer beats the linear model by about 15 % (MAE).
- A second hidden layer does not help on this data.
- With lr = 0.1 the linear model diverged (loss went to `inf`); lr = 0.01 fixed it.

## Run

```
pip install torch scikit-learn
```

Open the notebook and run all cells. The dataset is downloaded by `fetch_california_housing()`.

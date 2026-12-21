# Learning PyTorch: From Tensors to LSTM

My notebooks from learning deep learning with PyTorch. I started with tensors and autograd, built ANN and CNN image classifiers on Fashion-MNIST, then made a basic Q&A system with an RNN and a next word predictor with an LSTM.

## Notebooks (suggested order)

### 1. PyTorch fundamentals
| Notebook | What I practised |
|---|---|
| `tensors_pytorch.ipynb` | Creating tensors, data types, math and matrix operations, reshaping, NumPy conversion, GPU |
| `AutoGrad.ipynb` | Automatic differentiation, manual vs. autograd gradients, clearing and disabling gradients |
| `training_pipeline.ipynb` | A training loop written by hand (breast cancer dataset) |
| `NN_module.ipynb` | `nn.Module`, `nn.Sequential`, built-in loss functions and optimizers |
| `Dataset and DataLoader.ipynb` | Custom `Dataset` class and mini-batching |
| `Improved_training_Pipeline.ipynb` | The same pipeline rebuilt with `Dataset` and `DataLoader` |

### 2. ANN and CNN on Fashion-MNIST
| Notebook | What I practised |
|---|---|
| `ANN.ipynb` | First fully connected network (784 → 128 → 64 → 10) on a small subset |
| `ANN_GPU_Optimized.ipynb` | GPU training with batch normalization, dropout and weight decay |
| `Hyperparameter_Tune_ANN.ipynb` | Hyperparameter search with Optuna |
| `CNN_PyTorch.ipynb` | CNN with two convolution blocks and a classifier head |
| `CNN_Hyperparameter_tune.ipynb` | Data augmentation and Optuna search for a CNN |
| `Transfer_Learning.ipynb` | Pretrained VGG16 with frozen convolution layers and a new classifier |

### 3. Sequence models
| Notebook | Project |
|---|---|
| `RNN.ipynb` | **Basic Q&A system.** Embedding → RNN → Linear, trained on 90 question and answer pairs. Predicts a one-word answer. |
| `LSTM-pyTorch.ipynb` | **Next word predictor.** Embedding → LSTM → Linear, trained on course FAQ text (311-token vocabulary). |

## Results

| Model | Accuracy | Measured on |
|---|---|---|
| ANN | 83.25% | 20% hold-out, small subset |
| ANN with regularization | 88.33% (train 93.25%) | 20% hold-out |
| ANN with Optuna | 89.18% | Best of 10 trials |
| CNN | 85.74% (train 100%) | 20% hold-out, 2,839 images |
| CNN with Optuna | 92.23% | Best of 50 trials |
| VGG16 transfer learning | 81.91% | 20% hold-out, 31,699 rows |
| LSTM next word predictor | 92.89% | Training data only |

These runs use different amounts of data, so they are not a like-for-like comparison. The Optuna scores come from the same split used to pick the settings, so they are likely optimistic.

## Setup

```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib nltk optuna torchinfo jupyter
jupyter notebook
```

A GPU is recommended for the CNN, Optuna and transfer learning notebooks (Google Colab works). Some notebooks expect a GPU and need changes to run on CPU.

### Datasets
The CSV files are not included. Place them where each notebook reads them, or update the path.

- `fashion-mnist_train.csv` and `fmnist_small.csv`: Fashion-MNIST in CSV form
- `100_Unique_QA_Dataset.csv`: Q&A pairs for the RNN
- Breast cancer data: loaded directly from a GitHub URL
- LSTM text: written inside the notebook

## What I learned
- The full PyTorch workflow: data, model, loss, backpropagation, evaluation
- How overfitting shows up as a gap between training and test accuracy
- How CNNs, dropout, batch normalization and tuning affect a model
- How text becomes tokens, indices and embeddings
- How RNNs and LSTMs handle sequences

## Limitations and next steps
- Use a separate validation set for hyperparameter tuning
- Retrain the image models on the same full dataset to compare them fairly
- Make the Q&A system answer only "I don't know" when confidence is low (it currently also prints a guess)
- Make the LSTM tokenizer use the same lowercasing for the vocabulary and the input, so fewer words become unknown
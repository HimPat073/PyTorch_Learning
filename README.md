# Learning PyTorch: From Tensors to LSTM

A collection of notebooks from learning deep learning with PyTorch. The projects move from tensor operations and training loops to image classifiers and sequence models.

## Repository layout

```text
.
├── data/                         # Local datasets used by the notebooks
├── notebooks/
│   ├── fundamentals/             # Tensors, autograd, datasets and training
│   ├── computer-vision/          # ANN, CNN and transfer learning
│   └── sequence-models/          # RNN question answering and LSTM text
├── src/pytorch/                  # Python package source
├── .github/                      # GitHub configuration
├── pyproject.toml
└── README.md
```

## Learning path

### 1. PyTorch fundamentals

| Notebook | What I practised |
|---|---|
| [`tensors_pytorch.ipynb`](notebooks/fundamentals/tensors_pytorch.ipynb) | Creating tensors, data types, math, reshaping, NumPy conversion and GPU use |
| [`AutoGrad.ipynb`](notebooks/fundamentals/AutoGrad.ipynb) | Automatic differentiation, gradients and gradient control |
| [`training_pipeline.ipynb`](notebooks/fundamentals/training_pipeline.ipynb) | A hand-written training loop with the breast cancer dataset |
| [`NN_module.ipynb`](notebooks/fundamentals/NN_module.ipynb) | `nn.Module`, `nn.Sequential`, losses and optimizers |
| [`Dataset and DataLoader.ipynb`](notebooks/fundamentals/Dataset%20and%20DataLoader.ipynb) | Custom datasets and mini-batching |
| [`Improved_training_Pipeline.ipynb`](notebooks/fundamentals/Improved_training_Pipeline.ipynb) | Rebuilding the training pipeline with `Dataset` and `DataLoader` |

### 2. ANN and CNN on Fashion-MNIST

| Notebook | What I practised |
|---|---|
| [`ANN.ipynb`](notebooks/computer-vision/ANN.ipynb) | Fully connected network (784 → 128 → 64 → 10) |
| [`ANN_GPU_Optimized.ipynb`](notebooks/computer-vision/ANN_GPU_Optimized.ipynb) | GPU training, batch normalization, dropout and weight decay |
| [`Hyperparameter_Tune_ANN.ipynb`](notebooks/computer-vision/Hyperparameter_Tune_ANN.ipynb) | Hyperparameter search with Optuna |
| [`CNN_PyTorch.ipynb`](notebooks/computer-vision/CNN_PyTorch.ipynb) | CNN with convolution blocks and a classifier head |
| [`CNN_Hyperparameter_tune.ipynb`](notebooks/computer-vision/CNN_Hyperparameter_tune.ipynb) | Data augmentation and Optuna search for a CNN |
| [`Transfer_Learning.ipynb`](notebooks/computer-vision/Transfer_Learning.ipynb) | VGG16 transfer learning with a new classifier |

### 3. Sequence models

| Notebook | Project |
|---|---|
| [`RNN.ipynb`](notebooks/sequence-models/RNN.ipynb) | Basic Q&A system trained on question and answer pairs |
| [`LSTM-pyTorch.ipynb`](notebooks/sequence-models/LSTM-pyTorch.ipynb) | Next-word predictor trained on course FAQ text |

### 4. Tokenization

| Notebook | What I practised |
|---|---|
| [`Tokenization.ipynb`](Tokenization.ipynb) | Basic word tokenization with NLTK, text cleaning and normalization, and inspecting the pre-tokenizer from Hugging Face `bert-base-uncased` |
| [`BPE_Algorithm.ipynb`](BPE_Algorithm.ipynb) | Building a small Byte-Pair Encoding tokenizer using the pre-tokenizer from Hugging Face GPT-2 |
| [`WordPiece_tokenization.ipynb`](WordPiece_tokenization.ipynb) | Building a small WordPiece tokenizer using the pre-tokenizer from Hugging Face BERT |
| [`miniWordPiece%20%26%20BPE.ipynb`](miniWordPiece%20%26%20BPE.ipynb) | Training WordPiece and BPE tokenizers with Hugging Face `tokenizers` on WikiText-2 |

#### How the algorithms work

Tokenization turns text into pieces that a model can look up in a vocabulary. The notebooks explore normalization and pre-tokenization first, then learn subword vocabularies so words can be represented with reusable pieces.

- **BPE:** Start with characters as tokens, count adjacent token pairs across the corpus, and repeatedly merge the most frequent pair. Each merge adds a token to the vocabulary. At inference time, apply the learned merges to pre-tokenized text.
- **WordPiece:** Start with characters, marking continuation pieces with the `##` prefix. Score adjacent pairs by pair frequency relative to the frequencies of their component pieces, then merge the best-scoring pair to grow the vocabulary. To encode a word, greedily take the longest vocabulary piece from the beginning; prefix the remaining text with `##` and continue. If a piece cannot be found, return `[UNK]`.

The manual BPE and WordPiece notebooks use small example corpora and target vocabularies of 50 and 70 tokens respectively to make the merge process visible. The `miniWordPiece & BPE` notebook trains both algorithms with Hugging Face's `tokenizers` library on WikiText-2 using a target vocabulary size of 25,000. The examples use the corresponding GPT-2 or BERT pre-tokenizer conventions; they are learning implementations, not replacements for the full pretrained tokenizers.

## Results

| Model | Accuracy | Measured on |
|---|---:|---|
| ANN | 83.25% | 20% hold-out, small subset |
| ANN with regularization | 88.33% (train 93.25%) | 20% hold-out |
| ANN with Optuna | 89.18% | Best of 10 trials |
| CNN | 85.74% (train 100%) | 20% hold-out, 2,839 images |
| CNN with Optuna | 92.23% | Best of 50 trials |
| VGG16 transfer learning | 81.91% | 20% hold-out, 31,699 rows |
| LSTM next-word predictor | 92.89% | Training data only |

These runs use different amounts of data, so they are not directly comparable. Optuna scores come from the same split used to select settings and may be optimistic.

## Setup

Install the dependencies used across the notebooks:

```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib nltk optuna torchinfo jupyter transformers tokenizers datasets evaluate sentencepiece
jupyter notebook
```

Some notebooks benefit from a GPU; Google Colab is an option. Dataset paths in the notebooks are relative to their folders and point to `../data/`.

## Datasets

- `data/100_Unique_QA_Dataset.csv`: included Q&A pairs for the RNN
- `data/fashion-mnist_train.csv` and `data/fmnist_small.csv`: referenced by the image notebooks; download or place these files in `data/`
- Breast cancer data is loaded directly from a GitHub URL
- LSTM text is written inside the notebook

## What I learned

- The full PyTorch workflow: data, model, loss, backpropagation and evaluation
- How overfitting appears as a gap between training and test accuracy
- How CNNs, dropout, batch normalization and tuning affect a model
- How text becomes tokens, indices and embeddings
- How BPE and WordPiece build subword vocabularies, and how Hugging Face tokenizers apply them
- How RNNs and LSTMs handle sequences

## Limitations and next steps

- Use a separate validation set for hyperparameter tuning
- Retrain image models on the same full dataset for fairer comparisons
- Make the Q&A system answer only “I don't know” when confidence is low
- Use consistent lowercasing in the LSTM vocabulary and input tokenizer

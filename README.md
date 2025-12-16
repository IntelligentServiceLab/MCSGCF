# MCSGCF

Multi-View Contrastive and Similarity-Supervised Graph Collaborative Filtering for Third-Party Library Recommendation

## Environment

**Tested on:**
- Python 3.11.13
- PyTorch 2.8.0+cu128
- CUDA 12.8
- NumPy 1.26.4
- SciPy 1.16.0
- scikit-learn 1.7.1

**GPU:** RTX 5070 (12GB)

## Installation

```bash
pip install -r requirements.txt
```

### Optional: C++ Extension for Faster Sampling

To significantly speed up negative sampling (recommended for large datasets):

```bash
pip install pybind11 cppimport
```

The C++ extension in `source/` will be automatically compiled on first use. If compilation fails, the code will fall back to Python implementation.

## Usage

```bash
python main.py 
```

## Dataset Format

Place your data in `training_dataset/<dataset_name>/`:
- `TE.csv`: Training set (format: `user_id item_id1 item_id2 ...`)
- `RS.csv`: Test set (format: `user_id item_id1 item_id2 ...`)

**Dataset Source:** [MALib-Dataset](https://github.com/malibdata/MALib-Dataset)

## Key Parameters

- `--dataset`: Dataset name (default: `M8210`)
- `--embed_size`: Embedding dimension (default: `256`)
- `--batch_size`: Batch size (default: `4096`)
- `--epoch`: Training epochs (default: `800`)
- `--lr`: Learning rate (default: `0.001`)
- `--Lambda`: Jaccard debiasing strength (default: `64`)
- `--cl_reg`: Contrastive learning weight (default: `2.5e-4`)
- `--cl_temp`: Contrastive learning temperature (default: `0.25`)
- `--ssl_reg`: Implicit supervision weight (default: `5e-4`)
- `--seed`: Random seed (default: `2025`)

View all parameters: `python main.py --help`

# Di-Sparsity Graph Gaussian Mixture Model

Implementation of the Di-Sparsity Graph Gaussian Mixture Model (DiSGMM) for time-varying microscopic weight completion on road networks.

Paper: DiSGMM: A Method for Time-varying Microscopic Weight Completion on Road Networks.

## Repository Structure

The code implements DiSGMM and its ablation variants. The proposed method is implemented under the internal name `stunet` (spatiotemporal U-net), and the HTT dataset is named `HW`.

- `main.py`: entry point for training and evaluation.
- `data.py`: dataset loading and preprocessing of samples, road network partition, and histograms.
- `dataloader.py`: sliding window dataset and batching.
- `models/`: model components. DiSGMM is composed of `PortionMasker`, `TransformerAggregator` (sparsity-aware dynamic embedding), `STUnetPredictor` (spatiotemporal U-net with global residual connections), and `FFNGaussianMixtureModel` (learnable Gaussian mixture model).
- `losses/`, `metrics/`, `trainers/`: training objectives, evaluation metrics (likelihood and CRPS), and the training and evaluation loops.
- `configs/`: experiment configurations in JSON. `preprocess/` holds the preprocessing configs, `stunet/full/` holds the full model per dataset and missing rate, and `stunet/comp/` holds the ablation variants.
- `sample/`: small example datasets and the data preparation notebook.

The ablation configs under `stunet/comp/` map to the paper as `hw_sparsity` for -Sparsity, `hw_inherent` for -Static, `hw_sip` for -DS, and `hw_globalres` for -Global Res.

## Getting Started

0. Optional: create a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
```

1. Install the dependencies. The `torch-scatter` package must match the installed PyTorch and CUDA versions.

```bash
pip install -r requirements.txt
```

2. Place a dataset HDF5 file under `./data` and set the dataset `name` in the config to the file name without the extension. To use the included example datasets, set the dataset `data_dir` to `./sample` and `name` to `HW_small` or `CD_small`.

3. Preprocess a dataset.

```bash
python data.py -c preprocess/HW
```

4. Train and evaluate a model. The example below runs the full DiSGMM model on HTT with a 50 percent missing rate.

```bash
python main.py -c stunet/full/hw_0.5 --cuda 0
```

Run an ablation in the same way, for example `python main.py -c stunet/comp/hw_sparsity --cuda 0`.


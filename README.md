## Attention-based Hybrid Deep Learning Framework for UHP Geopolymer Concrete

This repository contains an attention-based hybrid deep learning framework for modeling the compressive strength of ultra-high-performance geopolymer concrete using tabular mix-design and age information.


### Repository Structure

- **`config.py`**: Global configuration (random seeds, device, plotting style).
- **`data.py`**: Data loading and preprocessing utilities, including correlation analysis.
- **`models.py`**: Deep learning architectures (MLP, CNN, LSTM, TabFPN, CNN–LSTM–Attention, CNN–LSTM–FeatureMaskAttention).
- **`training.py`**: Cross-validation training loop, evaluation, visualization, and CLI entry point.
- **`requirements.txt`**: Python dependencies.

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Expected Data Format

The framework expects a CSV file with the following columns (case-insensitive names or their short forms are supported):

- `Strength` or `SC`: Compressive strength (MPa), target variable
- `Age`: Curing age (days)
- `Cement` or `Cem`
- `Blast Furnace Slag` or `GGBS`
- `Fly Ash` or `FA`
- `Water` or `W`
- `Superplasticizer` or `SP`
- `Coarse Aggregate` or `Cag`
- `Fine Aggregate` or `Fag`

Place your dataset at, for example:

- `data/concrete_data.csv`

and pass the path to the main entry function or via the command line.

### Usage

Run the comprehensive 5-fold cross-validation analysis:

```bash
python training.py --data-path data/concrete_data.csv
```

This will:

- Perform correlation analysis and save a triangular correlation heatmap.
- Train 6 deep models under 5-fold cross-validation.
- Generate comparison plots (R², error metrics, training curves).
- Print a comprehensive cross-validation summary, including significance tests.

### Models Implemented

- **MLP**: Multi-layer perceptron with batch normalization and dropout.
- **CNN**: 1D convolutional network with adaptive average pooling.
- **LSTM**: Bidirectional LSTM with projected tabular input.
- **TabFPN**: Tabular feature pyramid network with bottom-up and top-down pathways.
- **CNN–LSTM–Attention**: CNN features, LSTM sequence modeling, multi-head self-attention.
- **CNN–LSTM–FeatureMaskAttention**: CNN + LSTM combined with a feature-wise random masking attention mechanism.

### Reproducibility

- Fixed random seed (default: `2025`) for NumPy, Python, and PyTorch.
- Deterministic CuDNN configuration (where supported).

### Citation

If you use this framework in your research, please cite:

```bibtex
@article{XU2026109288,
  title   = {Attention-based hybrid deep learning framework for modelling the compressive strength of ultra-high-performance geopolymer concrete},
  journal = {Results in Engineering},
  volume  = {29},
  pages   = {109288},
  year    = {2026},
  issn    = {2590-1230},
  doi     = {https://doi.org/10.1016/j.rineng.2026.109288},
  url     = {https://www.sciencedirect.com/science/article/pii/S2590123026003294},
  author  = {Minggang Xu and Xihai Tang and Jian Sun and Chong Li and Jonglong Su and Zhixiang Lu}
}
```



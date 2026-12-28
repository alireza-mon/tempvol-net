# TempVol-Net

PyTorch training and benchmarking script (`train_volnet.py`) for forecasting 5-day annualized realized volatility using a multimodal **BiLSTM + Multi-Head Temporal Self-Attention** architecture (`TempVolNet`).

## What's Inside
- `train_volnet.py`: End-to-end pipeline covering data download, sequence scaling, baseline comparisons, training, evaluation, and checkpoint saving.

## Data & Features
- **Primary source:** Historical daily data via `yfinance` (`2018-01-01` to `2026-01-01`) for `NVDA`, `TSLA`, `AMD`, `AAPL`, `MSFT`, `AMZN`, `META`, `GOOGL`, `NFLX`, `INTC`, and `^VIX`.
- **Fallback:** Synthetic GARCH-like sequences if `yfinance` fails or is unavailable.
- **Features (6):** `log_ret`, `abs_ret`, `hl_spread`, `attention_shock`, `vix_level`, `vix_shock`.
- **Target:** Forward 5-day annualized realized volatility (`target_vol`).

## Models & Baselines Compared
1. **Rolling Historical Volatility** (5-day realized vol benchmark)
2. **StandardLSTM** (unimodal baseline on the first 3 features)
3. **TempVolNet** (`BiLSTM` + `MultiheadAttention` + `LayerNorm` + residual connection)

## Setup & Run
```bash
pip install -r requirements.txt
python train_volnet.py

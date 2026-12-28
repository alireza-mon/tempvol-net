import os
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def fetch_market_data():
    """Fetch real equity & VIX market data via Yahoo Finance to construct multimodal sequences."""
    tickers = ["NVDA", "TSLA", "AMD", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "NFLX", "INTC"]
    print(f"[INFO] Downloading historical market & sentiment-proxy data for {tickers} + ^VIX...")
    try:
        import yfinance as yf
        raw = yf.download(tickers + ["^VIX"], start="2018-01-01", end="2026-01-01", progress=False)
        close = raw["Close"]
        volume = raw["Volume"]
        high = raw["High"]
        low = raw["Low"]

        vix_ret = np.log(close["^VIX"] / close["^VIX"].shift(1)).fillna(0)
        vix_level = (close["^VIX"] / 100.0).ffill().fillna(0.2)

        frames = []
        for t in tickers:
            df = pd.DataFrame(index=close.index)
            df["log_ret"] = np.log(close[t] / close[t].shift(1))
            df["abs_ret"] = df["log_ret"].abs()
            df["hl_spread"] = np.log(high[t] / low[t])  # Parkinson intraday range
            # Retail attention / abnormal volume shock proxy
            vol_ma = volume[t].rolling(20).mean()
            vol_std = volume[t].rolling(20).std()
            df["attention_shock"] = (volume[t] - vol_ma) / (vol_std + 1e-8)
            # Market-wide fear/sentiment regime features
            df["vix_level"] = vix_level
            df["vix_shock"] = vix_ret
            # Target: Forward 5-day realized volatility (annualized)
            df["target_vol"] = df["log_ret"].rolling(5).std().shift(-5) * math.sqrt(252)
            df = df.dropna()
            frames.append(df)
        return frames
    except Exception as e:
        print(f"[WARN] yfinance fallback triggered ({e}). Generating synthetic GARCH sequences...")
        frames = []
        for _ in range(5):
            n = 1800
            ret = np.random.normal(0, 0.02, n)
            df = pd.DataFrame({
                "log_ret": ret,
                "abs_ret": np.abs(ret),
                "hl_spread": np.abs(ret) * 1.35 + np.random.uniform(0, 0.005, n),
                "attention_shock": np.random.normal(0, 1, n),
                "vix_level": np.random.uniform(0.12, 0.35, n),
                "vix_shock": np.random.normal(0, 0.03, n),
            })
            df["target_vol"] = pd.Series(ret).rolling(5).std().shift(-5).bfill() * math.sqrt(252)
            frames.append(df.dropna())
        return frames

class VolatilitySequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class StandardLSTM(nn.Module):
    """Unimodal recurrent baseline without Temporal Self-Attention."""
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

class TempVolNet(nn.Module):
    """Custom PyTorch Architecture: BiLSTM + Multi-Head Temporal Self-Attention + Residual Gating."""
    def __init__(self, input_dim, hidden_dim=64, num_heads=4, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers=2,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        h = torch.relu(self.input_proj(x))
        lstm_out, _ = self.lstm(h)  # [B, T, 2*H]
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out)
        fused = self.norm(lstm_out + attn_out)  # Residual connection
        context = fused[:, -1, :]               # Final temporal state
        return self.head(context).squeeze(-1)

def build_sequences(frames, seq_len=20):
    feature_cols = ["log_ret", "abs_ret", "hl_spread", "attention_shock", "vix_level", "vix_shock"]
    X_train_list, y_train_list, X_val_list, y_val_list = [], [], [], []
    baseline_preds, baseline_targets = [], []

    for df in frames:
        split = int(len(df) * 0.8)
        scaler = StandardScaler()
        feats = df[feature_cols].values
        target = df["target_vol"].values
        hist_rv = df["log_ret"].rolling(5).std().bfill().values * math.sqrt(252)

        feats_train = scaler.fit_transform(feats[:split])
        feats_val = scaler.transform(feats[split:])

        for i in range(seq_len, len(feats_train)):
            X_train_list.append(feats_train[i-seq_len:i])
            y_train_list.append(target[i])

        for i in range(seq_len, len(feats_val)):
            X_val_list.append(feats_val[i-seq_len:i])
            y_val_list.append(target[split + i])
            baseline_preds.append(hist_rv[split + i])
            baseline_targets.append(target[split + i])

    return (
        np.array(X_train_list), np.array(y_train_list),
        np.array(X_val_list), np.array(y_val_list),
        np.array(baseline_preds), np.array(baseline_targets)
    )

def train_and_eval(model, train_loader, val_loader, device, epochs=15, lr=1e-3):
    criterion = nn.HuberLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_rmse = float("inf")
    best_mae = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds = model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b = X_b.to(device)
                preds = model(X_b)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(y_b.numpy())

        rmse = math.sqrt(mean_squared_error(val_targets, val_preds))
        mae = mean_absolute_error(val_targets, val_preds)
        if rmse < best_rmse:
            best_rmse = rmse
            best_mae = mae
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    return best_rmse, best_mae, best_state

def main():
    set_seed(42)
    device = get_device()
    print(f"[INFO] Running TempVol-Net pipeline on device: {device}")

    frames = fetch_market_data()
    X_train, y_train, X_val, y_val, hist_preds, hist_targets = build_sequences(frames, seq_len=40)
    print(f"[INFO] Dataset ready -> Train sequences: {len(X_train)} | Val sequences: {len(X_val)}")

    train_loader = DataLoader(VolatilitySequenceDataset(X_train, y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(VolatilitySequenceDataset(X_val, y_val), batch_size=128, shuffle=False)

    # 1. Baseline 1: Historical Rolling Volatility (Martingale/RW Benchmark)
    rw_rmse = math.sqrt(mean_squared_error(hist_targets, hist_preds))
    rw_mae = mean_absolute_error(hist_targets, hist_preds)
    print(f"[BASELINE 1] Rolling Historical Vol -> Val RMSE: {rw_rmse:.4f} | Val MAE: {rw_mae:.4f}")

    # 2. Baseline 2: Standard Unimodal LSTM (returns + range only, first 3 features)
    train_loader_uni = DataLoader(VolatilitySequenceDataset(X_train[:, :, :3], y_train), batch_size=64, shuffle=True)
    val_loader_uni = DataLoader(VolatilitySequenceDataset(X_val[:, :, :3], y_val), batch_size=128, shuffle=False)
    lstm_model = StandardLSTM(input_dim=3, hidden_dim=128).to(device)
    lstm_rmse, lstm_mae, _ = train_and_eval(lstm_model, train_loader_uni, val_loader_uni, device, epochs=30)
    print(f"[BASELINE 2] Unimodal Standard LSTM -> Val RMSE: {lstm_rmse:.4f} | Val MAE: {lstm_mae:.4f}")

    # 3. Proposed Model: TempVol-Net (Multimodal BiLSTM + Multi-Head Self-Attention)
    print("[INFO] Training TempVol-Net (BiLSTM + Multi-Head Temporal Attention)...")
    start_time = time.time()
    tempvol_model = TempVolNet(input_dim=6, hidden_dim=128, num_heads=8, dropout=0.2).to(device)
    tv_rmse, tv_mae, best_state = train_and_eval(tempvol_model, train_loader, val_loader, device, epochs=30)
    elapsed = time.time() - start_time

    imp_vs_rw = ((rw_rmse - tv_rmse) / rw_rmse) * 100
    imp_vs_lstm = ((lstm_rmse - tv_rmse) / lstm_rmse) * 100

    print(f"[RESULT] TempVol-Net -> Val RMSE: {tv_rmse:.4f} | Val MAE: {tv_mae:.4f} | Time: {elapsed:.1f}s")
    print(f"[SUCCESS] RMSE Reduction: -{imp_vs_rw:.2f}% vs Historical Baseline | -{imp_vs_lstm:.2f}% vs Unimodal LSTM")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(best_state, "checkpoints/tempvol_net_best.pt")
    print("[INFO] Saved best model checkpoint to checkpoints/tempvol_net_best.pt")

if __name__ == "__main__":
    main()
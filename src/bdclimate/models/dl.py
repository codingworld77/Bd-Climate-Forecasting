"""Sequence models: LSTM, CNN, CNN-LSTM, temporal attention and station embedding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

WINDOW = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# model definitions
# --------------------------------------------------------------------------
class TemporalAttention(nn.Module):
    """Additive attention over the time axis; returns context and weights."""

    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.proj(h).squeeze(-1)          # (B, T)
        weights = torch.softmax(scores, dim=1)     # (B, T)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return context, weights


class SeqModel(nn.Module):
    def __init__(self, variant: str, n_channels: int, n_stations: int | None = None,
                 filters: int = 64, kernel: int = 3, units: int = 64,
                 dropout: float = 0.1, embed_dim: int = 8):
        super().__init__()
        if variant not in {"lstm", "cnn", "cnn_lstm", "cnn_lstm_attn", "cnn_lstm_emb"}:
            raise ValueError(f"unknown variant {variant}")
        self.variant = variant
        self.use_embedding = variant == "cnn_lstm_emb"
        self.attention = None

        if variant == "lstm":
            self.lstm = nn.LSTM(n_channels, units, batch_first=True)
        else:
            self.conv = nn.Conv1d(n_channels, filters, kernel_size=kernel, padding=kernel // 2)
            self.relu = nn.ReLU()
            self.pool = nn.MaxPool1d(2)
        if variant in {"cnn_lstm", "cnn_lstm_attn", "cnn_lstm_emb"}:
            self.lstm = nn.LSTM(filters, units, batch_first=True)
        if variant == "cnn_lstm_attn":
            self.attention = TemporalAttention(units)

        head_in = units
        if self.use_embedding:
            if n_stations is None:
                raise ValueError("n_stations required for the embedding variant")
            self.embed = nn.Embedding(n_stations, embed_dim)
            head_in += embed_dim
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(head_in, 1)
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, station: torch.Tensor | None = None) -> torch.Tensor:
        if self.variant == "lstm":
            h, _ = self.lstm(x)
        else:
            z = x.transpose(1, 2)                  # (B, C, T)
            z = self.pool(self.relu(self.conv(z)))  # (B, F, T/2)
            z = z.transpose(1, 2)
            if self.variant == "cnn":
                return self.head(self.dropout(z.mean(dim=1))).squeeze(-1)
            h, _ = self.lstm(z)

        if self.attention is not None:
            feat, weights = self.attention(h)
            self.last_attention = weights.detach()
        else:
            feat = h[:, -1, :]
        if self.use_embedding:
            if station is None:
                raise ValueError("station ids required for the embedding variant")
            feat = torch.cat([feat, self.embed(station)], dim=1)
        return self.head(self.dropout(feat)).squeeze(-1)


# --------------------------------------------------------------------------
# data assembly
# --------------------------------------------------------------------------
def build_sequences(df: pd.DataFrame, channels: list[str], target: str,
                    window: int = WINDOW) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stack trailing windows per station.

    Returns ``(X, station_codes, y, row_positions)`` where ``row_positions`` are
    positional indices into ``df`` of the window's last month.
    """
    xs, ys, sids, pos = [], [], [], []
    for sid, g in df.groupby("station_id"):
        g = g.sort_values("date")
        values = g[channels].to_numpy(np.float32)
        targets = g[target].to_numpy(np.float32)
        idx = g.index.to_numpy()
        for i in range(window, len(g)):
            xs.append(values[i - window:i])
            ys.append(targets[i])
            sids.append(sid)
            pos.append(idx[i])
    return np.stack(xs), np.asarray(sids), np.asarray(ys), np.asarray(pos)


class Scaler:
    """Per-channel and target standardisation fitted on training rows only."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Scaler":
        self.x_mean = X.mean(axis=(0, 1), keepdims=True)
        self.x_std = X.std(axis=(0, 1), keepdims=True) + 1e-6
        self.y_mean = float(y.mean())
        self.y_std = float(y.std() + 1e-6)
        return self

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        return (X - self.x_mean) / self.x_std

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_mean) / self.y_std

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_std + self.y_mean


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def _train_one(X_tr, s_tr, y_tr, X_val, s_val, y_val, variant, n_stations,
               seed, epochs, batch_size, lr, patience,
               filters: int = 64, units: int = 64, dropout: float = 0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqModel(variant, n_channels=X_tr.shape[2],
                     n_stations=n_stations if variant == "cnn_lstm_emb" else None,
                     filters=filters, units=units, dropout=dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(s_tr), torch.from_numpy(y_tr))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size)
    val_x = torch.from_numpy(X_val).to(DEVICE)
    val_s = torch.from_numpy(s_val).to(DEVICE)
    val_y = torch.from_numpy(y_val).to(DEVICE)

    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for xb, sb, yb in loader:
            xb, sb, yb = xb.to(DEVICE), sb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb, sb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(val_x, val_s), val_y))
        if vloss < best - 1e-5:
            best, wait = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best


def predict(model: SeqModel, X: np.ndarray, sids: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(X).to(DEVICE), torch.from_numpy(sids).to(DEVICE))
    return out.cpu().numpy()


def fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    channels: list[str],
    variant: str = "cnn_lstm",
    seed: int = 20261130,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 15,
    val_months: int = 24,
    window: int = WINDOW,
    filters: int = 64,
    units: int = 64,
    dropout: float = 0.1,
) -> pd.DataFrame:
    """Train on ``train`` and return predictions aligned to the rows of ``test``."""
    train = train.sort_values(["station_id", "date"]).reset_index(drop=True)
    test = test.sort_values(["station_id", "date"]).reset_index(drop=True)

    # Sequences are built on the concatenation so that a test month can use the
    # twelve months of observed history that precede it. Building the test block
    # in isolation would silently discard its first year.
    combined = pd.concat(
        [train.assign(_is_train=1), test.assign(_is_train=0)], ignore_index=True
    ).sort_values(["station_id", "date"]).reset_index(drop=True)
    X, s_tr_all, y_all, pos = build_sequences(combined, channels, target, window=window)
    if len(X) == 0:
        raise ValueError("not enough rows to build sequences")
    is_train = combined["_is_train"].to_numpy()[pos] == 1
    if is_train.sum() < 100 or (~is_train).sum() == 0:
        raise ValueError("not enough train/test sequences")

    scaler = Scaler().fit(X[is_train], y_all[is_train])
    X_s = scaler.transform_x(X)
    y_s = scaler.transform_y(y_all)

    dates = pd.DatetimeIndex(combined["date"].to_numpy()[pos])
    train_dates = dates[is_train]
    cutoff = train_dates.max() - pd.DateOffset(months=val_months)
    val_mask = np.zeros(len(X), dtype=bool)
    val_mask[is_train] = (train_dates > cutoff)

    model, best = _train_one(
        X_s[is_train & ~val_mask], s_tr_all[is_train & ~val_mask], y_s[is_train & ~val_mask],
        X_s[val_mask], s_tr_all[val_mask], y_s[val_mask],
        variant, int(s_tr_all.max()) + 1, seed, epochs, batch_size, lr, patience,
        filters=filters, units=units, dropout=dropout,
    )
    pred = scaler.inverse_y(predict(model, X_s[~is_train], s_tr_all[~is_train]))

    out = combined.iloc[pos[~is_train]][["station_id", "date"]].copy()
    out["y_true"] = y_all[~is_train]
    out["y_pred"] = pred
    out["best_val_loss"] = best
    return out.reset_index(drop=True)


def self_test(verbose: bool = True) -> list[tuple[str, bool, str]]:
    """Synthetic checks: determinism, shape handling, and learning ability."""
    out: list[tuple[str, bool, str]] = []
    rng = np.random.default_rng(2026)
    n = 480
    dates = pd.date_range("1980-01-01", periods=n, freq="MS")
    month = dates.month.to_numpy()
    y = 28 + 6 * np.sin(2 * np.pi * (month - 4) / 12) + rng.normal(0, 0.6, n)
    df = pd.DataFrame({
        "station_id": 1, "date": dates, "month": month,
        "rh": 70 + 10 * np.cos(2 * np.pi * month / 12) + rng.normal(0, 1, n),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "y_tmean": y, "y_rh": y,
    })
    train, test = df.iloc[:400], df.iloc[400:]
    channels = ["month_sin", "month_cos", "rh"]

    X, sids, yy, pos = build_sequences(train, channels, "y_tmean")
    out.append(("sequence shapes are (n, 12, channels)", X.shape[1:] == (12, 3), str(X.shape)))

    p1 = fit_predict(train, test, "y_tmean", channels, variant="cnn_lstm", seed=1, epochs=40)
    p2 = fit_predict(train, test, "y_tmean", channels, variant="cnn_lstm", seed=1, epochs=40)
    out.append(("same seed gives identical predictions",
                bool(np.allclose(p1["y_pred"], p2["y_pred"], atol=1e-6)),
                f"max diff {np.max(np.abs(p1['y_pred']-p2['y_pred'])):.2e}"))

    rmse = float(np.sqrt(np.mean((p1["y_pred"] - p1["y_true"]) ** 2)))
    out.append(("model learns a seasonal signal (rmse < 1.5)", rmse < 1.5, f"rmse={rmse:.3f}"))

    naive = float(np.sqrt(np.mean((test["y_tmean"] - train["y_tmean"].iloc[-1]) ** 2)))
    out.append(("model beats a constant forecast", rmse < naive, f"model={rmse:.2f} constant={naive:.2f}"))

    p3 = fit_predict(train, test, "y_tmean", channels, variant="cnn_lstm_emb", seed=1, epochs=40)
    out.append(("embedding variant runs", len(p3) == len(test) - 0, f"n={len(p3)}"))

    if verbose:
        for name, ok, detail in out:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return out

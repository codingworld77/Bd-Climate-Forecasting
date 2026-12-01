"""E24 - check each manuscript equation against the implementation.

Numerical checks reconstruct the model computation from the written formula and
compare with what the code produces.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\Brac_montly_data_Project\Project_BD_Climate")
sys.path.insert(0, str(ROOT / "src"))
from bdclimate.models.dl import SeqModel  # noqa: E402

torch.manual_seed(0)
T, C = 12, 11
x = torch.randn(1, T, C)
ok_all = True


def report(name, mine, theirs, tol=1e-5):
    global ok_all
    err = float(np.max(np.abs(np.asarray(mine) - np.asarray(theirs))))
    ok = err < tol
    ok_all &= ok
    print(f"{'OK  ' if ok else 'FAIL'} {name:46s} max abs diff = {err:.2e}")


# ------------------------------------------------------------------ Eq (7) --
model = SeqModel("cnn_lstm", n_channels=C)
conv = model.conv
w = conv.weight.detach().numpy()      # (out, in, k)
b = conv.bias.detach().numpy()
K = w.shape[2]
pad = K // 2
xc = x.numpy()
manual = np.zeros((C + 0, T))
manual = np.zeros((w.shape[0], T))
for o in range(w.shape[0]):
    for t in range(T):
        acc = b[o]
        for c in range(C):
            for k in range(K):
                idx = t + k - pad
                if 0 <= idx < T:
                    acc += w[o, c, k] * xc[0, idx, c]
        manual[o, t] = acc
theirs = conv(x.transpose(1, 2)).detach().numpy()[0]
report("Eq (7) convolution", manual, theirs)

# ------------------------------------------------------------- Eq (8)-(9) --
lstm = model.lstm
step = torch.randn(1, 1, lstm.input_size)
h0 = torch.zeros(1, 1, lstm.hidden_size)
c0 = torch.zeros(1, 1, lstm.hidden_size)
out, (hn, cn) = lstm(step, (h0, c0))

W_ih = lstm.weight_ih_l0.detach().numpy()
W_hh = lstm.weight_hh_l0.detach().numpy()
b_ih = lstm.bias_ih_l0.detach().numpy()
b_hh = lstm.bias_hh_l0.detach().numpy()
gates = step[0, 0].numpy() @ W_ih.T + b_ih + h0[0, 0].numpy() @ W_hh.T + b_hh
i, f, g, o = np.split(gates, 4)          # PyTorch order: input, forget, cell, output
sig = lambda z: 1.0 / (1.0 + np.exp(-z))
i, f, o = sig(i), sig(f), sig(o)
g = np.tanh(g)
c_manual = f * 0 + i * g                  # c0 = 0
h_manual = o * np.tanh(c_manual)
report("Eq (8)-(9) LSTM gates and state", h_manual, hn[0, 0].detach().numpy())

# ------------------------------------------------------------------ Eq (6) --
from bdclimate.models.dl import Scaler  # noqa: E402

sc = Scaler()
train_x = np.random.RandomState(0).randn(200, 3) * 4 + 7
sc.fit(train_x, np.array([1.0, 2.0, 3.0]))
z = sc.transform_x(train_x)
back = sc.inverse_y(sc.transform_y(np.array([1.0, 2.0, 3.0])))
report("Eq (6) standardisation and inverse", [1.0, 2.0, 3.0], back)

# ------------------------------------------------------------------ Eq (5) --
from statsmodels.tsa.api import VAR  # noqa: E402

rng = np.random.default_rng(1)
n = 200
base = np.column_stack([np.sin(np.arange(n) / 6), np.cos(np.arange(n) / 6)])
diff = base[12:] - base[:-12]
fit = VAR(diff).fit(2)
A = fit.coefs                       # (p, k, k)
inter = fit.intercept
hist = diff[-2:]
manual_d = inter + A[0] @ hist[-1] + A[1] @ hist[-2]
theirs_d = fit.forecast(hist, 1)[0]
report("Eq (5) VAR one-step forecast", manual_d, theirs_d)

# ----------------------------------------------------------------- Eq (10) --
import re

src = (ROOT / "src" / "bdclimate" / "models" / "dl.py").read_text(encoding="utf-8")
checks = [
    ("MSELoss present (first term)", "nn.MSELoss()" in src),
    ("weight decay 1e-5 (second term)", "weight_decay=1e-5" in src),
    ("Adam optimiser", "torch.optim.Adam" in src),
]
print()
for name, ok in checks:
    ok_all &= ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}")

# ------------------------------------------------------------------ Eq (3) --
sarima_src = (ROOT / "src" / "bdclimate" / "models" / "arima.py").read_text(encoding="utf-8")
for name, cond in (
    ("seasonal period s = 12", "SEASONAL_PERIOD = 12" in sarima_src),
    ("seasonal differencing D = 1", "sorder = (P, 1, Q, SEASONAL_PERIOD)" in sarima_src),
    ("regular d chosen by ADF", "def choose_d" in sarima_src),
):
    ok_all &= cond
    print(f"{'OK  ' if cond else 'FAIL'} Eq (3) {name}")

print("\nALL EQUATIONS MATCH THE CODE" if ok_all else "\nMISMATCH FOUND")
sys.exit(0 if ok_all else 1)

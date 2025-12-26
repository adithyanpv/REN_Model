# improved_ren_vrfb_with_validation.py
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from tqdm import trange
import math
import random

# --------------------
# Config
# --------------------
file_path = r"C:\Users\Hrithik Nath A\Downloads\vrfb_soc_with_true.xlsx"
use_first_n = 10000
seg_len = 5000
nx = 8
nq = 100
fp_iters = 12
epochs = 60
lr0 = 1e-2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --------------------
# Load + Normalize Data
# --------------------
df = pd.read_excel(file_path)
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
expected_cols = ["i", "v", "temperature", "charge_capacity(ah)", "discharge_capacity(ah)", "soc_true"]
missing = [c for c in expected_cols if c not in df.columns]
if missing:
    raise KeyError(f"Missing expected columns: {missing}. Found: {df.columns.tolist()}")

df = df[expected_cols].dropna().reset_index(drop=True)
df = df.head(use_first_n)
T_total = len(df)
print("Loaded rows:", T_total)

features = ["i", "v", "temperature", "charge_capacity(ah)", "discharge_capacity(ah)"]
target = "soc_true"

scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()
X_all = scaler_x.fit_transform(df[features].values)
Y_all = scaler_y.fit_transform(df[[target]].values)

X_all = torch.tensor(X_all, dtype=torch.float32)
Y_all = torch.tensor(Y_all, dtype=torch.float32)

nu = X_all.shape[1]
ny = 1

# --------------------
# Split Data (Train 80%, Test 20%)
# --------------------
train_ratio = 0.8
split_idx = int(train_ratio * T_total)

X_train, Y_train = X_all[:split_idx], Y_all[:split_idx]
X_val, Y_val = X_all[split_idx:], Y_all[split_idx:]
print(f"Train samples: {len(X_train)}, Validation samples: {len(X_val)}")

# --------------------
# REN Model Definition
# --------------------
class REN(nn.Module):
    def __init__(self, nx, nu, nq, ny, fp_iters=12):
        super().__init__()
        self.nx, self.nu, self.nq, self.ny = nx, nu, nq, ny
        self.fp_iters = fp_iters

        self.A = nn.Parameter(torch.randn(nx, nx) * 0.01)
        self.B1 = nn.Parameter(torch.randn(nx, nq) * 0.01)
        self.B2 = nn.Parameter(torch.randn(nx, nu) * 0.01)
        self.b_x = nn.Parameter(torch.zeros(nx, 1))

        self.D11_raw = nn.Parameter(torch.randn(nq, nq) * 0.02)
        mask = torch.tril(torch.ones(nq, nq), diagonal=-1)
        self.register_buffer('D11_mask', mask)
        self.C1 = nn.Parameter(torch.randn(nq, nx) * 0.02)
        self.D12 = nn.Parameter(torch.randn(nq, nu) * 0.02)
        self.b_alpha = nn.Parameter(torch.zeros(nq, 1))

        self.C2 = nn.Parameter(torch.randn(ny, nx) * 0.01)
        self.D21 = nn.Parameter(torch.randn(ny, nq) * 0.01)
        self.D22 = nn.Parameter(torch.randn(ny, nu) * 0.01)
        self.b_y = nn.Parameter(torch.zeros(ny, 1))
        self.act = nn.ReLU()

    def D11(self):
        return self.D11_raw * self.D11_mask.to(self.D11_raw.device)

    def solve_beta(self, x_t, u_t, max_iters=None, tol=1e-5):
        if max_iters is None: max_iters = self.fp_iters
        batch = x_t.shape[1]
        beta = torch.zeros(self.nq, batch, device=x_t.device)
        drive = (self.C1 @ x_t) + (self.D12 @ u_t) + self.b_alpha
        D11 = self.D11()
        for _ in range(max_iters):
            beta_next = self.act(D11 @ beta + drive)
            if torch.max(torch.abs(beta_next - beta)) < tol:
                beta = beta_next
                break
            beta = beta_next
        return beta

    def forward_sequence(self, x0, U_seq):
        T, nu, batch = U_seq.shape
        x = x0
        Ys = []
        for t in range(T):
            u_t = U_seq[t]
            beta = self.solve_beta(x, u_t)
            x = (self.A @ x) + (self.B1 @ beta) + (self.B2 @ u_t) + self.b_x
            y = (self.C2 @ x) + (self.D21 @ beta) + (self.D22 @ u_t) + self.b_y
            Ys.append(y.unsqueeze(0))
        return torch.cat(Ys, dim=0), x

# --------------------
# Training + Validation
# --------------------
model = REN(nx=nx, nu=nu, nq=nq, ny=ny, fp_iters=fp_iters).to(device)
optimizer = optim.AdamW(model.parameters(), lr=lr0, weight_decay=1e-6)
loss_fn = nn.L1Loss()

train_losses, val_losses, val_r2s = [], [], []
seg_len = min(seg_len, len(X_train))

for ep in range(1, epochs + 1):
    model.train()
    start_idx = random.randint(0, len(X_train) - seg_len)
    X_seg = X_train[start_idx:start_idx + seg_len].to(device)
    Y_seg = Y_train[start_idx:start_idx + seg_len].to(device)
    U_seg = X_seg.unsqueeze(2)
    Y_seg_seq = Y_seg.unsqueeze(1)
    x0 = torch.zeros(nx, 1, device=device)

    optimizer.zero_grad()
    Y_pred_seq, _ = model.forward_sequence(x0, U_seg)
    loss = loss_fn(Y_pred_seq.squeeze(), Y_seg_seq.squeeze())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    # ---- Validation ----
    model.eval()
    with torch.no_grad():
        U_val_seq = X_val.to(device).unsqueeze(2)
        x0_val = torch.zeros(nx, 1, device=device)
        Y_val_pred, _ = model.forward_sequence(x0_val, U_val_seq)

        val_loss = loss_fn(Y_val_pred.squeeze(), Y_val.to(device).squeeze()).item()
        val_r2 = r2_score(Y_val.cpu().numpy().flatten(),
                          Y_val_pred.cpu().numpy().flatten())

    train_losses.append(loss.item())
    val_losses.append(val_loss)
    val_r2s.append(val_r2)

    if ep % 5 == 0 or ep == 1:
        print(f"Epoch {ep}/{epochs} | Train Loss={loss.item():.5f} | Val Loss={val_loss:.5f} | Val R²={val_r2:.4f}")

# --------------------
# Evaluation on full dataset
# --------------------
model.eval()
with torch.no_grad():
    U_all = X_all.to(device).unsqueeze(2)
    x0_full = torch.zeros(nx, 1, device=device)
    Y_all_pred_seq, _ = model.forward_sequence(x0_full, U_all)

Y_pred_norm = Y_all_pred_seq.squeeze(2).squeeze(1).cpu().numpy().reshape(-1, 1)
Y_true_norm = Y_all.cpu().numpy().reshape(-1, 1)

Y_pred_real = scaler_y.inverse_transform(Y_pred_norm)
Y_true_real = scaler_y.inverse_transform(Y_true_norm)

rmse = math.sqrt(np.mean((Y_true_real - Y_pred_real)**2))
mae = np.mean(np.abs(Y_true_real - Y_pred_real))
print(f"\nFinal Evaluation → MAE: {mae*100:.3f}%   RMSE: {rmse*100:.3f}%   Val R²: {val_r2s[-1]*100:.2f}%")

# --------------------
# Plot results
# --------------------
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.legend(); plt.title("Loss vs Epochs"); plt.grid(True)

plt.subplot(1,2,2)
plt.plot(val_r2s, label="Validation Accuracy (R²)")
plt.legend(); plt.title("Validation Accuracy (R²)"); plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(11,4))
plt.plot(Y_true_real, label='True SOC', linewidth=2)
plt.plot(Y_pred_real, label='Predicted SOC', linestyle='--', linewidth=1)
plt.xlabel("Time step")
plt.ylabel("SOC (dataset scale)")
plt.title(f"REN Predicted vs True SOC — RMSE={rmse:.6f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

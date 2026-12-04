"""
Verify synthetic data quality and compare with real dataset.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

# ============================================================
# Forward Model (same architecture as train_for.py)
# ============================================================
class StO(nn.Module):
    def __init__(self, num_output=60):
        super().__init__()
        cv1_out_channals=8
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=cv1_out_channals, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(cv1_out_channals)
        cv2_out_channals = 16
        self.conv2 = nn.Conv2d(in_channels=cv1_out_channals, out_channels=cv2_out_channals, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(cv2_out_channals)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, num_output)
    def forward(self, x):
        x = x.view(-1, 1, 6, 6)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.sigmoid(self.fc4(x))
        return x

# ============================================================
# Data Loading
# ============================================================
def read_txt_to_2d_list(file_path, symbol, dataset_size):
    with open(file_path, 'r') as file:
        data = []
        for i, line in enumerate(file):
            if i >= dataset_size:
                break
            line = line.strip()
            if line:
                row = [float(num) for num in line.split(symbol)]
                data.append(row)
        return data

def binary_string_to_bit_list(file_path, dataset_size):
    with open(file_path, 'r') as file:
        data = []
        for i, line in enumerate(file):
            if i >= dataset_size:
                break
            line = line.strip()
            bit_list = [float(bit) for bit in line]
            data.append(bit_list)
        return data

# ============================================================
# Main Verification
# ============================================================
print("=" * 70)
print("SYNTHETIC DATA VERIFICATION REPORT")
print("=" * 70)

# 1. Check synthetic data file
synth_path = 'C:/holo/4/synthetic_data.txt'
print(f"\n1. Synthetic Data File: {synth_path}")
print(f"   File exists: {os.path.exists(synth_path)}")
print(f"   File size: {os.path.getsize(synth_path)} bytes")

# Load synthetic data
with open(synth_path, 'r') as f:
    lines = f.readlines()
print(f"   Total lines: {len(lines)}")
print(f"   First line (header): {lines[0].strip()[:80]}")
print(f"   Second line: {lines[1].strip()[:80]}")

# 2. Load real dataset
print("\n2. Real Dataset (first 500 samples):")
n_test = 500
st = binary_string_to_bit_list('C:/holo/dataset/st_36.txt', n_test)
opr1 = read_txt_to_2d_list('C:/holo/dataset/opr_530.txt', ' ', n_test)
opr2 = read_txt_to_2d_list('C:/holo/dataset/opr_670.txt', ' ', n_test)
opr3 = read_txt_to_2d_list('C:/holo/dataset/opr_800.txt', ' ', n_test)
opr = [item1 + item2 + item3 for item1, item2, item3 in zip(opr1, opr2, opr3)]

st_np = np.array(st)
opr_np = np.array(opr)
print(f"   Patterns shape: {st_np.shape}")
print(f"   Responses shape: {opr_np.shape}")
print(f"   Response range: [{opr_np.min():.4f}, {opr_np.max():.4f}]")
print(f"   Response mean: {opr_np.mean():.4f}")
print(f"   Response std: {opr_np.std():.4f}")

# 3. Load model and predict
print("\n3. Forward Model (44033fe50l201.mdl):")
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = torch.load('C:/holo/4/44033fe50l201.mdl', map_location=device, weights_only=False)
model.eval()

st_tensor = torch.tensor(st_np.reshape(-1, 6, 6), dtype=torch.float32).to(device)
with torch.no_grad():
    pred = model(st_tensor)
pred_np = pred.cpu().numpy()

mae = np.mean(np.abs(pred_np - opr_np))
rmse = np.sqrt(np.mean((pred_np - opr_np)**2))
print(f"   MAE: {mae:.6f}")
print(f"   RMSE: {rmse:.6f}")
print(f"   Prediction range: [{pred_np.min():.4f}, {pred_np.max():.4f}]")
print(f"   Prediction mean: {pred_np.mean():.4f}")
print(f"   Prediction std: {pred_np.std():.4f}")

# 4. Per-wavelength breakdown
print("\n4. Per-Wavelength Accuracy:")
for i, wl in enumerate(['530nm', '670nm', '800nm']):
    idx_start = i * 20
    idx_end = (i + 1) * 20
    wl_mae = np.mean(np.abs(pred_np[:, idx_start:idx_end] - opr_np[:, idx_start:idx_end]))
    wl_rmse = np.sqrt(np.mean((pred_np[:, idx_start:idx_end] - opr_np[:, idx_start:idx_end])**2))
    print(f"   {wl}: MAE={wl_mae:.6f}, RMSE={wl_rmse:.6f}")

# 5. Check if another model is better
print("\n5. Checking V2 forward model...")
try:
    model_v2 = torch.load('C:/holo/4/forward_v2_best_e35_l193.mdl', map_location=device, weights_only=False)
    model_v2.eval()
    with torch.no_grad():
        pred_v2 = model_v2(st_tensor)
    pred_v2_np = pred_v2.cpu().numpy()
    mae_v2 = np.mean(np.abs(pred_v2_np - opr_np))
    rmse_v2 = np.sqrt(np.mean((pred_v2_np - opr_np)**2))
    print(f"   V2 Model MAE: {mae_v2:.6f}")
    print(f"   V2 Model RMSE: {rmse_v2:.6f}")
    if mae_v2 < mae:
        print("   *** V2 model is BETTER! ***")
        best_model_name = 'forward_v2_best_e35_l193.mdl'
    else:
        print("   Standard model is better.")
        best_model_name = '44033fe50l201.mdl'
except Exception as e:
    print(f"   V2 model error: {e}")
    best_model_name = '44033fe50l201.mdl'

# 6. Generate improved synthetic data with best model
print(f"\n6. Regenerating synthetic data with best model ({best_model_name})...")
print(f"   Using device: {device}")
if 'cuda' in str(device):
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# Load best model
best_model = torch.load(f'C:/holo/4/{best_model_name}', map_location=device, weights_only=False)
best_model.eval()

# Generate 10000 new synthetic patterns
n_synthetic = 10000
rng = np.random.default_rng(42)
synth_patterns = rng.integers(0, 2, size=(n_synthetic, 6, 6)).astype(np.float32)
synth_tensor = torch.tensor(synth_patterns, dtype=torch.float32).to(device)

with torch.no_grad():
    synth_responses = best_model(synth_tensor)
synth_np = synth_responses.cpu().numpy()

# Distribution comparison
print(f"\n   Real data  - Range: [{opr_np.min():.4f}, {opr_np.max():.4f}], Mean: {opr_np.mean():.4f}, Std: {opr_np.std():.4f}")
print(f"   Synthetic  - Range: [{synth_np.min():.4f}, {synth_np.max():.4f}], Mean: {synth_np.mean():.4f}, Std: {synth_np.std():.4f}")
print(f"   Difference: Mean diff = {abs(synth_np.mean() - opr_np.mean()):.4f}, Std diff = {abs(synth_np.std() - opr_np.std()):.4f}")

# Save improved synthetic data
synth_txt_path = 'C:/holo/4/synthetic_data_v2.txt'
with open(synth_txt_path, 'w') as f:
    f.write(f"# Synthetic data generated by forward model ({best_model_name})\n")
    f.write(f"# {n_synthetic} samples\n")
    f.write(f"# Each row: 36 binary pattern pixels + 60 optical response values\n")
    for i in range(n_synthetic):
        pattern_str = ''.join(str(int(synth_patterns[i, r//6, r%6])) for r in range(36))
        resp_str = ' '.join(f'{v:.6f}' for v in synth_np[i])
        f.write(f"{pattern_str} {resp_str}\n")
print(f"   Saved: {synth_txt_path} ({os.path.getsize(synth_txt_path)} bytes)")

# Also save in NPZ format
npz_path = 'C:/holo/plots/synthetic_data_v2.npz'
np.savez_compressed(npz_path, patterns=synth_patterns, responses=synth_np)
print(f"   Saved: {npz_path}")

# 7. Compare with dataset format
print("\n7. Format Compatibility Check:")
dataset_sample = opr[0]
synth_sample = synth_np[0]
print(f"   Real sample (first 10 values): {dataset_sample[:10]}")
print(f"   Synth sample (first 10 values): {synth_sample[:10].tolist()}")
print(f"   Both are 60-dimensional: {len(dataset_sample) == len(synth_sample) == 60}")

# 8. Check per-wavelength correlation
print("\n8. Per-Wavelength Distribution Match:")
for i, wl in enumerate(['530nm', '670nm', '800nm']):
    idx_start = i * 20
    idx_end = (i + 1) * 20
    real_mean = opr_np[:, idx_start:idx_end].mean()
    real_std = opr_np[:, idx_start:idx_end].std()
    syn_mean = synth_np[:, idx_start:idx_end].mean()
    syn_std = synth_np[:, idx_start:idx_end].std()
    print(f"   {wl}: Real(mean={real_mean:.4f}, std={real_std:.4f}) vs Synth(mean={syn_mean:.4f}, std={syn_std:.4f})")

print("\n" + "=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)
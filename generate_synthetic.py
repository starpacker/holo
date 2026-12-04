"""
Generate synthetic data using the trained forward model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

# ===== Model Definitions =====
class StO(nn.Module):
    """V1 forward model (baseline)"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 16, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16*3*3, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 60)
    def forward(self, x):
        x = x.view(-1, 1, 6, 6)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return torch.sigmoid(self.fc4(x))

class StO_v2(nn.Module):
    """V2 forward model (improved)"""
    def __init__(self):
        super().__init__()
        self.conv1a = nn.Conv2d(1, 32, 3, 1, 1)
        self.bn1a = nn.BatchNorm2d(32)
        self.conv1b = nn.Conv2d(32, 32, 3, 1, 1)
        self.bn1b = nn.BatchNorm2d(32)
        self.conv2a = nn.Conv2d(32, 64, 3, 1, 1)
        self.bn2a = nn.BatchNorm2d(64)
        self.conv2b = nn.Conv2d(64, 64, 3, 1, 1)
        self.bn2b = nn.BatchNorm2d(64)
        self.conv3a = nn.Conv2d(64, 128, 3, 1, 1)
        self.bn3a = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.shortcut1 = nn.Conv2d(1, 32, 1, 1, 0)
        self.shortcut2 = nn.Conv2d(32, 64, 1, 1, 0)
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(128*3*3, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 60)
    def forward(self, x):
        x = x.view(-1, 1, 6, 6)
        identity = self.shortcut1(x)
        x = F.relu(self.bn1a(self.conv1a(x)))
        x = self.bn1b(self.conv1b(x))
        x = F.relu(x + identity)
        identity = self.shortcut2(x)
        x = F.relu(self.bn2a(self.conv2a(x)))
        x = self.bn2b(self.conv2b(x))
        x = F.relu(x + identity)
        x = self.pool(x)
        x = F.relu(self.bn3a(self.conv3a(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = F.relu(self.fc3(x))
        return torch.sigmoid(self.fc4(x))

def main():
    print("=" * 60)
    print("SYNTHETIC DATA GENERATION")
    print("=" * 60)
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load dataset for validation
    print("\n1. Loading test dataset (500 samples)...")
    def read_txt_to_2d_list(fp, sym, n):
        with open(fp) as f:
            d = []
            for i, line in enumerate(f):
                if i >= n: break
                s = line.strip()
                if s: d.append([float(x) for x in s.split(sym)])
            return d
    def bin_to_list(fp, n):
        with open(fp) as f:
            d = []
            for i, line in enumerate(f):
                if i >= n: break
                s = line.strip()
                d.append([float(b) for b in s])
            return d
    
    n_test = 500
    st_real = np.array(bin_to_list('C:/holo/dataset/st_36.txt', n_test)).reshape(-1, 6, 6)
    o1 = read_txt_to_2d_list('C:/holo/dataset/opr_530.txt', ' ', n_test)
    o2 = read_txt_to_2d_list('C:/holo/dataset/opr_670.txt', ' ', n_test)
    o3 = read_txt_to_2d_list('C:/holo/dataset/opr_800.txt', ' ', n_test)
    opr_real = np.array([a+b+c for a,b,c in zip(o1, o2, o3)])
    print(f"   Real data: {st_real.shape} patterns, {opr_real.shape} responses")
    print(f"   Range: [{opr_real.min():.4f}, {opr_real.max():.4f}]")
    print(f"   Mean: {opr_real.mean():.4f}, Std: {opr_real.std():.4f}")
    
    st_t = torch.tensor(st_real, dtype=torch.float32).to(device)
    
    # Compare V1 and V2 models
    print("\n2. Comparing forward models...")
    models = {}
    
    # V1
    v1_paths = [
        ('V1_e50_l205', 'C:/holo/4/44033fe50l201.mdl'),
        ('V1_e40_l205', 'C:/holo/4/44033fe40l205.mdl'),
    ]
    for name, path in v1_paths:
        try:
            m = torch.load(path, map_location=device, weights_only=False)
            m.eval()
            with torch.no_grad():
                pred = m(st_t).cpu().numpy()
            mae = float(np.mean(np.abs(pred - opr_real)))
            rmse = float(np.sqrt(np.mean((pred - opr_real)**2)))
            models[name] = {'model': m, 'mae': mae, 'rmse': rmse, 'path': path}
            print(f"   {name}: MAE={mae:.6f}, RMSE={rmse:.6f}")
        except Exception as e:
            print(f"   {name}: ERROR - {e}")
    
    # V2
    v2_paths = [
        ('V2_e35_l193', 'C:/holo/4/forward_v2_best_e35_l193.mdl'),
    ]
    import glob
    for f in sorted(glob.glob('C:/holo/4/forward_v2_best_*.mdl')):
        name = 'V2_' + os.path.basename(f).replace('.mdl', '').replace('forward_v2_best_', '')
        if name not in [k for k in v2_paths]:
            v2_paths.append((name, f))
    
    for name, path in v2_paths:
        try:
            m = torch.load(path, map_location=device, weights_only=False)
            m.eval()
            with torch.no_grad():
                pred = m(st_t).cpu().numpy()
            mae = float(np.mean(np.abs(pred - opr_real)))
            rmse = float(np.sqrt(np.mean((pred - opr_real)**2)))
            models[name] = {'model': m, 'mae': mae, 'rmse': rmse, 'path': path}
            print(f"   {name}: MAE={mae:.6f}, RMSE={rmse:.6f}")
        except Exception as e:
            print(f"   {name}: ERROR - {e}")
    
    # Pick best
    best_name = min(models.keys(), key=lambda k: models[k]['mae'])
    best = models[best_name]
    print(f"\n   Best model: {best_name} (MAE={best['mae']:.6f})")
    
    # Generate synthetic data
    print(f"\n3. Generating 1000 synthetic samples with {best_name}...")
    rng = np.random.default_rng(42)
    synth_pat = rng.integers(0, 2, size=(1000, 6, 6)).astype(np.float32)
    synth_t = torch.tensor(synth_pat, dtype=torch.float32).to(device)
    with torch.no_grad():
        synth_resp = best['model'](synth_t).cpu().numpy()
    
    print(f"   Generated: {synth_resp.shape}")
    print(f"   Range: [{synth_resp.min():.4f}, {synth_resp.max():.4f}]")
    print(f"   Mean: {synth_resp.mean():.4f}, Std: {synth_resp.std():.4f}")
    
    # Save clean 1000-sample version
    out_path = 'C:/holo/4/synthetic_data_1k.txt'
    with open(out_path, 'w') as f:
        for i in range(1000):
            pat = ''.join(str(int(synth_pat[i, r//6, r%6])) for r in range(36))
            resp = ' '.join('{:.6f}'.format(v) for v in synth_resp[i])
            f.write(pat + ' ' + resp + '\n')
    print(f"\n   Saved: {out_path} ({os.path.getsize(out_path)} bytes)")
    
    # Verify format
    with open(out_path) as f:
        first = f.readline().strip()
        parts = first.split()
        print(f"   Format: {len(parts)} parts = 1 pattern ({len(parts[0])} chars) + {len(parts)-1} response values")
        assert len(parts) == 37 or len(parts) == 61, f"Expected 37 or 61 parts, got {len(parts)}"
        assert len(parts[0]) == 36, f"Expected 36-char pattern, got {len(parts[0])}"
        assert len(parts) - 1 == 60, f"Expected 60 response values, got {len(parts)-1}"
    
    # Distribution comparison
    print("\n4. Distribution comparison (real vs synthetic):")
    print(f"   Real:      mean={opr_real.mean():.4f}, std={opr_real.std():.4f}")
    print(f"   Synthetic: mean={synth_resp.mean():.4f}, std={synth_resp.std():.4f}")
    print(f"   Mean diff: {abs(synth_resp.mean() - opr_real.mean()):.4f}")
    print(f"   Std  diff: {abs(synth_resp.std() - opr_real.std()):.4f}")
    
    # Per-wavelength
    print("\n5. Per-wavelength comparison:")
    for i, wl in enumerate(['530nm', '670nm', '800nm']):
        s = i*20
        e = i*20+20
        real = opr_real[:, s:e]
        syn = synth_resp[:, s:e]
        print(f"   {wl}: Real(mean={real.mean():.4f}, std={real.std():.4f}) vs Synth(mean={syn.mean():.4f}, std={syn.std():.4f})")
    
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)

if __name__ == '__main__':
    main()
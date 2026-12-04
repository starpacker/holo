"""
Generate synthetic data using the trained forward neural network model
and compare with the actual dataset to verify accuracy.

Since Lumerical FDTD license is not available, we use the surrogate model
that was trained on the FDTD dataset (44,033 samples, 6×6 binary → 60-dim optical response).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt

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
        self.sig = nn.Sigmoid()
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
# Data Loading Utilities
# ============================================================
def read_txt_to_2d_list(file_path, symbol, dataset_size):
    with open(file_path, 'r') as file:
        data = []
        line_count = 0
        for line in file:
            if line_count >= dataset_size:
                break
            line = line.strip()
            if line:
                row = [float(num) for num in line.split(symbol)]
                data.append(row)
            line_count += 1
        return data

def binary_string_to_bit_list(file_path, dataset_size):
    with open(file_path, 'r') as file:
        data = []
        line_count = 0
        for line in file:
            if line_count >= dataset_size:
                break
            line = line.strip()
            bit_list = [float(bit) for bit in line]
            bit_matrix = [bit_list[i*6:i*6+6] for i in range(len(bit_list) // 6)]
            data.append(bit_matrix)
            line_count += 1
    return data

# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Paths
    model_path = 'C:/holo/4/44033fe50l201.mdl'
    dataset_path = 'C:/holo/dataset/'
    output_dir = 'C:/holo/plots/'
    os.makedirs(output_dir, exist_ok=True)

    # Number of test samples
    n_test = 100

    # Load dataset
    print("Loading dataset...")
    st = binary_string_to_bit_list(os.path.join(dataset_path, 'st_36.txt'), n_test)
    opr1 = read_txt_to_2d_list(os.path.join(dataset_path, 'opr_530.txt'), ' ', n_test)
    opr2 = read_txt_to_2d_list(os.path.join(dataset_path, 'opr_670.txt'), ' ', n_test)
    opr3 = read_txt_to_2d_list(os.path.join(dataset_path, 'opr_800.txt'), ' ', n_test)
    opr = [item1 + item2 + item3 for item1, item2, item3 in zip(opr1, opr2, opr3)]
    print(f"Loaded {len(st)} samples, each with {len(opr[0])} optical response values")

    # Load model
    print(f"Loading forward model from {model_path}...")
    model = torch.load(model_path, map_location=device)
    model = model.to(device)
    model.eval()
    print(f"Model loaded successfully")

    # Convert to tensors
    st_tensor = torch.tensor(st, dtype=torch.float32).to(device)
    opr_tensor = torch.tensor(opr, dtype=torch.float32).to(device)

    # Run inference
    print("Running forward model inference...")
    with torch.no_grad():
        predictions = model(st_tensor)

    # Compute accuracy metrics
    pred_np = predictions.cpu().numpy()
    target_np = opr_tensor.cpu().numpy()

    # Per-sample MAE
    sample_mae = np.mean(np.abs(pred_np - target_np), axis=1)
    # Per-sample RMSE
    sample_rmse = np.sqrt(np.mean((pred_np - target_np)**2, axis=1))
    # Per-element MAE across all samples
    element_mae = np.mean(np.abs(pred_np - target_np), axis=0)

    print("\n" + "="*60)
    print("ACCURACY REPORT: Forward Model vs Dataset")
    print("="*60)
    print(f"Model: 44033fe50l201.mdl")
    print(f"Test samples: {n_test}")
    print(f"Output dimension: {pred_np.shape[1]}")
    print(f"\n--- Per-Sample Metrics ---")
    print(f"Mean MAE:         {np.mean(sample_mae):.6e}")
    print(f"Median MAE:       {np.median(sample_mae):.6e}")
    print(f"Std MAE:          {np.std(sample_mae):.6e}")
    print(f"Min MAE:          {np.min(sample_mae):.6e}")
    print(f"Max MAE:          {np.max(sample_mae):.6e}")
    print(f"Mean RMSE:        {np.mean(sample_rmse):.6e}")
    print(f"95th percentile MAE: {np.percentile(sample_mae, 95):.6e}")
    print(f"\n--- Per-Element Mean MAE (60-dim) ---")
    print(f"Mean:             {np.mean(element_mae):.6e}")
    print(f"Max:              {np.max(element_mae):.6e}")
    print(f"Min:              {np.min(element_mae):.6e}")

    # Show best and worst samples
    best_idx = np.argmin(sample_mae)
    worst_idx = np.argmax(sample_mae)
    print(f"\n--- Best Sample (idx={best_idx}) ---")
    print(f"MAE = {sample_mae[best_idx]:.6e}")
    print(f"Best pattern (6x6):")
    st_best = np.array(st[best_idx])
    print(st_best.reshape(6,6).astype(int))
    print(f"\n--- Worst Sample (idx={worst_idx}) ---")
    print(f"MAE = {sample_mae[worst_idx]:.6e}")
    print(f"Worst pattern (6x6):")
    st_worst = np.array(st[worst_idx])
    print(st_worst.reshape(6,6).astype(int))

    # ============================================================
    # Generate 1000 new synthetic samples
    # ============================================================
    print("\n" + "="*60)
    print("GENERATING SYNTHETIC DATA")
    print("="*60)
    n_synthetic = 1000
    rng = np.random.default_rng(42)
    # Generate random 6x6 binary patterns
    synthetic_patterns = rng.integers(0, 2, size=(n_synthetic, 6, 6)).astype(np.float32)
    synthetic_tensor = torch.tensor(synthetic_patterns, dtype=torch.float32).to(device)

    with torch.no_grad():
        synthetic_responses = model(synthetic_tensor)

    synthetic_responses_np = synthetic_responses.cpu().numpy()

    # Statistics of synthetic data
    print(f"Generated {n_synthetic} synthetic samples")
    print(f"Output shape: {synthetic_responses_np.shape}")
    print(f"Output range: [{synthetic_responses_np.min():.4f}, {synthetic_responses_np.max():.4f}]")
    print(f"Output mean:  {synthetic_responses_np.mean():.4f}")
    print(f"Output std:   {synthetic_responses_np.std():.4f}")

    # Compare with real dataset statistics
    print(f"\nReal dataset statistics:")
    print(f"Output range: [{target_np.min():.4f}, {target_np.max():.4f}]")
    print(f"Output mean:  {target_np.mean():.4f}")
    print(f"Output std:   {target_np.std():.4f}")

    # Save synthetic data
    synthetic_output_path = os.path.join(output_dir, 'synthetic_data.npz')
    np.savez_compressed(synthetic_output_path,
                        patterns=synthetic_patterns,
                        responses=synthetic_responses_np)
    print(f"\nSynthetic data saved to: {synthetic_output_path}")

    # Also save as text for easy inspection
    synthetic_txt_path = 'C:/holo/4/synthetic_data.txt'
    with open(synthetic_txt_path, 'w') as f:
        f.write(f"# Synthetic data generated by forward model (44033fe50l201.mdl)\n")
        f.write(f"# {n_synthetic} samples\n")
        f.write(f"# Each row: 36 binary pattern pixels + 60 optical response values\n")
        for i in range(n_synthetic):
            pattern_str = ''.join(str(int(synthetic_patterns[i, r//6, r%6])) for r in range(36))
            resp_str = ' '.join(f'{v:.6f}' for v in synthetic_responses_np[i])
            f.write(f"{pattern_str} {resp_str}\n")
    print(f"Synthetic data TXT saved to: {synthetic_txt_path}")

    # ============================================================
    # Visualization
    # ============================================================
    # Plot 1: MAE histogram
    plt.figure(figsize=(10, 6))
    plt.hist(sample_mae, bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(np.mean(sample_mae), color='r', linestyle='--', label=f'Mean MAE = {np.mean(sample_mae):.4e}')
    plt.xlabel('Mean Absolute Error')
    plt.ylabel('Count')
    plt.title('Forward Model Prediction Error (100 test samples)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'synthetic_mae_histogram.png'), dpi=150)
    plt.close()
    print(f"\nMAE histogram saved to: {os.path.join(output_dir, 'synthetic_mae_histogram.png')}")

    # Plot 2: Per-element error profile
    plt.figure(figsize=(12, 5))
    element_mae_mean = np.mean(np.abs(pred_np - target_np), axis=0)
    element_mae_std = np.std(np.abs(pred_np - target_np), axis=0)
    plt.errorbar(range(60), element_mae_mean, yerr=element_mae_std, fmt='o-', capsize=3)
    plt.axhline(np.mean(element_mae_mean), color='r', linestyle='--', label=f'Mean = {np.mean(element_mae_mean):.4e}')
    plt.xlabel('Output Element Index')
    plt.ylabel('Mean Absolute Error')
    plt.title('Per-Element Error Profile')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'synthetic_per_element_error.png'), dpi=150)
    plt.close()
    print(f"Per-element error saved to: {os.path.join(output_dir, 'synthetic_per_element_error.png')}")

    # Plot 3: Best vs worst prediction comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for idx, label, row in [(best_idx, 'Best', 0), (worst_idx, 'Worst', 1)]:
        # Pattern
        axes[row, 0].imshow(np.array(st[idx]).reshape(6,6), cmap='gray', vmin=0, vmax=1)
        axes[row, 0].set_title(f'{label} Sample (idx={idx})\nPattern MAE={sample_mae[idx]:.4e}')
        axes[row, 0].axis('off')
        # Prediction vs target
        axes[row, 1].plot(target_np[idx], 'b-', label='Dataset', alpha=0.7)
        axes[row, 1].plot(pred_np[idx], 'r--', label='Prediction', alpha=0.7)
        axes[row, 1].set_title(f'{label}: 60-dim Response')
        axes[row, 1].legend(fontsize=8)
        axes[row, 1].grid(True, alpha=0.3)
        # Scatter
        axes[row, 2].scatter(target_np[idx], pred_np[idx], s=10, alpha=0.6)
        min_val = min(target_np[idx].min(), pred_np[idx].min())
        max_val = max(target_np[idx].max(), pred_np[idx].max())
        axes[row, 2].plot([min_val, max_val], [min_val, max_val], 'r--')
        axes[row, 2].set_xlabel('Dataset')
        axes[row, 2].set_ylabel('Prediction')
        axes[row, 2].set_title(f'{label}: Ideal vs Actual')
        axes[row, 2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'synthetic_best_worst.png'), dpi=150)
    plt.close()
    print(f"Best/worst comparison saved to: {os.path.join(output_dir, 'synthetic_best_worst.png')}")

    # Plot 4: Distribution comparison (real vs synthetic)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, (wl, ax) in enumerate(zip(['530nm', '670nm', '800nm'], axes)):
        real_vals = target_np[:, i*20:(i+1)*20].flatten()
        syn_vals = synthetic_responses_np[:, i*20:(i+1)*20].flatten()
        ax.hist(real_vals, bins=50, alpha=0.5, label=f'Real ({wl})', density=True)
        ax.hist(syn_vals, bins=50, alpha=0.5, label=f'Synthetic ({wl})', density=True)
        ax.set_xlabel('Response value')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.suptitle('Distribution Comparison: Real Dataset vs Synthetic Data')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'synthetic_distribution_comparison.png'), dpi=150)
    plt.close()
    print(f"Distribution comparison saved to: {os.path.join(output_dir, 'synthetic_distribution_comparison.png')}")

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Forward model prediction accuracy (MAE): {np.mean(sample_mae):.6e}")
    print(f"Generated {n_synthetic} synthetic samples")
    print(f"All plots saved to: {output_dir}")
    print(f"Model: {model_path}")
    print("="*60)
"""
Generate new FDTD simulation data using Lumerical.
Creates new binary 6x6 patterns and runs them through Lumerical FDTD
to get the optical response at 3 wavelengths (530nm, 670nm, 800nm).

Usage:
    conda activate mappo
    python generate_fdtd_data.py

Output:
    - dataset/new_st.txt        : new binary patterns (appended to existing)
    - dataset/new_opr_530.txt   : new optical responses at 530nm
    - dataset/new_opr_670.txt   : new optical responses at 670nm
    - dataset/new_opr_800.txt   : new optical responses at 800nm
"""
import os
import subprocess
import numpy as np
import sys
import time
import random
import argparse

# ============================================================
# PATH CONFIG
# ============================================================
LUMERICAL_EXE = r"C:/Program Files/Lumerical/v241/bin/fdtd-solutions.exe"
WORKDIR = r"C:/holo/fdtd"
DATASET_DIR = r"C:/holo/dataset"

FSP_FILE = "Double-sided.fsp"
LSF_TEMPLATE = "Double-sided_template.lsf"
LSF_RUN = "Double-sided_run.lsf"
LOG_FILE = "fdtd.log"
OUTPUT_FILE = "single_data.txt"

# ============================================================
# BASIC UTILITIES
# ============================================================
def bit_matrix_to_index(bit_matrix):
    """
    6x6 binary matrix -> pixel_index (1~63)
    """
    bit_matrix = np.asarray(bit_matrix, dtype=np.float32)
    flat = bit_matrix.reshape(-1)
    index = []
    for i, v in enumerate(flat):
        if v > 0.5:
            index.append(i + 1)
    return index

def index_to_bit_matrix(index):
    """
    pixel_index -> 6x6 binary matrix
    """
    bit_matrix = np.zeros(36, dtype=np.float32)
    for i in index:
        if 1 <= i <= 36:
            bit_matrix[i-1] = 1.0
    return bit_matrix.reshape(6, 6)

# ============================================================
# LSF HANDLING
# ============================================================
def write_lsf_with_index(pixel_index):
    """Write the LSF file with the given pixel index."""
    index_str = ",".join(str(i) for i in pixel_index)
    replacement = f"pixel_index=[{index_str}];\n"

    with open(os.path.join(WORKDIR, LSF_TEMPLATE), "r", encoding="utf-8") as f:
        lines = f.readlines()

    out = []
    replaced = False
    for line in lines:
        if "pixel_index=[" in line:
            out.append(replacement)
            replaced = True
        else:
            out.append(line)

    if not replaced:
        raise RuntimeError("pixel_index=[...] not found in LSF")

    with open(os.path.join(WORKDIR, LSF_RUN), "w", encoding="utf-8") as f:
        f.writelines(out)

# ============================================================
# RUN LUMERICAL
# ============================================================
def run_lumerical(timeout_sec=300):
    """Run Lumerical FDTD simulation."""
    log_path = os.path.join(WORKDIR, LOG_FILE)
    if os.path.exists(log_path):
        os.remove(log_path)

    cmd = [
        LUMERICAL_EXE,
        FSP_FILE,
        "-nw",
        "-run", LSF_RUN
    ]

    proc = subprocess.Popen(
        cmd,
        cwd=WORKDIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        raise RuntimeError("Lumerical timed out")

    if proc.returncode != 0:
        print(stdout)
        print(stderr)
        raise RuntimeError("Lumerical crashed")

# ============================================================
# EXTRACT 60-D SPECTRUM (same as test_fdtd_vs_dataset.py)
# ============================================================
def extract_full_spectrum():
    """Extract the 60-dimensional optical response from Lumerical output."""
    path = os.path.join(WORKDIR, OUTPUT_FILE)
    if not os.path.exists(path):
        raise RuntimeError("single_data.txt not generated")

    with open(path, "r") as f:
        lines = f.readlines()

    # First line is pixel_index, skip
    data_lines = lines[1:]
    data = np.array(
        [[complex(x.replace("i", "j")) for x in line.split()]
         for line in data_lines],
        dtype=np.complex64
    )

    # data shape: (103, 16)
    # Take 3 wavelengths: 530nm, 670nm, 800nm
    # Frequency range: 520nm to 1030nm? Let's check the indices
    # Based on existing code: 530//10 - 52 = 1, 670//10 - 52 = 15, 800//10 - 52 = 28
    wl_idx = [530//10 - 52, 670//10 - 52, 800//10 - 52]
    # wl_idx = [1, 15, 28]  # For 530nm, 670nm, 800nm

    result = []
    for idx in wl_idx:
        row = data[idx]
        # (Exx, Eyy, Exy, Eyx) forward only
        T = np.array([[row[0], row[2]],
                      [row[3], row[1]]], dtype=np.complex64)

        # pol = 10
        pol = 10
        A = np.array([[np.cos(i/pol*np.pi),
                       np.sin(i/pol*np.pi)] for i in range(pol)])

        for i in range(pol):
            val = A[i] @ T @ A[i].T
            result.append(np.real(val))
            result.append(np.imag(val))

    return np.array(result, dtype=np.float32)

# ============================================================
# SINGLE SAMPLE API
# ============================================================
def simulate_one(pixel_index, verbose=True):
    """
    Run one simulation and return the 60-dim optical response.
    """
    write_lsf_with_index(pixel_index)
    run_lumerical()
    spectrum = extract_full_spectrum()
    return spectrum

# ============================================================
# PATTERN GENERATION
# ============================================================
def generate_random_patterns(n, fill_prob=0.3):
    """
    Generate n random 6x6 binary patterns.
    fill_prob: probability of a pixel being 1 (active)
    """
    patterns = []
    for _ in range(n):
        # Ensure at least 1 pixel is active
        while True:
            pattern = (np.random.random(36) < fill_prob).astype(np.float32)
            if np.sum(pattern) > 0:
                break
        patterns.append(pattern.reshape(6, 6))
    return patterns

def generate_letter_patterns():
    """
    Generate patterns that look like letters (A-Z) on a 6x6 grid.
    """
    letter_patterns = {
        'A': [
            [0,0,1,1,0,0],
            [0,1,0,0,1,0],
            [1,0,0,0,0,1],
            [1,1,1,1,1,1],
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
        ],
        'B': [
            [1,1,1,1,0,0],
            [1,0,0,0,1,0],
            [1,1,1,1,0,0],
            [1,0,0,0,1,0],
            [1,0,0,0,1,0],
            [1,1,1,1,0,0],
        ],
        'C': [
            [0,1,1,1,1,0],
            [1,0,0,0,0,1],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,1],
            [0,1,1,1,1,0],
        ],
        'D': [
            [1,1,1,1,0,0],
            [1,0,0,0,1,0],
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
            [1,0,0,0,1,0],
            [1,1,1,1,0,0],
        ],
        'E': [
            [1,1,1,1,1,1],
            [1,0,0,0,0,0],
            [1,1,1,1,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,1,1,1,1,1],
        ],
        'F': [
            [1,1,1,1,1,1],
            [1,0,0,0,0,0],
            [1,1,1,1,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
        ],
        'H': [
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
            [1,1,1,1,1,1],
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
        ],
        'L': [
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,1,1,1,1,1],
        ],
        'P': [
            [1,1,1,1,1,0],
            [1,0,0,0,0,1],
            [1,1,1,1,1,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
            [1,0,0,0,0,0],
        ],
        'R': [
            [1,1,1,1,1,0],
            [1,0,0,0,0,1],
            [1,1,1,1,1,0],
            [1,0,0,1,0,0],
            [1,0,0,0,1,0],
            [1,0,0,0,0,1],
        ],
        'S': [
            [0,1,1,1,1,0],
            [1,0,0,0,0,1],
            [0,1,1,1,1,0],
            [0,0,0,0,0,1],
            [1,0,0,0,0,1],
            [0,1,1,1,1,0],
        ],
        'T': [
            [1,1,1,1,1,1],
            [0,0,1,1,0,0],
            [0,0,1,1,0,0],
            [0,0,1,1,0,0],
            [0,0,1,1,0,0],
            [0,0,1,1,0,0],
        ],
        'U': [
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
            [1,0,0,0,0,1],
            [0,1,1,1,1,0],
        ],
        'X': [
            [1,0,0,0,0,1],
            [0,1,0,0,1,0],
            [0,0,1,1,0,0],
            [0,0,1,1,0,0],
            [0,1,0,0,1,0],
            [1,0,0,0,0,1],
        ],
        'Z': [
            [1,1,1,1,1,1],
            [0,0,0,1,0,0],
            [0,0,1,0,0,0],
            [0,1,0,0,0,0],
            [1,0,0,0,0,0],
            [1,1,1,1,1,1],
        ],
    }
    return [np.array(p, dtype=np.float32) for p in letter_patterns.values()]

def generate_diagonal_patterns():
    """Generate patterns with diagonal lines at various angles."""
    patterns = []
    for start in range(6):
        pattern = np.zeros((6, 6), dtype=np.float32)
        for i in range(6):
            pattern[i, (start + i) % 6] = 1.0
        patterns.append(pattern)
        # Anti-diagonal
        pattern = np.zeros((6, 6), dtype=np.float32)
        for i in range(6):
            pattern[i, (start - i) % 6] = 1.0
        patterns.append(pattern)
    return patterns

def generate_fill_patterns():
    """Generate patterns with different fill ratios."""
    patterns = []
    for fill_ratio in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        # Generate a few random patterns with this fill ratio
        for _ in range(3):
            pattern = np.zeros(36, dtype=np.float32)
            n_active = max(1, int(36 * fill_ratio))
            indices = np.random.choice(36, n_active, replace=False)
            pattern[indices] = 1.0
            patterns.append(pattern.reshape(6, 6))
    return patterns

def generate_all_designer_patterns():
    """Generate all curated patterns for diverse coverage."""
    patterns = []
    patterns.extend(generate_letter_patterns())
    patterns.extend(generate_diagonal_patterns())
    patterns.extend(generate_fill_patterns())
    return patterns

# ============================================================
# MAIN BATCH GENERATION
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Generate FDTD data')
    parser.add_argument('--n_random', type=int, default=10,
                        help='Number of random patterns to simulate')
    parser.add_argument('--include_designer', action='store_true',
                        help='Include curated designer patterns')
    parser.add_argument('--dry_run', action='store_true',
                        help='Only generate patterns, no simulation')
    parser.add_argument('--start_from', type=int, default=0,
                        help='Start index for naming (for resuming)')
    parser.add_argument('--output_dir', type=str, default=DATASET_DIR,
                        help='Output directory for generated data')
    args = parser.parse_args()

    # ============================================================
    # Generate patterns
    # ============================================================
    patterns = []
    pattern_names = []

    if args.include_designer:
        designer = generate_all_designer_patterns()
        patterns.extend(designer)
        pattern_names.extend([f"designer_{i}" for i in range(len(designer))])
        print(f"Generated {len(designer)} designer patterns")

    random_patterns = generate_random_patterns(args.n_random)
    patterns.extend(random_patterns)
    pattern_names.extend([f"random_{i}" for i in range(args.n_random)])
    print(f"Generated {args.n_random} random patterns")

    total = len(patterns)
    print(f"Total patterns to simulate: {total}")

    if args.dry_run:
        print("DRY RUN: Pattern summary:")
        for i, (pat, name) in enumerate(zip(patterns, pattern_names)):
            idx = bit_matrix_to_index(pat)
            active = len(idx)
            print(f"  [{i}] {name}: {active} active pixels, index={idx}")
        return

    # ============================================================
    # Prepare output files
    # ============================================================
    os.makedirs(args.output_dir, exist_ok=True)

    # Use a single output file for all generated data
    st_file = os.path.join(args.output_dir, "new_st.txt")
    opr530_file = os.path.join(args.output_dir, "new_opr_530.txt")
    opr670_file = os.path.join(args.output_dir, "new_opr_670.txt")
    opr800_file = os.path.join(args.output_dir, "new_opr_800.txt")

    # ============================================================
    # Run simulations
    # ============================================================
    success_count = 0
    fail_count = 0
    start_time = time.time()

    for i, (pat, name) in enumerate(zip(patterns, pattern_names)):
        pixel_index = bit_matrix_to_index(pat)

        # Convert pattern back to binary string
        flat = pat.reshape(-1)
        bit_string = "".join(str(int(v)) for v in flat)

        print(f"\n[{i+1}/{total}] Simulating {name}...")
        print(f"  Pixel index: {pixel_index}")
        print(f"  Bit string: {bit_string}")

        try:
            spectrum = simulate_one(pixel_index)
            # spectrum is 60-dim: [530nm_real0,530nm_imag0,...,530nm_real9,530nm_imag9,
            #                       670nm_real0,...,670nm_imag9,
            #                       800nm_real0,...,800nm_imag9]
            opr_530 = spectrum[0:20]
            opr_670 = spectrum[20:40]
            opr_800 = spectrum[40:60]

            # Write to output files
            with open(st_file, 'a') as f:
                f.write(bit_string + '\n')
            with open(opr530_file, 'a') as f:
                f.write(' '.join(f'{v:.10f}' for v in opr_530) + '\n')
            with open(opr670_file, 'a') as f:
                f.write(' '.join(f'{v:.10f}' for v in opr_670) + '\n')
            with open(opr800_file, 'a') as f:
                f.write(' '.join(f'{v:.10f}' for v in opr_800) + '\n')

            success_count += 1
            elapsed = time.time() - start_time
            avg_time = elapsed / (i + 1)
            remaining = avg_time * (total - i - 1)
            print(f"  ✓ Done. Total elapsed: {elapsed:.1f}s, "
                  f"Avg: {avg_time:.1f}s/sample, "
                  f"ETA: {remaining:.1f}s")

        except Exception as e:
            fail_count += 1
            print(f"  ✗ FAILED: {e}")
            # Write a placeholder for failed samples
            with open(st_file, 'a') as f:
                f.write(bit_string + '\n')
            placeholder = ' '.join(['0.0'] * 20)
            with open(opr530_file, 'a') as f:
                f.write(placeholder + '\n')
            with open(opr670_file, 'a') as f:
                f.write(placeholder + '\n')
            with open(opr800_file, 'a') as f:
                f.write(placeholder + '\n')

    # ============================================================
    # Summary
    # ============================================================
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"GENERATION COMPLETE")
    print(f"  Total samples: {total}")
    print(f"  Successful:    {success_count}")
    print(f"  Failed:        {fail_count}")
    print(f"  Total time:    {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"  Avg time:      {total_time/total:.1f}s/sample")
    print(f"  Output files:")
    print(f"    {st_file}")
    print(f"    {opr530_file}")
    print(f"    {opr670_file}")
    print(f"    {opr800_file}")

if __name__ == "__main__":
    main()
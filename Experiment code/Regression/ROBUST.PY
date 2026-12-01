import os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy import interpolate
import argparse
 
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
 
def robust_gaussian(arr, sigma=5, trim_fraction=0.25):
    arr = np.array(arr, dtype=float)
    if len(arr) < 2:
        return arr
 
    # Aggressive trimming
    sorted_arr = np.sort(arr)
    n = len(sorted_arr)
    trim_count = int(n * trim_fraction / 2)
    if trim_count > 0 and trim_count < n // 2:
        trimmed_arr = sorted_arr[trim_count:-trim_count]
        trimmed_mean = np.mean(trimmed_arr)
        trimmed_std = np.std(trimmed_arr)
        lower_bound = trimmed_mean - 1.0 * trimmed_std
        upper_bound = trimmed_mean + 1.0 * trimmed_std
        arr_trimmed = np.clip(arr, lower_bound, upper_bound)
    else:
        arr_trimmed = arr.copy()
 
    # Adaptive anomaly correction (slope-based)
    arr_corr = arr_trimmed.copy()
    z_diff = np.diff(arr_corr)
    z_std = np.std(z_diff)
    z_mean = np.mean(z_diff)
    upper_threshold = z_mean + 2.5 * z_std
    lower_threshold = z_mean - 2.0 * z_std
    for i in range(len(arr_corr)-1):
        slope = arr_corr[i+1] - arr_corr[i]
        if slope > upper_threshold:
            arr_corr[i+1] = arr_corr[i] + upper_threshold * 0.5
        elif slope < lower_threshold:
            arr_corr[i] = arr_corr[i+1] + abs(lower_threshold) * 0.5
 
    # Multi-pass Gaussian smoothing
    smoothed = arr_corr.copy()
    for s in [sigma*2.5, sigma*2.0, sigma*1.5, sigma, sigma*0.8, sigma*0.5]:
        smoothed = gaussian_filter1d(smoothed, sigma=s)
    if len(smoothed) >= 7:
        from scipy.signal import medfilt
        kernel_size = min(5, len(smoothed) if len(smoothed) % 2 == 1 else len(smoothed) - 1)
        smoothed_med = medfilt(smoothed, kernel_size=kernel_size)
        smoothed = 0.85 * smoothed + 0.15 * smoothed_med
        smoothed = gaussian_filter1d(smoothed, sigma=sigma*0.3)
    for _ in range(2):
        smoothed = gaussian_filter1d(smoothed, sigma=1.0)
 
    # Final outlier interpolation
    z_std_final = np.std(smoothed)
    z_mean_final = np.mean(smoothed)
    outlier_mask = np.abs(smoothed - z_mean_final) > (3 * z_std_final)
    if np.any(outlier_mask) and not np.all(outlier_mask):
        clean_indices = np.where(~outlier_mask)[0]
        outlier_indices = np.where(outlier_mask)[0]
        if len(clean_indices) >= 2:
            f = interpolate.interp1d(clean_indices, smoothed[clean_indices], kind='linear', bounds_error=False, fill_value='extrapolate')
            smoothed[outlier_indices] = f(outlier_indices)
        else:
            smoothed[outlier_indices] = z_mean_final
 
    return smoothed
 
def process_csv(input_path, output_path, sigma=5, trim_fraction=0.25):
    df = pd.read_csv(input_path, header=None)
    if df.shape[1] < 3:
        print(f"Skip {input_path}: not enough columns")
        return
    df = df.iloc[:, :3]
    df.columns = ['x', 'y', 'z']
    df['x'] = pd.to_numeric(df['x'], errors='coerce')
    df['y'] = pd.to_numeric(df['y'], errors='coerce')
    df['z'] = pd.to_numeric(df['z'], errors='coerce')
    df = df.dropna(subset=['x', 'y', 'z'])
    x = df['x'].to_numpy(dtype=float)
    y = df['y'].to_numpy(dtype=float)
    z = df['z'].to_numpy(dtype=float)
    if len(z) < 2:
        print(f"Skip {input_path}: not enough valid data")
        return
    z_smooth = robust_gaussian(z, sigma=sigma, trim_fraction=trim_fraction)
    out_df = pd.DataFrame({'x': x, 'y': y, 'z': z_smooth})
    ensure_dir(os.path.dirname(output_path))
    out_df.to_csv(output_path, index=False, header=False)
    print(f"Saved: {output_path}")
 
def main():
    """
    Usage:
      python robust_gaussian.py
        - ใช้ input จากโฟลเดอร์ Dataset/csv_files และ output ไปที่ Dataset/Smooth_origin_z/z_robust_gaussian (default)
      python robust_gaussian.py --input <input_folder> --output <output_folder> --sigma <sigma> --trim <trim_fraction>
        - กำหนด path และพารามิเตอร์ smoothing ได้เอง
 
    ตัวอย่าง:
      python robust_gaussian.py
      python robust_gaussian.py --input Dataset/csv_files --output Dataset/Smooth_origin_z/z_robust_gaussian --sigma 6 --trim 0.3
    """
    parser = argparse.ArgumentParser(description='Robust Gaussian smoothing for CSV trajectory data')
    parser.add_argument('--input', '-i', default='Dataset/csv_files', help='Input folder containing CSV files')
    parser.add_argument('--output', '-o', default='Dataset/Smooth_origin_z/z_robust_gaussian', help='Output folder')
    parser.add_argument('--sigma', type=float, default=5.0, help='Gaussian sigma (default: 5.0)')
    parser.add_argument('--trim', type=float, default=0.25, help='Trim fraction (default: 0.25)')
    args = parser.parse_args()
 
    if not any(vars(args).values()):
        print(main.__doc__)
 
    ensure_dir(args.output)
    csv_files = [f for f in os.listdir(args.input) if f.endswith('.csv')]
    print(f"Found {len(csv_files)} CSV files in {args.input}")
    for filename in csv_files:
        input_path = os.path.join(args.input, filename)
        output_path = os.path.join(args.output, f"RobustGaussian_{filename}")
        process_csv(input_path, output_path, sigma=args.sigma, trim_fraction=args.trim)
    print("Robust Gaussian smoothing completed.")
 
if __name__ == "__main__":
    main()

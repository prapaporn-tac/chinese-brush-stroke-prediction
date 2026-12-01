import os
import numpy as np
import pandas as pd
from tsmoothie.smoother import LowessSmoother
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import PolynomialFeatures
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def smooth_gaussian(arr, sigma=1, manual_window=3):
    """
    Apply Gaussian smoothing to the array.
    If manual_window is provided, it overrides the default sigma-based window size.
    """
    if manual_window is not None:
        # Use manual window size for Gaussian smoothing
        kernel = np.exp(-0.5 * (np.arange(-manual_window, manual_window + 1) / sigma) ** 2)
        kernel /= kernel.sum()
        return np.convolve(arr, kernel, mode='same')
    return gaussian_filter1d(arr, sigma=sigma)

def smooth_lasso(arr, alpha=0.5):
    x = np.arange(len(arr)).reshape(-1, 1)
    model = Lasso(alpha=alpha, max_iter=10000)
    model.fit(x, arr)
    return model.predict(x)

def smooth_linear(arr):
    x = np.arange(len(arr)).reshape(-1, 1)
    
    # คำนวณ weight (ค่าผิดปกติได้ weight น้อย)
    median_val = np.median(arr)
    weights = 1 / (1 + np.abs(arr - median_val))  # ค่าห่างจาก median = weight น้อย
    
    model = LinearRegression()
    model.fit(x, arr, sample_weight=weights)  # ใช้ weight
    return model.predict(x)

def smooth_lowess(arr, frac=0.1, iters=5):
    arr = np.array(arr).reshape(1, -1)
    smoother = LowessSmoother(smooth_fraction=frac, iterations=iters)
    smoother.smooth(arr)
    return smoother.smooth_data[0]

def smooth_polynomial(arr, degree=2):
    x = np.arange(len(arr)).reshape(-1, 1)
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(x)
    model = LinearRegression()
    model.fit(X_poly, arr)
    return model.predict(X_poly)

def smooth_savgol(arr, window=3, polyorder=1):
    arr = np.array(arr)
    if len(arr) < window:
        return arr
    if window % 2 == 0:
        window += 1
    return savgol_filter(arr, window_length=window, polyorder=polyorder)

def smooth_direct(arr, method_func):
    """
    Smooth values directly using a specific smoothing method without any anomaly detection.
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr
    
    # Apply smoothing method directly
    return method_func(arr)

def process_and_save_xyz(input_folder, output_root, distance_threshold=50):
    methods = {
        "Gaussian": smooth_gaussian,
        "Lasso": smooth_lasso,
        "Linear": smooth_linear,
        "Lowess": smooth_lowess,
        "Polynomial": smooth_polynomial,
        "Savgol": smooth_savgol
    }
    for filename in os.listdir(input_folder):
        if filename.endswith('.csv'):
            print(f"Processing file: {filename}")
            file_path = os.path.join(input_folder, filename)
            try:
                df = pd.read_csv(file_path, header=None)
                if df.shape[1] < 3:
                    print(f"Skip {filename}: not enough columns")
                    continue
                df = df.iloc[:, :3]
                df.columns = ['x', 'y', 'z']
                # Convert to numeric and drop NaN
                df['x'] = pd.to_numeric(df['x'], errors='coerce')
                df['y'] = pd.to_numeric(df['y'], errors='coerce')
                df['z'] = pd.to_numeric(df['z'], errors='coerce')
                df = df.dropna(subset=['x', 'y', 'z'])
                x = df['x'].to_numpy(dtype=float)
                y = df['y'].to_numpy(dtype=float)
                z = df['z'].to_numpy(dtype=float)
                if len(z) < 2:
                    print(f"Skip {filename}: not enough data")
                    continue

                # --- Split into segments by distance threshold ---
                segments = []
                seg_start = 0
                for i in range(1, len(x)):
                    dist = np.hypot(x[i] - x[i-1], y[i] - y[i-1])
                    if dist > distance_threshold:
                        segments.append((seg_start, i))
                        seg_start = i
                segments.append((seg_start, len(x)))

                name_no_ext = os.path.splitext(filename)[0]

                for method_name, func in methods.items():
                    try:
                        print(f"  Smoothing z directly ({method_name})...")
                        x_all, y_all, z_smooth_all = [], [], []
                        for seg_start, seg_end in segments:
                            x_seg = x[seg_start:seg_end]
                            y_seg = y[seg_start:seg_end]
                            z_seg = z[seg_start:seg_end]
                            if seg_end - seg_start < 2:
                                x_all.extend(x_seg)
                                y_all.extend(y_seg)
                                z_smooth_all.extend(z_seg)
                            else:
                                z_smooth = smooth_direct(z_seg, func)
                                x_all.extend(x_seg)
                                y_all.extend(y_seg)
                                z_smooth_all.extend(z_smooth)
                        out_df = pd.DataFrame({
                            'x': x_all,
                            'y': y_all,
                            'z': z_smooth_all
                        })
                        folder_name = f"z_not_filter_{method_name.lower()}"  # e.g. z_not_filter_gaussian
                        out_dir = os.path.join(output_root, folder_name)
                        ensure_dir(out_dir)
                        out_name = f"z_not_filter_{method_name}_{name_no_ext}.csv"  # e.g. z_not_filter_Gaussian_file.csv
                        out_path = os.path.join(out_dir, out_name)
                        out_df.to_csv(out_path, index=False, header=False)
                    except Exception as e:
                        print(f"Error smoothing {filename} with {method_name}: {e}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    input_folder = "csv_files"
    output_root = "Smooth_origin_z_Not_Filter"
    process_and_save_xyz(input_folder, output_root)

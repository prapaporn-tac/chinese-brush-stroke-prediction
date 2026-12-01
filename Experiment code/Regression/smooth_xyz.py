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

# UPDATED Gaussian smoother ----------------------------------------------------

def smooth_gaussian(arr, sigma=2, manual_window=None, mode='nearest'):
    """
    Gaussian smoothing.
    - If manual_window is None (default) use scipy.ndimage.gaussian_filter1d with the given sigma.
    - If manual_window is an integer N, build an explicit kernel of size (2*N+1).
    Edge handling uses 'mode' (default 'nearest') for gaussian_filter1d or zero-padding for manual kernel.
    """
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return arr
    if manual_window is None:
        # Standard gaussian filter (avoids over-smoothing tiny segments when window was forced before)
        return gaussian_filter1d(arr, sigma=sigma, mode=mode)
    # Manual kernel path (kept for experimentation)
    half = int(manual_window)
    idx = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (idx / float(sigma)) ** 2)
    kernel /= kernel.sum()
    return np.convolve(arr, kernel, mode='same')

def smooth_lasso(arr, alpha=0.1):
    x = np.arange(len(arr)).reshape(-1, 1)
    model = Lasso(alpha=alpha, max_iter=10000)
    model.fit(x, arr)
    return model.predict(x)

def smooth_linear(arr):
    x = np.arange(len(arr)).reshape(-1, 1)
    model = LinearRegression()
    model.fit(x, arr)
    return model.predict(x)

def smooth_lowess(arr, frac=0.3, iters=5):
    arr = np.array(arr).reshape(1, -1)
    smoother = LowessSmoother(smooth_fraction=frac, iterations=iters)
    smoother.smooth(arr)
    return smoother.smooth_data[0]

def smooth_polynomial(arr, degree=3):
    x = np.arange(len(arr)).reshape(-1, 1)
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(x)
    model = LinearRegression()
    model.fit(X_poly, arr)
    return model.predict(X_poly)

def smooth_savgol(arr, window=5, polyorder=2):
    arr = np.array(arr)
    if len(arr) < window:
        return arr
    if window % 2 == 0:
        window += 1
    return savgol_filter(arr, window_length=window, polyorder=polyorder)

def detect_anomalies(arr, threshold=20, slope_threshold=10):
    """
    Detect anomalies in the array based on threshold and slope.
    Returns a boolean array where True indicates an anomaly.
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return np.zeros_like(arr, dtype=bool)

    # Detect anomalies based on value threshold
    is_anomaly = np.logical_or(arr > threshold, arr < 0)

    # Detect anomalies based on slope
    slopes = np.diff(arr, prepend=arr[0])
    is_anomaly = np.logical_or(is_anomaly, np.abs(slopes) > slope_threshold)

    return is_anomaly

def smooth_z_with_anomaly_correction(arr, method_func, threshold=20, slope_threshold=10):
    """
    Smooth z values with anomaly correction using a specific smoothing method.
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr

    # Detect anomalies
    is_anomaly = detect_anomalies(arr, threshold=threshold, slope_threshold=slope_threshold)

    # Apply smoothing method
    arr_smooth = method_func(arr)

    # Replace anomalies with smoothed values
    arr_final = arr.copy()
    arr_final[is_anomaly] = arr_smooth[is_anomaly]

    return arr_final

def smooth_xy_direct(arr, method_func):
    """
    Smooth x or y values directly using a specific smoothing method without anomaly detection.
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

                for method_name, func in methods.items():
                    try:
                        print(f"  Smoothing xyz with {method_name}...")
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
                                # Smooth x and y directly without anomaly detection
                                x_smooth = smooth_xy_direct(x_seg, func)
                                y_smooth = smooth_xy_direct(y_seg, func)
                                # Smooth z with anomaly correction
                                z_smooth = smooth_z_with_anomaly_correction(z_seg, func)
                                x_all.extend(x_smooth)
                                y_all.extend(y_smooth)
                                z_smooth_all.extend(z_smooth)
                        out_df = pd.DataFrame({
                            'x': x_all,
                            'y': y_all,
                            'z': z_smooth_all
                        })
                        folder_name = f"xyz_{method_name.lower()}"  # e.g. xyz_gaussian
                        out_dir = os.path.join(output_root, folder_name)
                        ensure_dir(out_dir)
                        out_name = f"xyz_{method_name}_{filename}"  # e.g. xyz_Gaussian_ORIGIN....csv
                        out_path = os.path.join(out_dir, out_name)
                        out_df.to_csv(out_path, index=False, header=False)
                    except Exception as e:
                        print(f"Error smoothing {filename} with {method_name}: {e}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    input_folder = "csv_files"
    output_root = "Smooth_origin_xyz"
    process_and_save_xyz(input_folder, output_root)

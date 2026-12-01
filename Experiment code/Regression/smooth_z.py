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

def smooth_tgaussian(arr, sigma=1, n_sigma=2):
    """
    TGAUSSIAN-based anomaly detection and correction (fix only anomalous points)
    T = Threshold filtering + GAUSSIAN = Gaussian filter as anomaly detector
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 3:
        return arr
    
    # Step 1: Apply initial slope-based outlier detection (T part - exactly like TLOWESS)
    corrected_arr = arr.copy()
    for i in range(len(arr)-1):
        depth_value1 = arr[i]
        depth_value2 = arr[i+1]
        
        if depth_value1 is not None and depth_value2 is not None and not np.isnan(depth_value1) and not np.isnan(depth_value2):
            slope = depth_value2 - depth_value1
            
            if slope > 12:
                # If slope exceeds positive threshold, fix depth_value2
                corrected_arr[i+1] = depth_value1
            elif slope < -5:
                # If slope exceeds negative threshold, fix depth_value1  
                corrected_arr[i] = depth_value2
    
    if len(corrected_arr) < 3:
        return corrected_arr
    
    # Step 2: Use Gaussian filter to create reference pattern (GAUSSIAN part)
    gaussian_smoothed = gaussian_filter1d(corrected_arr, sigma=sigma)
    
    # Calculate residuals and standard deviation for anomaly detection
    residuals = corrected_arr - gaussian_smoothed
    std_deviation = np.std(residuals)
    
    # Step 3: Detect anomalies using hard threshold + Gaussian bounds (like TLOWESS)
    is_anomaly = np.logical_or(
        corrected_arr > 20,  # Hard threshold (like TLOWESS)
        np.abs(residuals) > n_sigma * std_deviation  # Gaussian-based bounds
    )
    
    # Keep original array, fix only anomalous points
    final_corrected = corrected_arr.copy()
    if np.any(is_anomaly):
        # Replace anomalies with mean of non-anomalous values
        non_anomaly_values = corrected_arr[~is_anomaly]
        if len(non_anomaly_values) > 0:
            replacement_value = np.mean(non_anomaly_values)
            final_corrected[is_anomaly] = replacement_value
    
    return final_corrected

def smooth_gaussian_pure(arr, sigma=1, n_sigma=2):
    """
    Pure Gaussian filter-based anomaly detection and correction (fix only anomalous points)
    No threshold pre-processing - uses only Gaussian statistical bounds
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 3:
        return arr
    
    # Apply Gaussian filter directly (no threshold pre-processing)
    gaussian_smoothed = gaussian_filter1d(arr, sigma=sigma)
    
    # Calculate residuals and standard deviation for anomaly detection
    residuals = arr - gaussian_smoothed
    std_deviation = np.std(residuals)
    
    # Detect anomalies using only Gaussian bounds (pure statistical approach)
    is_anomaly = np.abs(residuals) > n_sigma * std_deviation
    
    # Keep original array, fix only anomalous points
    corrected_arr = arr.copy()
    if np.any(is_anomaly):
        # Replace anomalies with mean of non-anomalous values
        non_anomaly_values = arr[~is_anomaly]
        if len(non_anomaly_values) > 0:
            replacement_value = np.mean(non_anomaly_values)
            corrected_arr[is_anomaly] = replacement_value
    
    return corrected_arr

def smooth_lasso(arr, alpha=0.1):
    """
    Lasso-based anomaly detection and correction (fix only anomalous points)
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr
        
    # Convert to numpy array
    all_depth_values = np.array(arr).reshape(-1, 1)
    
    # Use Lasso regression for pattern detection
    model = Lasso(alpha=alpha)
    model.fit(np.arange(len(all_depth_values)).reshape(-1, 1), all_depth_values)
    smoothed_values = model.predict(np.arange(len(all_depth_values)).reshape(-1, 1))
    
    # Identify anomalies using residuals
    residuals = all_depth_values - smoothed_values.reshape(-1, 1)
    std_deviation = np.std(residuals)
    is_anomaly = np.abs(residuals) > 2 * std_deviation
    
    # Keep original array, fix only anomalous points
    corrected_arr = all_depth_values.copy()
    if np.any(is_anomaly):
        # Replace anomalies with mean of non-anomalous values
        non_anomaly_values = all_depth_values[~is_anomaly]
        if len(non_anomaly_values) > 0:
            replacement_value = np.mean(non_anomaly_values)
            corrected_arr[is_anomaly] = replacement_value
    
    return corrected_arr.flatten()

def smooth_linear(arr):
    """
    Linear regression-based anomaly detection and correction (fix only anomalous points)
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr
        
    # Convert to numpy array
    all_depth_values = np.array(arr).reshape(-1, 1)
    
    # Handling NaN and Inf values
    nan_inf_indices = np.where(~np.isfinite(all_depth_values))
    if len(nan_inf_indices[0]) > 0:
        all_depth_values[nan_inf_indices] = np.nanmedian(all_depth_values)
    
    # Use Linear Regression for pattern detection
    model = LinearRegression()
    model.fit(np.arange(len(all_depth_values)).reshape(-1, 1), all_depth_values)
    smoothed_values = model.predict(np.arange(len(all_depth_values)).reshape(-1, 1))
    
    # Identify anomalies using residuals
    residuals = all_depth_values - smoothed_values
    std_deviation = np.std(residuals)
    is_anomaly = np.abs(residuals) > 2 * std_deviation
    
    # Keep original array, fix only anomalous points
    corrected_arr = all_depth_values.copy()
    if np.any(is_anomaly):
        # Replace anomalies with mean of non-anomalous values
        non_anomaly_values = all_depth_values[~is_anomaly]
        if len(non_anomaly_values) > 0:
            replacement_value = np.mean(non_anomaly_values)
            corrected_arr[is_anomaly] = replacement_value
    
    return corrected_arr.flatten()

def smooth_lowess(arr, frac=0.1, iters=5):
    """
    LOWESS-based anomaly detection and correction (fix only anomalous points)
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr
        
    # Convert to correct shape for LOWESS
    all_depth_values = np.array(arr).reshape(1, -1)
    
    # Use LowessSmoother for pattern detection
    smoother = LowessSmoother(smooth_fraction=0.3, iterations=5)
    smoother.smooth(all_depth_values)
    
    # Get confidence intervals for anomaly detection
    _low, _up = smoother.get_intervals('sigma_interval', n_sigma=0.001)
    
    # Detect anomalies using LOWESS intervals
    is_anomaly = np.logical_or(all_depth_values > _up, all_depth_values < _low).reshape(-1)
    
    # Keep original array, fix only anomalous points
    corrected_arr = arr.copy()
    if np.any(is_anomaly):
        # Replace anomalies with mean of non-anomalous values
        non_anomaly_values = arr[~is_anomaly]
        if len(non_anomaly_values) > 0:
            replacement_value = np.mean(non_anomaly_values)
            corrected_arr[is_anomaly] = replacement_value
    
    return corrected_arr

def smooth_polynomial(arr, degree=3):
    """
    Polynomial regression-based anomaly detection and correction (fix only anomalous points)
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr
        
    # Convert to numpy array
    all_depth_values = np.array(arr).reshape(-1, 1)
    
    # Handling NaN and Inf values
    nan_inf_indices = np.where(~np.isfinite(all_depth_values))
    if len(nan_inf_indices[0]) > 0:
        all_depth_values[nan_inf_indices] = np.nanmedian(all_depth_values)
    
    # Use Polynomial Regression (degree 3) for pattern detection
    polynomial_features = PolynomialFeatures(degree=degree)
    X_poly = polynomial_features.fit_transform(np.arange(len(all_depth_values)).reshape(-1, 1))
    
    model = LinearRegression()
    model.fit(X_poly, all_depth_values)
    smoothed_values = model.predict(X_poly)
    
    # Identify anomalies using residuals
    residuals = all_depth_values - smoothed_values
    std_deviation = np.std(residuals)
    is_anomaly = np.abs(residuals) > 2 * std_deviation
    
    # Keep original array, fix only anomalous points
    corrected_arr = all_depth_values.copy()
    if np.any(is_anomaly):
        # Replace anomalies with mean of non-anomalous values
        non_anomaly_values = all_depth_values[~is_anomaly]
        if len(non_anomaly_values) > 0:
            replacement_value = np.mean(non_anomaly_values)
            corrected_arr[is_anomaly] = replacement_value
    
    return corrected_arr.flatten()

def smooth_savgol(arr, window=3, polyorder=1):
    """
    Savitzky-Golay filter-based anomaly detection and correction (fix only anomalous points)
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr
        
    if len(arr) < window:
        return arr
    if window % 2 == 0:
        window += 1
        
    smoothed = savgol_filter(arr, window_length=window, polyorder=polyorder)
    
    # Calculate residuals to detect anomalies
    residuals = arr - smoothed
    std_deviation = np.std(residuals)
    is_anomaly = np.abs(residuals) > 2 * std_deviation
    
    # Keep original array, fix only anomalous points
    corrected_arr = arr.copy()
    if np.any(is_anomaly):
        # Replace anomalies with mean of non-anomalous values
        non_anomaly_values = arr[~is_anomaly]
        if len(non_anomaly_values) > 0:
            replacement_value = np.mean(non_anomaly_values)
            corrected_arr[is_anomaly] = replacement_value
    
    return corrected_arr

def smooth_tlowess(arr):
    """
    TLOWESS-based anomaly detection and correction (fix only anomalous points)
    Returns array with only anomalies corrected
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr
    
    # Apply initial slope-based outlier detection (exactly like drawing.py)
    corrected_arr = arr.copy()
    for i in range(len(arr)-1):
        depth_value1 = arr[i]
        depth_value2 = arr[i+1]
        
        if depth_value1 is not None and depth_value2 is not None and not np.isnan(depth_value1) and not np.isnan(depth_value2):
            slope = depth_value2 - depth_value1
            
            if slope > 12:
                # If slope exceeds positive threshold, fix depth_value2
                corrected_arr[i+1] = depth_value1
            elif slope < -5:
                # If slope exceeds negative threshold, fix depth_value1  
                corrected_arr[i] = depth_value2
    
    if len(corrected_arr) < 2:
        return corrected_arr
    
    # Convert to correct shape for LOWESS
    all_depth_values = np.array(corrected_arr).reshape(1, -1)
    
    # Use LowessSmoother for pattern detection
    smoother = LowessSmoother(smooth_fraction=0.3, iterations=5)
    smoother.smooth(all_depth_values)
    
    # Get confidence intervals for anomaly detection
    _low, _up = smoother.get_intervals('sigma_interval', n_sigma=0.001)
    
    # Detect anomalies using hard threshold + LOWESS intervals (exactly like drawing.py)
    is_anomaly = np.logical_or(
        all_depth_values > 20, all_depth_values < _low
    ).reshape(-1)
    
    # Keep original array, fix only anomalous points
    final_corrected = corrected_arr.copy()
    if np.any(is_anomaly):
        # Get LOWESS smoothed values for replacement
        lowess_smoothed = smoother.smooth_data[0]
        
        # Replace anomalies with LOWESS smoothed values (not global mean)
        final_corrected[is_anomaly] = lowess_smoothed[is_anomaly]
    
    return final_corrected

def detect_anomalies(arr, threshold=15, slope_threshold=8):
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

def smooth_z_with_anomaly_correction(arr, method_func, threshold=15, slope_threshold=8):
    """
    Apply anomaly correction method to z values (fix only anomalous points)
    Returns corrected array with only anomalies fixed
    """
    arr = np.array(arr)
    if len(arr) < 2:
        return arr

    # Apply the correction method directly (each method now returns corrected array)
    corrected_array = method_func(arr)
    
    return corrected_array

def process_and_save_xyz(input_folder, output_root, distance_threshold=50):
    methods = {
        "TGaussian": smooth_tgaussian,
        "Gaussian": smooth_gaussian_pure,
        "Lasso": smooth_lasso,
        "Linear": smooth_linear,
        "Lowess": smooth_lowess,
        "Polynomial": smooth_polynomial,
        "Savgol": smooth_savgol,
        "TLOWESS": smooth_tlowess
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
                        print(f"  Correcting anomalous z values ({method_name})...")
                        x_all, y_all, z_corrected_all = [], [], []
                        for seg_start, seg_end in segments:
                            x_seg = x[seg_start:seg_end]
                            y_seg = y[seg_start:seg_end]
                            z_seg = z[seg_start:seg_end]
                            if seg_end - seg_start < 2:
                                x_all.extend(x_seg)
                                y_all.extend(y_seg)
                                z_corrected_all.extend(z_seg)
                            else:
                                z_corrected = smooth_z_with_anomaly_correction(z_seg, func)
                                x_all.extend(x_seg)
                                y_all.extend(y_seg)
                                z_corrected_all.extend(z_corrected)
                        out_df = pd.DataFrame({'x': x_all,'y': y_all,'z': z_corrected_all})
                        folder_name = f"z_{method_name.lower()}"  # e.g. z_gaussian
                        out_dir = os.path.join(output_root, folder_name)
                        ensure_dir(out_dir)
                        out_name = f"z_{method_name}_{name_no_ext}.csv"  # e.g. z_Gaussian_file.csv
                        out_path = os.path.join(out_dir, out_name)
                        out_df.to_csv(out_path, index=False, header=False)
                    except Exception as e:
                        print(f"Error smoothing {filename} with {method_name}: {e}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    input_folder = "csv_files"
    output_root = "Smooth_origin_z"
    process_and_save_xyz(input_folder, output_root)

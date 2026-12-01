import csv
import os
import math
import numpy as np
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import PolynomialFeatures
from statsmodels.nonparametric.smoothers_lowess import lowess
import warnings
warnings.filterwarnings("ignore")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def read_tlowess_csv(filepath, distance_threshold=50):
    strokes = []
    with open(filepath, newline='') as csvfile:
        reader = csv.reader(csvfile)
        stroke = []
        prev_point = None
        for row in reader:
            if not row or all(cell.strip() == '' for cell in row):
                if stroke:
                    strokes.append(stroke)
                    stroke = []
                prev_point = None
                continue
            x = float(row[0])
            y = float(row[1])
            brush_size = float(row[2])
            point = (x, y, 0, brush_size, 0, 0)
            if prev_point is not None:
                dist = math.hypot(x - prev_point[0], y - prev_point[1])
                if dist > distance_threshold:
                    if stroke:
                        strokes.append(stroke)
                        stroke = []
            stroke.append(point)
            prev_point = (x, y)
        if stroke:
            strokes.append(stroke)
    return strokes

def detect_anomalies(x_coords, y_coords, threshold_percentile=95, slope_threshold_percentile=90):
    """
    Detect anomalies in trajectory data based on statistical outliers.
    Returns boolean arrays indicating anomalous points.
    """
    x_coords = np.array(x_coords)
    y_coords = np.array(y_coords)
    
    if len(x_coords) < 3:
        return np.zeros_like(x_coords, dtype=bool), np.zeros_like(y_coords, dtype=bool)
    
    # Calculate distance from median for each axis
    x_median = np.median(x_coords)
    y_median = np.median(y_coords)
    x_deviations = np.abs(x_coords - x_median)
    y_deviations = np.abs(y_coords - y_median)
    
    # Define outliers based on percentile thresholds
    x_threshold = np.percentile(x_deviations, threshold_percentile)
    y_threshold = np.percentile(y_deviations, threshold_percentile)
    x_anomalies = x_deviations > x_threshold
    y_anomalies = y_deviations > y_threshold
    
    # Also detect based on sudden velocity changes
    x_velocities = np.diff(x_coords, prepend=x_coords[0])
    y_velocities = np.diff(y_coords, prepend=y_coords[0])
    velocity_magnitudes = np.sqrt(x_velocities**2 + y_velocities**2)
    
    if len(velocity_magnitudes) > 1:
        velocity_threshold = np.percentile(velocity_magnitudes, slope_threshold_percentile)
        velocity_anomalies = velocity_magnitudes > velocity_threshold
        x_anomalies = np.logical_or(x_anomalies, velocity_anomalies)
        y_anomalies = np.logical_or(y_anomalies, velocity_anomalies)
    
    return x_anomalies, y_anomalies

def gaussian_weights(window_size, sigma=1.0):
    """Improved Gaussian weights with adjustable sigma"""
    center = (window_size - 1) / 2
    x = np.arange(window_size)
    weights = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return weights / weights.sum()

def gaussian_smooth(points, window_size=7, sigma=2.0, replace_all=True, use_anomaly=False, blend_alpha=None):
    """Centered Gaussian smoothing.
    window_size: odd kernel size (auto-adjusted to odd)
    sigma: Gaussian sigma
    replace_all: if True replace every point; else keep originals except anomalies (or blend)
    use_anomaly: only meaningful if replace_all is False; detect anomalies to selectively replace
    blend_alpha: if set (0..1), output = alpha*orig + (1-alpha)*smooth (applied only to replaced points)
    """
    n = len(points)
    if n < 2:
        return points
    # Ensure odd window
    if window_size < 3:
        window_size = 3
    if window_size % 2 == 0:
        window_size += 1
    half = window_size // 2
    # Precompute full kernel
    idx = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (idx / float(sigma)) ** 2)
    kernel /= kernel.sum()
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    sx = np.empty_like(xs)
    sy = np.empty_like(ys)
    # Convolve with boundary-aware trimming (no padding artifacts)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        ka = half - (i - a)          # start index in kernel
        kb = half + (b - i)          # end index (exclusive) in kernel slice
        k = kernel[ka:kb]
        wsum = k.sum()
        if wsum == 0:
            sx[i] = xs[i]
            sy[i] = ys[i]
        else:
            sx[i] = (xs[a:b] * k).sum() / wsum
            sy[i] = (ys[a:b] * k).sum() / wsum
    if replace_all:
        out_x, out_y = sx, sy
    else:
        # Decide which points to replace
        if use_anomaly:
            x_anom, y_anom = detect_anomalies(xs, ys)
            mask = np.logical_or(x_anom, y_anom)
        else:
            # If no anomaly logic, replace none (unless blending requested globally)
            mask = np.zeros(n, dtype=bool)
        out_x = xs.copy()
        out_y = ys.copy()
        if blend_alpha is None:
            out_x[mask] = sx[mask]
            out_y[mask] = sy[mask]
        else:
            a = float(blend_alpha)
            out_x[mask] = a * xs[mask] + (1 - a) * sx[mask]
            out_y[mask] = a * ys[mask] + (1 - a) * sy[mask]
    # Cast back to int like original pipeline
    return [(int(round(out_x[i])), int(round(out_y[i])), *points[i][2:]) for i in range(n)]

def linear_smooth(points):
    """Enhanced linear regression with weighted fitting"""
    if len(points) < 2:
        return points
        
    x = np.arange(len(points)).reshape(-1, 1)
    x_coords = np.array([p[0] for p in points])
    y_coords = np.array([p[1] for p in points])
    
    # Calculate weights (points closer to median get higher weight)
    x_median = np.median(x_coords)
    y_median = np.median(y_coords)
    x_weights = 1 / (1 + np.abs(x_coords - x_median))
    y_weights = 1 / (1 + np.abs(y_coords - y_median))
    
    # Fit with weights
    model_x = LinearRegression()
    model_y = LinearRegression()
    model_x.fit(x, x_coords, sample_weight=x_weights)
    model_y.fit(x, y_coords, sample_weight=y_weights)
    
    fit_x = model_x.predict(x)
    fit_y = model_y.predict(x)
    
    return [(int(fx), int(fy), *points[i][2:]) for i, (fx, fy) in enumerate(zip(fit_x, fit_y))]

def polynomial_smooth(points, degree=2):
    """Enhanced polynomial regression with reduced overfitting"""
    if len(points) < degree + 1:
        return points
        
    x = np.arange(len(points)).reshape(-1, 1)
    x_coords = np.array([p[0] for p in points])
    y_coords = np.array([p[1] for p in points])
    
    # Use polynomial features with LinearRegression for better control
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(x)
    
    model_x = LinearRegression()
    model_y = LinearRegression()
    model_x.fit(X_poly, x_coords)
    model_y.fit(X_poly, y_coords)
    
    fit_x = model_x.predict(X_poly)
    fit_y = model_y.predict(X_poly)
    
    return [(int(fx), int(fy), *points[i][2:]) for i, (fx, fy) in enumerate(zip(fit_x, fit_y))]

def lowess_smooth(points, frac=0.1):
    """Enhanced LOWESS with optimized parameters"""
    if len(points) < 3:
        return points
        
    x = np.arange(len(points))
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    
    # Use smaller fraction for more local fitting (better outlier resistance)
    lowess_x = lowess(x_coords, x, frac=frac, return_sorted=False, it=5)
    lowess_y = lowess(y_coords, x, frac=frac, return_sorted=False, it=5)
    
    return [(int(fx), int(fy), *points[i][2:]) for i, (fx, fy) in enumerate(zip(lowess_x, lowess_y))]

def lasso_smooth(points, alpha=0.5):
    """Enhanced LASSO with increased regularization"""
    if len(points) < 2:
        return points
        
    x = np.arange(len(points)).reshape(-1, 1)
    x_coords = np.array([p[0] for p in points])
    y_coords = np.array([p[1] for p in points])
    
    # Increased alpha for stronger regularization
    model_x = Lasso(alpha=alpha, max_iter=10000)
    model_y = Lasso(alpha=alpha, max_iter=10000)
    model_x.fit(x, x_coords)
    model_y.fit(x, y_coords)
    
    fit_x = model_x.predict(x)
    fit_y = model_y.predict(x)
    
    return [(int(fx), int(fy), *points[i][2:]) for i, (fx, fy) in enumerate(zip(fit_x, fit_y))]

def savgol_smooth(points, window_length=7, polyorder=2):
    """Savitzky-Golay smoothing (adaptive window sizing).
    Falls back gracefully if not enough points.
    """
    n = len(points)
    if n < 3:
        return points
    # Ensure window_length <= n and is odd
    if window_length > n:
        window_length = n if n % 2 == 1 else n - 1
    if window_length < polyorder + 2:  # minimal size greater than polyorder and odd
        window_length = polyorder + 2
        if window_length % 2 == 0:
            window_length += 1
        if window_length > n:
            return points  # not enough points to apply SG
    x_coords = np.array([p[0] for p in points])
    y_coords = np.array([p[1] for p in points])
    try:
        sx = savgol_filter(x_coords, window_length=window_length, polyorder=polyorder, mode='interp')
        sy = savgol_filter(y_coords, window_length=window_length, polyorder=polyorder, mode='interp')
    except Exception:
        return points
    return [(int(sx[i]), int(sy[i]), *points[i][2:]) for i in range(n)]

def save_csv(strokes, out_filepath, method='gaussian'):
    """Apply smoothing method and save to CSV (keeps original blank-line stroke separation).
    Now just receives strokes list and writes smoothed points.
    """
    method_map = {
        'gaussian': gaussian_smooth,
        'linear': linear_smooth,
        'polynomial': polynomial_smooth,
        'lowess': lowess_smooth,
        'lasso': lasso_smooth,
        'savgol': savgol_smooth
    }
    if method not in method_map:
        raise ValueError(f"Unknown method: {method}. Available methods: {list(method_map.keys())}")
    smoother = method_map[method]
    ensure_dir(os.path.dirname(out_filepath))
    try:
        with open(out_filepath, mode='w', newline='') as file:
            writer = csv.writer(file)
            for stroke in strokes:
                if not stroke:
                    continue
                smoothed = smoother(stroke)
                for value in smoothed:
                    writer.writerow([value[0], value[1], value[3]])  # x, y, brush_size
                writer.writerow([])  # Empty line between strokes
        print(f"[OK] {method} -> {out_filepath}")
    except Exception as e:
        print(f"[ERROR] Saving {out_filepath}: {e}")

def process_folder(input_folder, output_root=None):
    """Process all CSV files in input_folder with each smoothing method.

    Refactored order (per-file processing):
    For each file -> apply ALL methods -> save outputs.

    Directory layout (hybrid prefixed like other modules):
    <base>/Smooth_tlowess/                 # root (output_root)
        hybrid_gaussian/                   # subfolder per method (lowercase with hybrid_ prefix)
            hybrid_Gaussian_<original>.csv
        hybrid_linear/
            hybrid_Linear_<original>.csv
        hybrid_polynomial/
            hybrid_Polynomial_<original>.csv
        hybrid_lowess/
            hybrid_Lowess_<original>.csv
        hybrid_lasso/
            hybrid_Lasso_<original>.csv
        hybrid_savgol/
            hybrid_Savgol_<original>.csv
    """
    methods = ['gaussian', 'linear', 'polynomial', 'lowess', 'lasso', 'savgol']

    base_dir = os.path.dirname(input_folder.rstrip(os.sep))
    if output_root is None:
        output_root = os.path.join(base_dir, 'Smooth_tlowess')
    ensure_dir(output_root)

    print(f"Input Folder : {input_folder}")
    print(f"Output Root  : {output_root}")

    csv_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.csv')]
    if not csv_files:
        print("[WARN] No CSV files found.")
        return

    folder_prefix = 'hybrid_'

    # Pre-create method folders (optional but keeps structure consistent even if some files fail)
    for method in methods:
        ensure_dir(os.path.join(output_root, f"{folder_prefix}{method}"))

    # --- Per-file loop ---
    for idx, filename in enumerate(csv_files, 1):
        input_csv = os.path.join(input_folder, filename)
        name_no_ext, _ = os.path.splitext(filename)
        print(f"\n[{idx}/{len(csv_files)}] File: {filename}")
        try:
            strokes = read_tlowess_csv(input_csv)
            if not strokes:
                print(f"  [SKIP] No strokes detected")
                continue
        except Exception as e:
            print(f"  [ERROR] Reading {filename}: {e}")
            continue

        # Apply all methods to this file
        for method in methods:
            method_subdir = os.path.join(output_root, f"{folder_prefix}{method}")
            output_csv = os.path.join(method_subdir, f"hybrid_{method.capitalize()}_{name_no_ext}.csv")
            try:
                save_csv(strokes, output_csv, method=method)
            except Exception as e:
                print(f"  [ERROR] {method} {filename}: {e}")

    print("\nAll files processed with all methods.")

def main():
    base_dir = os.path.dirname(__file__)
    input_folder = os.path.join(base_dir, "label_csv_files")
    output_root = os.path.join(base_dir, "Smooth_tlowess")
    process_folder(input_folder, output_root=output_root)

if __name__ == "__main__":
    main()

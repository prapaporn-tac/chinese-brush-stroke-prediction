from tkinter import ttk, messagebox, filedialog
import tkinter as tk
import os, shutil, re, math, cv2, numpy as np, pandas as pd, traceback, sys, random, time
# --- Robust Matplotlib backend enforcement (avoid needing 2x F5) ---
import matplotlib
try:
    current_backend = matplotlib.get_backend().lower()
    if 'qt' in current_backend or 'agg' in current_backend and 'tk' not in current_backend:
        try:
            matplotlib.use('TkAgg', force=True)
        except Exception:
            # If backend already fixed to Qt, re-exec with environment forcing TkAgg
            if os.environ.get('MPLBACKEND','').lower() != 'tkagg':
                os.environ['MPLBACKEND'] = 'TkAgg'
                os.execl(sys.executable, sys.executable, *sys.argv)
    else:
        # Ensure env var set for next debug run
        if os.environ.get('MPLBACKEND','').lower() != 'tkagg':
            os.environ['MPLBACKEND'] = 'TkAgg'
except Exception:
    pass
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class SimpleCSVViewerApp:
    """Single-file CSV trajectory viewer with a two-tab notebook (Trajectory / Residual)."""
    def __init__(self, root):
        self.root = root
        self.root.title("CSV Viewer Tool (Single File Mode)")
        self.root.geometry("1200x800")
        try:
            self.root.state('zoomed')
        except Exception:
            self.root.attributes('-zoomed', True)

        # Z-axis smoothing methods
        self.z_method_paths = {
            "Original": "Dataset/csv_files",
            "TLOWESS": "Dataset/label_csv_files",
            "Z Gaussian": "Dataset/Smooth_origin_z/z_gaussian",
            "Z TGaussian": "Dataset/Smooth_origin_z/z_tgaussian",
            "Z Lasso": "Dataset/Smooth_origin_z/z_lasso",
            "Z Linear": "Dataset/Smooth_origin_z/z_linear",
            "Z Lowess": "Dataset/Smooth_origin_z/z_lowess",
            "Z Polynomial": "Dataset/Smooth_origin_z/z_polynomial",
            "Z Savgol": "Dataset/Smooth_origin_z/z_savgol",
            "Z RobustGaussian": "Dataset/Smooth_origin_z/z_robust_gaussian"  # added
        }
        # Not-Filter Z-axis smoothing methods
        self.z_nf_method_paths = {
            "Z(NF) Gaussian": "Dataset/Smooth_origin_z_Not_Filter/z_not_filter_gaussian",
            "Z(NF) Lasso": "Dataset/Smooth_origin_z_Not_Filter/z_not_filter_lasso",
            "Z(NF) Linear": "Dataset/Smooth_origin_z_Not_Filter/z_not_filter_linear",
            "Z(NF) Lowess": "Dataset/Smooth_origin_z_Not_Filter/z_not_filter_lowess",
            "Z(NF) Polynomial": "Dataset/Smooth_origin_z_Not_Filter/z_not_filter_polynomial",
            "Z(NF) Savgol": "Dataset/Smooth_origin_z_Not_Filter/z_not_filter_savgol"
        }
        # XYZ-axis smoothing methods
        self.xyz_method_paths = {
            "XYZ Gaussian": "Dataset/Smooth_origin_xyz/xyz_gaussian",
            "XYZ Lasso": "Dataset/Smooth_origin_xyz/xyz_lasso",
            "XYZ Linear": "Dataset/Smooth_origin_xyz/xyz_linear",
            "XYZ Lowess": "Dataset/Smooth_origin_xyz/xyz_lowess",
            "XYZ Polynomial": "Dataset/Smooth_origin_xyz/xyz_polynomial",
            "XYZ Savgol": "Dataset/Smooth_origin_xyz/xyz_savgol"
        }
        # Hybrid TLOWESS (per-stroke smoothing of both axes from smoothing_Old_Tlowess)
        self.hybrid_method_paths = {
            "Hybrid Gaussian": "Dataset/Smooth_tlowess/hybrid_gaussian",
            "Hybrid Lasso": "Dataset/Smooth_tlowess/hybrid_lasso",
            "Hybrid Linear": "Dataset/Smooth_tlowess/hybrid_linear",
            "Hybrid Lowess": "Dataset/Smooth_tlowess/hybrid_lowess",
            "Hybrid Polynomial": "Dataset/Smooth_tlowess/hybrid_polynomial",
            "Hybrid Savgol": "Dataset/Smooth_tlowess/hybrid_savgol"
        }
        # NEW: TCN prediction result methods
        self.tcn_method_paths = {
            "TCN Basic": "Dataset/TCN-model-data/basic-tcn/predicted_result",
            #add
            "TCN Basic v4": "Dataset/TCN-model-data/basic-tcn-v4/predicted_result",
            
            "TCN Multiscale": "Dataset/TCN-model-data/multiscale-tcn/predicted_result",
            #add
            "TCN Multiscale v2": "Dataset/TCN-model-data/multiscale-tcn-v2/predicted_result",
            "TCN Multiscale v4": "Dataset/TCN-model-data/multiscale-tcn-v4/predicted_result",
            
            "TCN Residual": "Dataset/TCN-model-data/residual-tcn/predicted_result",
            #add
            "TCN Residual v2": "Dataset/TCN-model-data/residual-tcn-v2/predicted_result",
            "TCN Residual v4": "Dataset/TCN-model-data/residual-tcn-v4/predicted_result",
            
            "TCN Attention": "Dataset/TCN-model-data/tcn-attention/predicted_result",
            #add
            "TCN Attention v3": "Dataset/TCN-model-data/tcn-attention-v3/predicted_result",
            "TCN Attention v4": "Dataset/TCN-model-data/tcn-attention-v4/predicted_result",
            
            "TCN WaveNet": "Dataset/TCN-model-data/wavenet-tcn/predicted_result",  # added WaveNet
            #add
            "TCN WaveNet v2": "Dataset/TCN-model-data/wavenet-tcn-v2/predicted_result",
            "TCN WaveNet v4": "Dataset/TCN-model-data/wavenet-tcn-v4/predicted_result"
        }
        
        # State
        self.current_file = None  # filename only (not path)
        self.csv_files = []
        self.h, self.w = 1000, 1000

        # Ensure all method paths are resolved relative to this script directory
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self._normalize_method_paths()

        # Figures (single trajectory + residuals)
        self.fig = None
        self.canvas = None
        self.res_fig = None
        self.res_canvas = None

        # UI variables
        self.single_method_var = tk.StringVar(value=list(self.z_method_paths.keys())[0])
        self.status_var = tk.StringVar(value="Ready")
        self.last_selected_index = 0  # remember index position across method switches
        # MAE/MSE reference method (default Original)
        self.mae_reference_method = "Original"
        # Async MAE/MSE state
        self.mae_async_running = False
        self.mae_async_state = None
        # NEW: residual base method (can be changed in Settings > Residual tab)
        self.residual_base_method = "Original"
        # NEW: random-10 filter state (used to limit MAE/MSE calc to the same sampled characters) เพิ่มมาใหม่
        self.random_filter_active = False
        self.active_random_timestamps = set()

        self.setup_ui()
        self.load_file_list()
        # self.root.bind('<space>', lambda e: self.save_selected_file())  # removed spacebar save shortcut

    def get_all_methods(self):
        methods = {}
        methods.update(self.z_method_paths)
        methods.update(self.z_nf_method_paths)
        methods.update(self.xyz_method_paths)
        methods.update(self.hybrid_method_paths)
        methods.update(self.tcn_method_paths)  # added TCN group
        return methods

    def _normalize_method_paths(self):
        """Resolve every configured directory to an absolute path relative to the script.
        Also try a fallback by stripping a leading 'Dataset/' (common when zipping/unzipping).
        """
        def resolve_path(p):
            if not isinstance(p, str):
                return p
            p = p.replace('\\', '/').strip()
            # Absolute path that exists
            if os.path.isabs(p) and os.path.isdir(p):
                return p
            # Try relative to script dir
            cand1 = os.path.join(self.script_dir, p)
            if os.path.isdir(cand1):
                return cand1
            # If starts with Dataset/, try without it
            if p.lower().startswith('dataset/'):
                p2 = p.split('/', 1)[1]
                cand2 = os.path.join(self.script_dir, p2)
                if os.path.isdir(cand2):
                    return cand2
            # As a final fallback return cand1 (may not exist; UI will indicate missing)
            return cand1
        for mapping in (self.z_method_paths, self.z_nf_method_paths, self.xyz_method_paths, self.hybrid_method_paths, self.tcn_method_paths):
            for k, v in list(mapping.items()):
                mapping[k] = resolve_path(v)

    # ---------------- UI ----------------
    def setup_ui(self):
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left panel (methods + file list + actions)
        self.left_frame = ttk.Frame(self.main_frame, width=300)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5, pady=5)

        method_frame = ttk.LabelFrame(self.left_frame, text="Method Selection")
        method_frame.pack(fill=tk.X, pady=(0, 10))
        # Z group
        z_group = ttk.LabelFrame(method_frame, text="Z-axis Methods")
        z_group.grid(row=0, column=0, sticky="w", padx=5, pady=5)
        for idx, method in enumerate(self.z_method_paths.keys()):
            rb = ttk.Radiobutton(z_group, text=method, value=method, variable=self.single_method_var, command=self.on_single_method_change)
            rb.grid(row=idx//3, column=idx%3, sticky='w')
        # Z Not-Filter group
        z_nf_group = ttk.LabelFrame(method_frame, text="Z-axis (Not Filter) Methods")
        z_nf_group.grid(row=1, column=0, sticky="w", padx=5, pady=5)
        for idx, method in enumerate(self.z_nf_method_paths.keys()):
            rb = ttk.Radiobutton(z_nf_group, text=method, value=method, variable=self.single_method_var, command=self.on_single_method_change)
            rb.grid(row=idx//3, column=idx%3, sticky='w')
        # XYZ group
        xyz_group = ttk.LabelFrame(method_frame, text="XYZ-axis Methods")
        xyz_group.grid(row=2, column=0, sticky="w", padx=5, pady=5)
        for idx, method in enumerate(self.xyz_method_paths.keys()):
            rb = ttk.Radiobutton(xyz_group, text=method, value=method, variable=self.single_method_var, command=self.on_single_method_change)
            rb.grid(row=idx//3, column=idx%3, sticky='w')
        # Hybrid group
        hybrid_group = ttk.LabelFrame(method_frame, text="Hybrid (TLOWESS) Methods")
        hybrid_group.grid(row=3, column=0, sticky="w", padx=5, pady=5)
        for idx, method in enumerate(self.hybrid_method_paths.keys()):
            rb = ttk.Radiobutton(hybrid_group, text=method, value=method, variable=self.single_method_var, command=self.on_single_method_change)
            rb.grid(row=idx//3, column=idx%3, sticky='w')
        # NEW TCN group
        tcn_group = ttk.LabelFrame(method_frame, text="TCN Methods")
        tcn_group.grid(row=4, column=0, sticky="w", padx=5, pady=5)
        for idx, method in enumerate(self.tcn_method_paths.keys()):
            rb = ttk.Radiobutton(tcn_group, text=method, value=method, variable=self.single_method_var, command=self.on_single_method_change)
            rb.grid(row=idx//3, column=idx%3, sticky='w')

        ttk.Label(self.left_frame, text="CSV Files:", font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 5))

        search_frame = ttk.Frame(self.left_frame)
        search_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(search_frame, text="Search:").pack(side=tk.LEFT, padx=(0, 5))
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(search_frame, textvariable=self.search_var)
        self.search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.search_entry.bind('<KeyRelease>', self.search_files)
        ttk.Button(search_frame, text="✕", width=3, command=self.clear_search).pack(side=tk.RIGHT, padx=(5, 0))

        list_frame = ttk.Frame(self.left_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.file_listbox = tk.Listbox(list_frame, width=40)
        self.file_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.file_listbox.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_listbox.config(yscrollcommand=sb.set)
        self.file_listbox.bind('<<ListboxSelect>>', self.on_file_select)
        
        #แสดงปุ่ม UI
        btn_frame = ttk.Frame(self.left_frame)
        btn_frame.pack(fill=tk.X, pady=10)
        ttk.Button(btn_frame, text="Settings", command=self.open_settings_dialog).pack(side=tk.LEFT, padx=2)  # new settings button
        ttk.Button(btn_frame, text="Refresh", command=self.load_file_list).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Random 10", command=self.load_random_10_files).pack(side=tk.LEFT, padx=2)
        # Changed: now opens settings dialog instead of immediate calculation
        ttk.Button(btn_frame, text="MAE & MSE", command=self.open_mae_settings_dialog).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Save Current", command=self.save_selected_file).pack(side=tk.RIGHT, padx=2)
        ttk.Button(btn_frame, text="Save All Methods", command=self.save_all_methods_files).pack(side=tk.RIGHT, padx=2)

        # Right panel
        self.right_frame = ttk.Frame(self.main_frame)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        info_frame = ttk.Frame(self.right_frame)
        info_frame.pack(fill=tk.X, pady=5)
        self.file_info_label = ttk.Label(info_frame, text="No file selected", font=("Arial", 10))
        self.file_info_label.pack(anchor='w')
        # NEW label to show residual base method
        self.residual_base_label = ttk.Label(info_frame, text=f"Residual Base: {getattr(self, 'residual_base_method', 'Original')}")
        self.residual_base_label.pack(anchor='w', pady=(2,0))

        # Notebook with two fixed tabs
        self.notebook = ttk.Notebook(self.right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        traj_frame = ttk.Frame(self.notebook)
        res_frame = ttk.Frame(self.notebook)
        self.notebook.add(traj_frame, text='Trajectory')
        self.notebook.add(res_frame, text='Residual')

        # Trajectory figure
        self.fig = plt.Figure(figsize=(12, 10))
        self.canvas = FigureCanvasTkAgg(self.fig, master=traj_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._attach_zoom(self.fig, self.canvas)

        # Residual figure
        self.res_fig = plt.Figure(figsize=(12, 10))
        self.res_canvas = FigureCanvasTkAgg(self.res_fig, master=res_frame)
        self.res_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Status bar
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ---------------- UI (MAE/MSE Dialog) ----------------
    def open_mae_settings_dialog(self):
        """Dialog to choose reference method (y) and comparison method groups (y-hat)."""
        if self.mae_async_running:
            messagebox.showinfo("Busy", "MAE/MSE calculation already running.")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("MAE/MSE Settings - Reference & Compare Groups")
        dialog.grab_set()
        dialog.geometry("680x620")
        dialog.minsize(640, 580)

        style = ttk.Style(dialog)
        try:
            style.configure('Header.TLabel', font=('Segoe UI', 13, 'bold'))
            style.configure('Group.TLabelframe.Label', font=('Segoe UI', 10, 'bold'))
        except Exception:
            pass

        container = ttk.Frame(dialog)
        container.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        ttk.Label(container, text="Select Reference Method (y):", style='Header.TLabel').pack(anchor='w', pady=(0,4))
        ttk.Label(container, text="Choose the method to use as the reference (Ground Truth)", foreground='#444').pack(anchor='w', pady=(0,8))

        # Scrollable area for reference radio buttons
        canvas = tk.Canvas(container, borderwidth=0, highlightthickness=0)
        vsb = ttk.Scrollbar(container, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        inner = ttk.Frame(canvas)
        canvas.create_window((0,0), window=inner, anchor='nw')
        inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))

        ref_var = tk.StringVar(value=self.mae_reference_method)

        groups = [
            ('Z-axis', self.z_method_paths),
            ('Z-axis (Not Filter)', self.z_nf_method_paths),
            ('XYZ-axis', self.xyz_method_paths),
            ('Hybrid (TLOWESS)', self.hybrid_method_paths),
            ('TCN', self.tcn_method_paths)  # added TCN group
        ]

        group_frames = []
        col_count = 2
        for gi, (gtitle, gdict) in enumerate(groups):
            gf = ttk.Labelframe(inner, text=gtitle, labelanchor='n', padding=(6,4,6,4), style='Group.TLabelframe')
            r = gi // col_count; c = gi % col_count
            gf.grid(row=r, column=c, padx=6, pady=6, sticky='nsew')
            inner.grid_columnconfigure(c, weight=1)
            radios = []
            for mi, mname in enumerate(gdict.keys()):
                rb = ttk.Radiobutton(gf, text=mname, value=mname, variable=ref_var)
                rb.grid(row=mi, column=0, sticky='w', pady=1)
                radios.append(rb)
            group_frames.append((gf, radios))
        for i in range(col_count):
            inner.grid_columnconfigure(i, weight=1)

        # Comparison group selection section (y-hat)
        compare_frame = ttk.LabelFrame(container, text="Select Comparison Groups (ŷ methods)")
        compare_frame.pack(fill=tk.X, pady=(12,4))
        ttk.Label(compare_frame, text="Choose method groups to compare", foreground='#444').pack(anchor='w', padx=6, pady=(2,6))

        compare_all_var = tk.BooleanVar(value=True)
        group_select_vars = {
            'Z-axis': tk.BooleanVar(value=True),
            'Z-axis (Not Filter)': tk.BooleanVar(value=True),
            'XYZ-axis': tk.BooleanVar(value=True),
            'Hybrid (TLOWESS)': tk.BooleanVar(value=True),
            'TCN': tk.BooleanVar(value=True)  # added
        }

        def on_toggle_all():
            all_on = compare_all_var.get()
            for v in group_select_vars.values():
                v.set(all_on)
            update_state()
        def on_group_change():
            # If any deselected -> all unchecked; if all selected -> set all True
            vals = [v.get() for v in group_select_vars.values()]
            if all(vals):
                compare_all_var.set(True)
            else:
                compare_all_var.set(False)
            update_state()
        def update_state():
            pass  # placeholder for future dynamic enabling/disabling

        top_sel = ttk.Frame(compare_frame); top_sel.pack(anchor='w', padx=6)
        ttk.Checkbutton(top_sel, text='All Groups', variable=compare_all_var, command=on_toggle_all).pack(side=tk.LEFT)
        grp_cb_frame = ttk.Frame(compare_frame); grp_cb_frame.pack(anchor='w', padx=6, pady=(2,4))
        for gi, (gtitle, _) in enumerate(groups):
            ttk.Checkbutton(grp_cb_frame, text=gtitle, variable=group_select_vars[gtitle], command=on_group_change).grid(row=gi//2, column=gi%2, sticky='w', padx=4, pady=2)

        # Bottom buttons + dynamic labels
        btn_bar = ttk.Frame(container); btn_bar.pack(fill=tk.X, pady=(8,0))
        current_lbl = ttk.Label(btn_bar, text=f"Reference: {ref_var.get()}")
        current_lbl.pack(side=tk.LEFT)

        def highlight_current(*_):
            sel = ref_var.get()
            for gf, radios in group_frames:
                for rb in radios:
                    font = ('Segoe UI', 9, 'bold') if rb['text'] == sel else ('Segoe UI', 9)
                    try: rb['font'] = font
                    except Exception: pass
            current_lbl.config(text=f"Reference: {sel}")
        ref_var.trace_add('write', highlight_current)
        dialog.after(50, highlight_current)

        def build_compare_methods(selected_groups_dict):
            # If All Groups (compare_all_var True) OR all group vars True -> use all methods
            if compare_all_var.get() or all(v.get() for v in selected_groups_dict.values()):
                methods = list(self.get_all_methods().keys())
            else:
                methods = []
                for gtitle, gdict in groups:
                    if selected_groups_dict[gtitle].get():
                        methods.extend(gdict.keys())
            # Remove reference method if present
            ref = ref_var.get()
            methods = [m for m in methods if m != ref]
            return methods

        def confirm():
            compare_methods = build_compare_methods(group_select_vars)
            if not compare_methods:
                messagebox.showerror('Error', 'No comparison methods selected.')
                return
            self.mae_reference_method = ref_var.get()
            dialog.destroy()
            self.start_mae_calculation_async(self.mae_reference_method, compare_methods=compare_methods)

        # Removed Cancel button as requested
        ttk.Button(btn_bar, text='Calculate', command=confirm).pack(side=tk.RIGHT, padx=4)

        dialog.bind('<Return>', lambda e: confirm())
        dialog.bind('<Escape>', lambda e: dialog.destroy())

    # ---------------- Data Loading ----------------
    def on_single_method_change(self):
        """When user switches method group:
        1. Reload list for that method.
        2. Try to select file with same timestamp (common part) as current_file.
        3. If not found, try same index as before.
        4. If none, fallback to first file.
        """
        current_common = self.get_common_filename_part(self.current_file) if self.current_file else None
        # reload list
        self.load_file_list()
        if not self.csv_files:
            self.current_file = None
            return
        # Priority 1: match by timestamp/common part
        target_index = None
        if current_common:
            for i, fname in enumerate(self.csv_files):
                if self.get_common_filename_part(fname) == current_common:
                    target_index = i
                    break
        # Priority 2: same index position
        if target_index is None and self.last_selected_index < len(self.csv_files):
            target_index = self.last_selected_index
        # Priority 3: fallback first
        if target_index is None:
            target_index = 0
        # Apply selection
        self.file_listbox.selection_clear(0, tk.END)
        self.file_listbox.selection_set(target_index)
        self.file_listbox.activate(target_index)
        filename = self.file_listbox.get(target_index)
        self.current_file = filename
        self.file_info_label.config(text=f"Selected: {filename}")
        method_dir = self.get_method_dir(self.single_method_var.get())
        if method_dir:
            self.load_and_display_file(os.path.join(method_dir, filename))

    def get_method_dir(self, label):
        if label in self.z_method_paths:
            return self.z_method_paths[label]
        if label in self.z_nf_method_paths:
            return self.z_nf_method_paths[label]
        if label in self.xyz_method_paths:
            return self.xyz_method_paths[label]
        if label in self.hybrid_method_paths:
            return self.hybrid_method_paths[label]
        if label in self.tcn_method_paths:  # new
            return self.tcn_method_paths[label]
        return None
    #เพิ่มฟังก์ชันใหม่ load_file_list(10)
    def load_file_list(self):
        try:
            self.random_filter_active = False  # กด Refresh = กลับไปโหมดไฟล์เต็ม
            method_dir = self.get_method_dir(self.single_method_var.get())
            self.file_listbox.delete(0, tk.END)
            if not method_dir or not os.path.exists(method_dir):
                self.csv_files = []
                self.status_var.set(f"Directory not found: {method_dir}")
                
                return
            self.csv_files = [f for f in os.listdir(method_dir) if f.lower().endswith('.csv')]
            self.csv_files.sort()
            for f in self.csv_files:
                self.file_listbox.insert(tk.END, f)
            self.status_var.set(f"Found {len(self.csv_files)} CSV files")
        except Exception as e:
            messagebox.showerror("Error", f"Error loading file list: {e}")
            self.status_var.set("Error loading files")
            #แทรกบรรทัดนี้
    def load_random_10_files(self):
        """Sample 10 random CSV files from the current method's directory and show only those."""
        try:
            method_dir = self.get_method_dir(self.single_method_var.get())
            if not method_dir or not os.path.exists(method_dir):
                self.status_var.set(f"Directory not found: {method_dir}")
                return
            all_files = [f for f in os.listdir(method_dir) if f.lower().endswith('.csv')]
            if not all_files:
                self.status_var.set("No CSV files found")
                return
            sample_size = min(10, len(all_files))
            self.csv_files = sorted(random.sample(all_files, sample_size))
            # จำ timestamp ของไฟล์ที่สุ่มไว้ ให้ MAE/MSE ใช้ set เดียวกันได้
            self.active_random_timestamps = {self.get_common_filename_part(f) for f in self.csv_files}
            self.random_filter_active = True
            self.file_listbox.delete(0, tk.END)
            for f in self.csv_files:
                self.file_listbox.insert(tk.END, f)
            self.status_var.set(f"Showing {len(self.csv_files)} random character(s) out of {len(all_files)} — MAE/MSE will use these too")
            if self.csv_files:
                self.file_listbox.selection_clear(0, tk.END)
                self.file_listbox.selection_set(0)
                self.file_listbox.activate(0)
                self.on_file_select(None)
        except Exception as e:
            messagebox.showerror("Error", f"Error loading random files: {e}")
            self.status_var.set("Error loading random files")        

    def on_file_select(self, event):
        if not self.file_listbox.curselection():
            return
        idx = self.file_listbox.curselection()[0]
        self.last_selected_index = idx  # store index
        filename = self.file_listbox.get(idx)
        self.current_file = filename
        self.file_info_label.config(text=f"Selected: {filename}")
        method_dir = self.get_method_dir(self.single_method_var.get())
        if not method_dir:
            self.status_var.set("Method directory not found")
            return
        self.load_and_display_file(os.path.join(method_dir, filename))

    def load_and_display_file(self, filepath):
        try:
            filename = os.path.basename(filepath)
            self._draw_trajectory(filepath, self.single_method_var.get(), filename)
            self._update_residual_plot()
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error", f"Error loading file: {e}")
            self.status_var.set(f"Error loading {os.path.basename(filepath)}")

    # ---------------- Drawing ----------------
    def _draw_trajectory(self, filepath, method, filename):
        self.fig.clear()
        default_zoom = 2.5
        target_file = filepath if os.path.exists(filepath) else None
        ax_img = self.fig.add_subplot(111)
        if target_file is not None:
            char_image = self.process_file(target_file, (0, 0, 0), self.h, self.w)
            char_image = self.apply_image_flip(char_image)
            ax_img.imshow(cv2.cvtColor(char_image, cv2.COLOR_BGR2RGB))
            ax_img.set_title(f"Method: {method} - {os.path.basename(target_file)}")
            h_, w_ = char_image.shape[:2]
            cx, cy = w_ / 2, h_ / 2
            zoom_w = w_ / default_zoom / 2
            zoom_h = h_ / default_zoom / 2
            ax_img.set_xlim(cx - zoom_w, cx + zoom_w)
            ax_img.set_ylim(cy + zoom_h, cy - zoom_h)
        else:
            ax_img.imshow(np.ones((self.h, self.w, 3), dtype=np.uint8) * 255)
            ax_img.set_title(f"{method}\n(File not found)")
        ax_img.set_aspect('equal')
        # Removed spacebar instruction text
        # self.fig.text(0.5, 0.01, "Press SPACEBAR to save this character", ha='center', fontsize=10,
        #               bbox=dict(facecolor='yellow', alpha=0.5))
        self.canvas.draw()
        self.status_var.set(f"Displaying {filename}")

    def _update_residual_plot(self):
        self.res_fig.clear()
        if not self.current_file:
            ax = self.res_fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No file selected', ha='center', va='center')
            ax.axis('off')
            self.res_canvas.draw(); return
        method_label = self.single_method_var.get()
        base_label = getattr(self, 'residual_base_method', 'Original')
        if method_label == base_label:
            ax = self.res_fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Residuals not available for base method ("{base_label}")', ha='center', va='center')
            ax.axis('off')
            self.res_canvas.draw(); return
        method_dir = self.get_method_dir(method_label)
        base_dir = self.get_method_dir(base_label)
        if not method_dir or not base_dir or not os.path.isdir(method_dir) or not os.path.isdir(base_dir):
            ax = self.res_fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Base or method directory missing\nBase: {base_label}\nMethod: {method_label}', ha='center', va='center')
            ax.axis('off')
            self.res_canvas.draw(); return
        common_part = self.get_common_filename_part(self.current_file)
        def find_matching(dir_path):
            for f in os.listdir(dir_path):
                if f.lower().endswith('.csv') and self.get_common_filename_part(f) == common_part:
                    return os.path.join(dir_path, f)
            return None
        method_file = find_matching(method_dir)
        base_file = find_matching(base_dir)
        if not method_file or not base_file or not os.path.exists(method_file) or not os.path.exists(base_file):
            ax = self.res_fig.add_subplot(111)
            ax.text(0.5, 0.5, 'Base or method file missing', ha='center', va='center')
            ax.axis('off')
            self.res_canvas.draw(); return
        try:
            df_m = pd.read_csv(method_file, header=None)
            df_b = pd.read_csv(base_file, header=None)
            if df_m.shape[1] < 3 or df_b.shape[1] < 3:
                ax = self.res_fig.add_subplot(111)
                ax.text(0.5, 0.5, 'Insufficient columns for residuals', ha='center', va='center')
                ax.axis('off')
            else:
                min_len = min(len(df_m), len(df_b))
                x_res = (df_m.iloc[:min_len, 0] - df_b.iloc[:min_len, 0]).to_numpy()
                y_res = (df_m.iloc[:min_len, 1] - df_b.iloc[:min_len, 1]).to_numpy()
                z_res = (df_m.iloc[:min_len, 2] - df_b.iloc[:min_len, 2]).to_numpy()
                idx = np.arange(min_len)
                ax_x = self.res_fig.add_subplot(311)
                ax_y = self.res_fig.add_subplot(312)
                ax_z = self.res_fig.add_subplot(313)
                # X
                ax_x.scatter(idx, x_res, s=8, c='red'); ax_x.axhline(0, color='gray', lw=1); ax_x.set_ylabel('Res X'); ax_x.grid(True, ls='--', alpha=0.5)
                # Y
                ax_y.scatter(idx, y_res, s=8, c='green'); ax_y.axhline(0, color='gray', lw=1); ax_y.set_ylabel('Res Y'); ax_y.grid(True, ls='--', alpha=0.5)
                # Z
                ax_z.scatter(idx, z_res, s=8, c='blue'); ax_z.axhline(0, color='gray', lw=1); ax_z.set_ylabel('Res Z'); ax_z.set_xlabel('Index'); ax_z.grid(True, ls='--', alpha=0.5)
                #แทรกค่า ตรงนี้ โค้ดใหม่
                # --- MAE / RMSE per axis + overall ---
                mae_x = np.mean(np.abs(x_res)); rmse_x = np.sqrt(np.mean(x_res.astype(float) ** 2))
                mae_y = np.mean(np.abs(y_res)); rmse_y = np.sqrt(np.mean(y_res.astype(float) ** 2))
                mae_z = np.mean(np.abs(z_res)); rmse_z = np.sqrt(np.mean(z_res.astype(float) ** 2))
                all_res = np.concatenate([x_res, y_res, z_res]).astype(float)
                mae_all = np.mean(np.abs(all_res)); rmse_all = np.sqrt(np.mean(all_res ** 2))

                stats_text = (
                    f"MAE   —  X: {mae_x:.3f}   Y: {mae_y:.3f}   Z: {mae_z:.3f}   |   All: {mae_all:.3f}\n"
                    f"RMSE  —  X: {rmse_x:.3f}   Y: {rmse_y:.3f}   Z: {rmse_z:.3f}   |   All: {rmse_all:.3f}"
                )
                self.res_fig.text(0.5, 0.955, stats_text, ha='center', va='top', fontsize=9,
                                   family='monospace',
                                   bbox=dict(facecolor='#f0f0f0', edgecolor='gray', alpha=0.9))

                self.res_fig.suptitle(f"Residuals: {method_label} vs {base_label} - {os.path.basename(method_file)}", y=0.995)
                self.res_fig.tight_layout(rect=[0, 0.02, 1, 0.88])
        except Exception as e:
            ax = self.res_fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Error computing residuals\n{e}', ha='center', va='center')
            ax.axis('off')
        self.res_canvas.draw()

    # ---------------- Actions ----------------
    def save_selected_file(self):
        if not self.current_file:
            messagebox.showinfo("No Selection", "Please select a file first")
            return
        try:
            os.makedirs("Select_csv", exist_ok=True)
            os.makedirs("Select_img", exist_ok=True)
            os.makedirs("Select_residual", exist_ok=True)
            method_dir = self.get_method_dir(self.single_method_var.get())
            if not method_dir:
                self.status_var.set("Method directory not found")
                return
            source_path = os.path.join(method_dir, self.current_file)
            if os.path.exists(source_path):
                shutil.copy2(source_path, os.path.join("Select_csv", self.current_file))
            base_label = getattr(self, 'residual_base_method', 'Original')
            # Ensure residual figure reflects current selection
            self._update_residual_plot()
            # Save trajectory image
            base_name_no_ext = os.path.splitext(self.current_file)[0]
            img_path = os.path.join("Select_img", base_name_no_ext + ".png")
            self.fig.savefig(img_path, bbox_inches='tight', dpi=150)
            # Save residual image (always) with prefix residual_
            residual_img_path = os.path.join("Select_residual", f"residual_{base_name_no_ext}.png")
            try:
                self.res_fig.savefig(residual_img_path, bbox_inches='tight', dpi=150)
            except Exception:
                pass
            self.status_var.set(f"Saved {self.current_file} (trajectory + residual)")
        except Exception as e:
            messagebox.showerror("Error", f"Error saving file: {e}")
            self.status_var.set("Error saving file")

    def save_all_methods_files(self):
        if not self.current_file:
            messagebox.showinfo("No Selection", "Please select a file first")
            return
        try:
            os.makedirs("Select_csv", exist_ok=True)
            os.makedirs("Select_img", exist_ok=True)
            os.makedirs("Select_residual", exist_ok=True)
            common_part = self.get_common_filename_part(self.current_file)
            saved = 0
            all_methods = self.get_all_methods()
            base_label = getattr(self, 'residual_base_method', 'Original')
            base_dir = self.get_method_dir(base_label)
            base_file_cache = {}
            # Preload base file path for current common_part
            base_file_match = None
            if base_dir and os.path.isdir(base_dir):
                for bf in os.listdir(base_dir):
                    if self.get_common_filename_part(bf) == common_part and bf.lower().endswith('.csv'):
                        base_file_match = os.path.join(base_dir, bf); break
            for method, dir_path in all_methods.items():
                if not os.path.exists(dir_path):
                    continue
                target_file = None; target_filename = None
                for f in os.listdir(dir_path):
                    if self.get_common_filename_part(f) == common_part and f.lower().endswith('.csv'):
                        target_file = os.path.join(dir_path, f); target_filename = f; break
                if not target_file or not os.path.exists(target_file):
                    continue
                # Copy CSV with method prefix to avoid overwrite
                try:
                    shutil.copy2(target_file, os.path.join("Select_csv", f"{method}_{target_filename}"))
                except Exception:
                    pass
                # === Trajectory Figure (only) ===
                traj_fig = plt.Figure(figsize=(12, 10))
                default_zoom = 2.5
                ax = traj_fig.add_subplot(111)
                img = self.process_file(target_file, (0,0,0), self.h, self.w)
                img = self.apply_image_flip(img)
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                title_suffix = "(Base)" if method == base_label else f"vs {base_label}"
                ax.set_title(f"Method: {method} - {os.path.basename(target_file)} {title_suffix if method != base_label else '(Base)'}")
                h_, w_ = img.shape[:2]; cx, cy = w_/2, h_/2; zoom_w = w_/default_zoom/2; zoom_h = h_/default_zoom/2
                ax.set_xlim(cx-zoom_w, cx+zoom_w); ax.set_ylim(cy+zoom_h, cy-zoom_h); ax.set_aspect('equal')
                base_no_ext = os.path.splitext(target_filename)[0] + f"_{method}"
                traj_img_out = os.path.join("Select_img", f"{base_no_ext}.png")
                traj_fig.savefig(traj_img_out, bbox_inches='tight', dpi=150)
                plt.close(traj_fig)
                # === Residual Figure ===
                residual_fig = plt.Figure(figsize=(12, 10))
                if method == base_label or not base_file_match or not os.path.exists(base_file_match):
                    # Placeholder residual (base method or missing base)
                    axr = residual_fig.add_subplot(111)
                    msg = 'No residual (base method)' if method == base_label else 'Base file missing'
                    axr.text(0.5,0.5,msg,ha='center',va='center')
                    axr.axis('off')
                else:
                    try:
                        df_m = pd.read_csv(target_file, header=None)
                        df_b = pd.read_csv(base_file_match, header=None)
                        if df_m.shape[1] >= 3 and df_b.shape[1] >= 3:
                            min_len = min(len(df_m), len(df_b))
                            if min_len > 0:
                                x_res = (df_m.iloc[:min_len,0]-df_b.iloc[:min_len,0]).to_numpy()
                                y_res = (df_m.iloc[:min_len,1]-df_b.iloc[:min_len,1]).to_numpy()
                                z_res = (df_m.iloc[:min_len,2]-df_b.iloc[:min_len,2]).to_numpy()
                                idx = np.arange(min_len)
                                ax_x = residual_fig.add_subplot(311); ax_y = residual_fig.add_subplot(312); ax_z = residual_fig.add_subplot(313)
                                # X
                                ax_x.scatter(idx, x_res, s=8, c='red'); ax_x.axhline(0, color='gray', lw=1); ax_x.set_ylabel('Res X'); ax_x.grid(True, ls='--', alpha=0.5)
                                # Y
                                ax_y.scatter(idx, y_res, s=8, c='green'); ax_y.axhline(0, color='gray', lw=1); ax_y.set_ylabel('Res Y'); ax_y.grid(True, ls='--', alpha=0.5)
                                # Z
                                ax_z.scatter(idx, z_res, s=8, c='blue'); ax_z.axhline(0, color='gray', lw=1); ax_z.set_ylabel('Res Z'); ax_z.set_xlabel('Index'); ax_z.grid(True, ls='--', alpha=0.5)
                                residual_fig.suptitle(f"Residuals: {method} vs {base_label} - {os.path.basename(target_file)}")
                                residual_fig.tight_layout(rect=[0, 0.02, 1, 0.96])
                        else:
                            axr = residual_fig.add_subplot(111); axr.text(0.5,0.5,'Insufficient columns',ha='center',va='center'); axr.axis('off')
                    except Exception:
                        axr = residual_fig.add_subplot(111); axr.text(0.5,0.5,'Error computing residual',ha='center',va='center'); axr.axis('off')
                residual_img_out = os.path.join("Select_residual", f"residual_{base_no_ext}.png")
                residual_fig.savefig(residual_img_out, bbox_inches='tight', dpi=150)
                plt.close(residual_fig)
                saved += 1
            self.status_var.set(f"Saved {saved} methods (trajectory + residual) for {self.current_file}")
        except Exception as e:
            messagebox.showerror("Error", f"Error saving files: {e}")
            self.status_var.set("Error saving files")

    def calculate_average_mae(self, reference_method=None):
        """Calculate MAE & MSE for every method against the selected reference method."""
        try:
            ref_method = reference_method or self.mae_reference_method or 'Original'
            self.status_var.set(f"Calculating MAE & MSE (Reference: {ref_method})...")
            ref_dir = self.get_method_dir(ref_method)
            if not ref_dir or not os.path.exists(ref_dir):
                messagebox.showerror("Error", f"Reference directory not found for method '{ref_method}'")
                return
            ref_files = [f for f in os.listdir(ref_dir) if f.lower().endswith('.csv')]
            if not ref_files:
                messagebox.showerror("Error", f"No reference files found in {ref_dir}")
                return
            results = {}
            for method, dir_path in self.get_all_methods().items():
                if method == ref_method:
                    continue  # skip comparing reference to itself
                if not os.path.exists(dir_path):
                    results[method] = 'Directory not found'; continue
                mae_x_list = []; mae_y_list = []; mae_z_list = []
                mse_x_list = []; mse_y_list = []; mse_z_list = []
                processed = 0
                for ref_file in ref_files:
                    common = self.get_common_filename_part(ref_file)
                    method_file = None
                    for f in os.listdir(dir_path):
                        if f.lower().endswith('.csv') and self.get_common_filename_part(f) == common:
                            method_file = os.path.join(dir_path, f); break
                    if not method_file: continue
                    try:
                        df_r = pd.read_csv(os.path.join(ref_dir, ref_file), header=None)
                        df_m = pd.read_csv(method_file, header=None)
                        if df_r.shape[1] >= 3 and df_m.shape[1] >= 3:
                            mlen = min(len(df_r), len(df_m))
                            x_res = df_m.iloc[:mlen,0]-df_r.iloc[:mlen,0]
                            y_res = df_m.iloc[:mlen,1]-df_r.iloc[:mlen,1]
                            z_res = df_m.iloc[:mlen,2]-df_r.iloc[:mlen,2]
                            mae_x_list.append(np.mean(np.abs(x_res)))
                            mae_y_list.append(np.mean(np.abs(y_res)))
                            mae_z_list.append(np.mean(np.abs(z_res)))
                            mse_x_list.append(np.mean(x_res**2))
                            mse_y_list.append(np.mean(y_res**2))
                            mse_z_list.append(np.mean(z_res**2))
                            processed += 1
                    except Exception:
                        continue
                if processed:
                    avg_mae_x = float(np.mean(mae_x_list)); avg_mae_y = float(np.mean(mae_y_list)); avg_mae_z = float(np.mean(mae_z_list))
                    avg_mse_x = float(np.mean(mse_x_list)); avg_mse_y = float(np.mean(mse_y_list)); avg_mse_z = float(np.mean(mse_z_list))
                    results[method] = {
                        'files_processed': processed,
                        'avg_mae_x': avg_mae_x,
                        'avg_mae_y': avg_mae_y,
                        'avg_mae_z': avg_mae_z,
                        'overall_mae': (avg_mae_x + avg_mae_y + avg_mae_z)/3,
                        'avg_mse_x': avg_mse_x,
                        'avg_mse_y': avg_mse_y,
                        'avg_mse_z': avg_mse_z,
                        'overall_mse': (avg_mse_x + avg_mse_y + avg_mse_z)/3
                    }
                else:
                    results[method] = 'No matching files found'
            self.show_mae_results(results, len(ref_files), ref_method)
        except Exception as e:
            messagebox.showerror("Error", f"Error calculating MAE & MSE: {e}")
            self.status_var.set("Error calculating MAE & MSE")

    def show_mae_results(self, results, total_ref_files, reference_method):
        win = tk.Toplevel(self.root)
        win.title(f"Average MAE & MSE Results (Reference: {reference_method})")
        win.geometry("800x600")
        main = ttk.Frame(win); main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        text_frame = ttk.Frame(main); text_frame.pack(fill=tk.BOTH, expand=True)
        txt = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10))
        sb = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); sb.pack(side=tk.RIGHT, fill=tk.Y)
        # Build summary text via helper
        result_text = self._build_mae_summary_text(reference_method, results, total_ref_files)
        txt.insert(tk.END, result_text); txt.config(state=tk.DISABLED)
        save_frame = ttk.Frame(main); save_frame.pack(fill=tk.X, pady=5)
        def save_results():
            try:
                os.makedirs('MAE_Results', exist_ok=True)
                timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
                safe_ref = re.sub(r'[^A-Za-z0-9_-]+','_', reference_method)
                fname = f"MAE_Results/mae_mse_results_ref_{safe_ref}_{timestamp}.txt"
                with open(fname,'w',encoding='utf-8') as f: f.write(result_text)
                messagebox.showinfo('Saved', f'Results saved to {fname}')
            except Exception as e:
                messagebox.showerror('Error', f'Error saving results: {e}')
        ttk.Button(save_frame, text='Save Results', command=save_results).pack(side=tk.RIGHT, padx=5)
        ttk.Button(save_frame, text='Close', command=win.destroy).pack(side=tk.RIGHT, padx=5)
        self.status_var.set(f"MAE & MSE calculation completed for {len([m for m,r in results.items() if isinstance(r, dict)])} methods (Reference: {reference_method})")

    # Helper to build MAE/MSE summary text (used by sync + async flows)
    def _build_mae_summary_text(self, reference_method, results, total_ref_files):
        sorted_methods = [(m,r) for m,r in results.items() if isinstance(r, dict)]
        sorted_methods.sort(key=lambda x: x[1]['overall_mae'])
        header = f"Average MAE & MSE Results (Reference: {reference_method})\n"
        result_text = header + '='*len(header.strip()) + "\n" + f"Total Reference Files: {total_ref_files}\n\n"
        for method, r in sorted_methods:
            result_text += (f"Method: {method}\n"
                            f"  Files Processed: {r['files_processed']}/{total_ref_files}\n"
                            f"  Average MAE X: {r['avg_mae_x']:.4f}\n"
                            f"  Average MAE Y: {r['avg_mae_y']:.4f}\n"
                            f"  Average MAE Z: {r['avg_mae_z']:.4f}\n"
                            f"  Overall MAE:   {r['overall_mae']:.4f}\n"
                            f"  Average MSE X: {r['avg_mse_x']:.4f}\n"
                            f"  Average MSE Y: {r['avg_mse_y']:.4f}\n"
                            f"  Average MSE Z: {r['avg_mse_z']:.4f}\n"
                            f"  Overall MSE:   {r['overall_mse']:.4f}\n" + '  ' + '-'*40 + '\n')
        error_methods = [(m,r) for m,r in results.items() if isinstance(r,str)]
        if error_methods:
            result_text += "\nMethods with Errors:\n"
            for m, err in error_methods:
                result_text += f"  {m}: {err}\n"
        result_text += "\n\nRanking (by Overall MAE):\n" + '='*40 + '\n'
        for i,(m,r) in enumerate(sorted_methods,1):
            result_text += f"{i:2d}. {m:<18} (MAE: {r['overall_mae']:.4f}, MSE: {r['overall_mse']:.4f})\n"
        return result_text

    # ---------------- Async MAE/MSE ----------------
    def start_mae_calculation_async(self, reference_method, compare_methods=None):
        """Initialize asynchronous (non-blocking) MAE/MSE calculation with progress UI.
        compare_methods: optional explicit list of method names to compare; if None -> all except reference.
        """
        if self.mae_async_running:
            messagebox.showinfo('Busy', 'A MAE/MSE calculation is already running.')
            return
        ref_dir = self.get_method_dir(reference_method)
        if not ref_dir or not os.path.exists(ref_dir):
            messagebox.showerror('Error', f'Reference directory not found for method "{reference_method}"')
            return
        ref_files = [f for f in os.listdir(ref_dir) if f.lower().endswith('.csv')]

        # NEW: ถ้าอยู่ในโหมด Random 10 ให้กรองเหลือเฉพาะไฟล์ที่ timestamp ตรงกับที่สุ่มไว้
        if self.random_filter_active and self.active_random_timestamps:
            filtered = [f for f in ref_files if self.get_common_filename_part(f) in self.active_random_timestamps]
            if not filtered:
                messagebox.showerror('Error',
                    f'None of the 10 randomly selected characters exist in "{reference_method}" folder.')
                return
            ref_files = filtered

        if not ref_files:
            messagebox.showerror('Error', f'No reference files in {ref_dir}')
            return
        if compare_methods is None:
            methods = [m for m in self.get_all_methods().keys() if m != reference_method]
        else:
            methods = [m for m in compare_methods if m != reference_method]
        if not methods:
            messagebox.showerror('Error', 'No comparison methods to process.')
            return
        total_steps = max(1, len(methods) * len(ref_files))
        # Create progress window
        win = tk.Toplevel(self.root)
        win.title(f"MAE/MSE Progress (Ref: {reference_method})")
        win.geometry('650x500')
        try:
            win.minsize(620, 460)
        except Exception:
            pass
        win.protocol('WM_DELETE_WINDOW', lambda: None)
        frm = ttk.Frame(win); frm.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        ttk.Label(frm, text=f"Reference Method: {reference_method}", font=('Arial',11,'bold')).pack(anchor='w')
        ttk.Label(frm, text=f"Comparing {len(methods)} methods").pack(anchor='w')
        #แทรกเพิ่ม 
        if self.random_filter_active:
            ttk.Label(frm, text=f"⚠ Limited to {len(ref_files)} randomly sampled character(s)",
                foreground='#a05a00').pack(anchor='w')
            
        self.mae_prog_label = ttk.Label(frm, text='Initializing...')
        self.mae_prog_label.pack(fill=tk.X, pady=(4,4))
        self.mae_progress = ttk.Progressbar(frm, maximum=total_steps)
        self.mae_progress.pack(fill=tk.X, pady=(0,6))
        text_frame = ttk.Frame(frm); text_frame.pack(fill=tk.BOTH, expand=True)
        self.mae_log = tk.Text(text_frame, font=('Courier',9), wrap='none')
        ysb = ttk.Scrollbar(text_frame, orient='vertical', command=self.mae_log.yview)
        self.mae_log.configure(yscrollcommand=ysb.set)
        self.mae_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); ysb.pack(side=tk.RIGHT, fill=tk.Y)
        btn_bar = ttk.Frame(frm); btn_bar.pack(fill=tk.X, pady=4)
        self.btn_cancel = ttk.Button(btn_bar, text='Cancel', command=self._mae_cancel)
        self.btn_cancel.pack(side=tk.LEFT, padx=4)
        self.btn_save = ttk.Button(btn_bar, text='Save Results', command=self._mae_save_results, state=tk.DISABLED)
        self.btn_save.pack(side=tk.RIGHT, padx=4)
        self.btn_close = ttk.Button(btn_bar, text='Close', command=lambda: self._mae_close(win), state=tk.DISABLED)
        self.btn_close.pack(side=tk.RIGHT, padx=4)
        self.mae_async_running = True
        self.mae_async_state = {
            'window': win,
            'reference_method': reference_method,
            'ref_dir': ref_dir,
            'ref_files': ref_files,
            'methods': methods,
            'method_index': 0,
            'file_index': 0,
            'results': {},
            'current_acc': None,
            'cancelled': False,
            'total_steps': total_steps,
            'steps_done': 0
        }
        self.status_var.set(f"Async MAE/MSE started (Reference: {reference_method})")
        self._mae_log(f"Started MAE/MSE calculation with {len(methods)} methods and {len(ref_files)} reference files.\n")
        self.root.after(10, self._mae_process_next_step)

    def _mae_log(self, text):
        if not hasattr(self, 'mae_log') or not self.mae_log:
            return
        self.mae_log.insert(tk.END, text)
        self.mae_log.see(tk.END)

    def _mae_cancel(self):
        if self.mae_async_state:
            self.mae_async_state['cancelled'] = True
            self._mae_log("Cancellation requested...\n")
            self.status_var.set('Cancelling MAE/MSE...')
            self.btn_cancel.config(state=tk.DISABLED)

    def _mae_close(self, window):
        try:
            window.destroy()
        except Exception:
            pass

    def _mae_save_results(self):
        st = self.mae_async_state
        if not st or not st.get('results'):
            return
        results = st['results']
        reference_method = st['reference_method']
        total_ref_files = len(st['ref_files'])
        # Use pre-built summary if present else build now
        summary_text = st.get('summary_text') or self._build_mae_summary_text(reference_method, results, total_ref_files)
        try:
            os.makedirs('MAE_Results', exist_ok=True)
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            safe_ref = re.sub(r'[^A-Za-z0-9_-]+','_', reference_method)
            fname = f"MAE_Results/mae_mse_results_ref_{safe_ref}_{timestamp}.txt"
            with open(fname, 'w', encoding='utf-8') as f:
                f.write(summary_text)
            messagebox.showinfo('Saved', f'Results saved to {fname}')
        except Exception as e:
            messagebox.showerror('Error', f'Error saving results: {e}')

    def _mae_process_next_step(self):
        st = self.mae_async_state
        if not st:
            return
        if st['cancelled']:
            self._mae_log('Calculation cancelled by user.\n')
            self.mae_prog_label.config(text='Cancelled')
            # Enable Close; enable Save only if results exist
            try:
                self.btn_close.config(state=tk.NORMAL)
                self.btn_close.state(['!disabled'])
                if st['results']:
                    self.btn_save.config(state=tk.NORMAL)
                    self.btn_save.state(['!disabled'])
                else:
                    self.btn_save.config(state=tk.DISABLED)
                    self.btn_save.state(['disabled'])
                self.btn_cancel.config(state=tk.DISABLED)
                self.btn_cancel.state(['disabled'])
            except Exception:
                pass
            self.status_var.set('MAE/MSE calculation cancelled')
            self.mae_async_running = False
            # Build partial summary if any processed
            if st['results']:
                partial_summary = self._build_mae_summary_text(st['reference_method'], st['results'], len(st['ref_files']))
                self._mae_log('\n=== Partial Summary ===\n' + partial_summary + '\n')
            try:
                st['window'].update_idletasks()
            except Exception:
                pass
            return
        methods = st['methods']
        if st['method_index'] >= len(methods):
            # Finished all methods
            self._mae_log('\nAll methods processed. Finalizing...\n')
            self.mae_prog_label.config(text='Completed')
            try:
                self.btn_cancel.config(state=tk.DISABLED)
                self.btn_cancel.state(['disabled'])
                self.btn_save.config(state=tk.NORMAL)
                self.btn_save.state(['!disabled'])
                self.btn_close.config(state=tk.NORMAL)
                self.btn_close.state(['!disabled'])
            except Exception:
                pass
            self.status_var.set('MAE/MSE calculation complete')
            self.mae_async_running = False
            # Build and append summary
            summary_text = self._build_mae_summary_text(st['reference_method'], st['results'], len(st['ref_files']))
            st['summary_text'] = summary_text
            self._mae_log('\n=== Summary (Sorted & Ranked) ===\n' + summary_text + '\n')
            try:
                st['window'].update_idletasks()
            except Exception:
                pass
            return
        current_method = methods[st['method_index']]
        ref_files = st['ref_files']
        total_ref = len(ref_files)
        # Initialize accumulator for this method
        if st['file_index'] == 0 and st['current_acc'] is None:
            dir_path = self.get_method_dir(current_method)
            if not dir_path or not os.path.exists(dir_path):
                st['results'][current_method] = 'Directory not found'
                self._mae_log(f"[SKIP] {current_method}: directory not found\n")
                st['method_index'] += 1
                st['file_index'] = 0
                st['current_acc'] = None
                self.root.after(1, self._mae_process_next_step)
                return
            st['current_acc'] = {
                'mae_x': [], 'mae_y': [], 'mae_z': [],
                'mse_x': [], 'mse_y': [], 'mse_z': [],
                'processed': 0,
                'dir_path': dir_path
            }
            self._mae_log(f"[START] {current_method}\n")
        acc = st['current_acc']
        if st['file_index'] < total_ref:
            ref_file = ref_files[st['file_index']]
            common = self.get_common_filename_part(ref_file)
            method_file = None
            try:
                for f in os.listdir(acc['dir_path']):
                    if f.lower().endswith('.csv') and self.get_common_filename_part(f) == common:
                        method_file = os.path.join(acc['dir_path'], f); break
                if method_file:
                    df_r = pd.read_csv(os.path.join(st['ref_dir'], ref_file), header=None)
                    df_m = pd.read_csv(method_file, header=None)
                    if df_r.shape[1] >= 3 and df_m.shape[1] >= 3:
                        mlen = min(len(df_r), len(df_m))
                        if mlen > 0:
                            x_res = df_m.iloc[:mlen,0]-df_r.iloc[:mlen,0]
                            y_res = df_m.iloc[:mlen,1]-df_r.iloc[:mlen,1]
                            z_res = df_m.iloc[:mlen,2]-df_r.iloc[:mlen,2]
                            acc['mae_x'].append(float(np.mean(np.abs(x_res))))
                            acc['mae_y'].append(float(np.mean(np.abs(y_res))))
                            acc['mae_z'].append(float(np.mean(np.abs(z_res))))
                            acc['mse_x'].append(float(np.mean(x_res**2)))
                            acc['mse_y'].append(float(np.mean(y_res**2)))
                            acc['mse_z'].append(float(np.mean(z_res**2)))
                            acc['processed'] += 1
                # Update progress indicators
                st['steps_done'] += 1
                self.mae_progress['value'] = st['steps_done']
                pct = (st['steps_done']/st['total_steps'])*100
                self.mae_prog_label.config(text=f"{current_method}: {st['file_index']+1}/{total_ref} files ({pct:.1f}%)")
            except Exception as e:
                self._mae_log(f"  Error processing {ref_file}: {e}\n")
                st['steps_done'] += 1
                self.mae_progress['value'] = st['steps_done']
            st['file_index'] += 1
            # Schedule next file
            self.root.after(1, self._mae_process_next_step)
            return
        # Finished current method
        if acc['processed']:
            avg_mae_x = float(np.mean(acc['mae_x'])); avg_mae_y = float(np.mean(acc['mae_y'])); avg_mae_z = float(np.mean(acc['mae_z']))
            avg_mse_x = float(np.mean(acc['mse_x'])); avg_mse_y = float(np.mean(acc['mse_y'])); avg_mse_z = float(np.mean(acc['mse_z']))
            st['results'][current_method] = {
                'files_processed': acc['processed'],
                'avg_mae_x': avg_mae_x,
                'avg_mae_y': avg_mae_y,
                'avg_mae_z': avg_mae_z,
                'overall_mae': (avg_mae_x + avg_mae_y + avg_mae_z)/3,
                'avg_mse_x': avg_mse_x,
                'avg_mse_y': avg_mse_y,
                'avg_mse_z': avg_mse_z,
                'overall_mse': (avg_mse_x + avg_mse_y + avg_mse_z)/3
            }
            self._mae_log(f"[DONE] {current_method}: files={acc['processed']} overall_MAE={st['results'][current_method]['overall_mae']:.4f}\n")
        else:
            st['results'][current_method] = 'No matching files found'
            self._mae_log(f"[DONE] {current_method}: No matching files.\n")
        # Move to next method
        st['method_index'] += 1
        st['file_index'] = 0
        st['current_acc'] = None
        self.root.after(1, self._mae_process_next_step)

    # ---------------- Helpers ----------------
    def search_files(self, event=None):
        term = self.search_var.get().lower()
        self.file_listbox.delete(0, tk.END)
        filtered = [f for f in self.csv_files if term in f.lower()]
        for f in filtered:
            self.file_listbox.insert(tk.END, f)
        self.status_var.set(f"Found {len(filtered)} files matching '{term}'" if term else f"Showing all {len(self.csv_files)} files")

    def clear_search(self):
        self.search_var.set(""); self.search_files(); self.search_entry.focus_set()

    def apply_image_flip(self, image):
        # Always flip horizontally
        return cv2.flip(image, 1)

    def _attach_zoom(self, fig, canvas):
        def on_scroll(event):
            ax = event.inaxes
            if ax is None: return
            base_scale = 1.2
            scale = 1 / base_scale if event.button == 'up' else (base_scale if event.button == 'down' else 1)
            xlim = ax.get_xlim(); ylim = ax.get_ylim(); xdata = event.xdata; ydata = event.ydata
            if xdata is None or ydata is None: return
            new_w = (xlim[1]-xlim[0]) * scale; new_h = (ylim[1]-ylim[0]) * scale
            relx = (xdata - xlim[0]) / (xlim[1]-xlim[0]) if xlim[1]!=xlim[0] else 0.5
            rely = (ydata - ylim[0]) / (ylim[1]-ylim[0]) if ylim[1]!=ylim[0] else 0.5
            ax.set_xlim([xdata - new_w*relx, xdata + new_w*(1-relx)])
            ax.set_ylim([ydata - new_h*rely, ydata + new_h*(1-rely)])
            canvas.draw_idle()
        state = {'panning': False, 'start': None, 'xlim': None, 'ylim': None}
        def on_press(event):
            if event.button == 3 and event.inaxes:
                state['panning'] = True; state['start'] = (event.x, event.y); state['xlim'] = event.inaxes.get_xlim(); state['ylim'] = event.inaxes.get_ylim()
        def on_release(event):
            if event.button == 3: state['panning'] = False; state['start']=None
        def on_motion(event):
            if state['panning'] and event.inaxes and state['start']:
                dx = event.x - state['start'][0]; dy = event.y - state['start'][1]
                ax = event.inaxes; xlim = state['xlim']; ylim = state['ylim']
                bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
                width, height = bbox.width*fig.dpi, bbox.height*fig.dpi
                if width==0 or height==0: return
                dx_data = -dx*(xlim[1]-xlim[0])/width; dy_data = -dy*(ylim[1]-ylim[0])/height
                ax.set_xlim(xlim[0]+dx_data, xlim[1]+dx_data); ax.set_ylim(ylim[0]+dy_data, ylim[1]+dy_data)
                canvas.draw_idle()
        canvas.mpl_connect('scroll_event', on_scroll)
        canvas.mpl_connect('button_press_event', on_press)
        canvas.mpl_connect('button_release_event', on_release)
        canvas.mpl_connect('motion_notify_event', on_motion)

    def get_common_filename_part(self, filename):
        pattern = r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})'
        m = re.search(pattern, filename)
        return m.group(1) if m else filename

    def draw_canvas(self, h, w):
        canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
        return canvas

    def drawing(self, canvas, hand_center_trajectory, color):
        for i in range(len(hand_center_trajectory)):
            thickness = int(hand_center_trajectory[i][2])
            thickness = 1 if thickness <= 0 else (255 if thickness > 255 else thickness)
            if i == 0:
                pt = (hand_center_trajectory[i][0], hand_center_trajectory[i][1])
                cv2.line(canvas, pt, pt, color, thickness)
            else:
                pt1 = (hand_center_trajectory[i-1][0], hand_center_trajectory[i-1][1])
                pt2 = (hand_center_trajectory[i][0], hand_center_trajectory[i][1])
                distance = math.sqrt((pt2[0]-pt1[0])**2 + (pt2[1]-pt1[1])**2)
                if distance < 50:
                    cv2.line(canvas, pt1, pt2, color, thickness)
        return canvas

    def process_file(self, file_path, color, h, w):
        try:
            df = pd.read_csv(file_path, header=None)
            if df.shape[1] < 3 or df.empty:
                return self.draw_canvas(h, w)
            trajectory = []
            xs, ys = [], []
            for row in df.values:
                if len(row) >= 3:
                    try:
                        x = int(float(row[0])); y = int(float(row[1])); t = int(float(row[2])) if len(row) > 2 else 5
                        xs.append(x); ys.append(y); trajectory.append((x, y, t))
                    except (ValueError, TypeError):
                        continue
            if not trajectory:
                return self.draw_canvas(h, w)
            min_x, max_x = min(xs), max(xs); min_y, max_y = min(ys), max(ys)
            center_x = (min_x + max_x) / 2; center_y = (min_y + max_y) / 2
            offset_x = w/2 - center_x; offset_y = h/2 - center_y
            centered = [(int(x+offset_x), int(y+offset_y), t) for (x,y,t) in trajectory]
            canvas = self.draw_canvas(h, w)
            return self.drawing(canvas, centered, color)
        except Exception:
            return self.draw_canvas(h, w)

    def open_settings_dialog(self):
        """Open dialog to view/edit directory paths for each method across groups."""
        win = tk.Toplevel(self.root)
        win.title('Method Paths Settings')
        win.geometry('860x640')
        win.minsize(820, 560)
        win.grab_set()

        notebook = ttk.Notebook(win)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Helper to build a tab for a group of methods
        def build_group_tab(title, mapping_dict):
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=title)
            header = ttk.Frame(frame); header.pack(fill=tk.X, pady=(4,2))
            ttk.Label(header, text=f"{title} Paths", font=('Segoe UI', 11, 'bold')).pack(side=tk.LEFT)
            col_names = ttk.Frame(frame); col_names.pack(fill=tk.X)
            ttk.Label(col_names, text='Method', width=20, anchor='w', style='Header.TLabel').grid(row=0, column=0, padx=4)
            ttk.Label(col_names, text='Directory Path', anchor='w').grid(row=0, column=1, padx=4, sticky='w')
            ttk.Label(col_names, text='Status', width=12, anchor='w').grid(row=0, column=2, padx=4)
            container = ttk.Frame(frame); container.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
            canvas = tk.Canvas(container, highlightthickness=0)
            vsb = ttk.Scrollbar(container, orient='vertical', command=canvas.yview)
            canvas.configure(yscrollcommand=vsb.set)
            canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            vsb.pack(side=tk.RIGHT, fill=tk.Y)
            inner = ttk.Frame(canvas)
            canvas.create_window((0,0), window=inner, anchor='nw')
            inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
            entries = {}
            def browse(m):
                path = filedialog.askdirectory(title=f'Select directory for {m}')
                if path:
                    entries[m]['var'].set(path.replace('\\', '/'))
                    update_status(m)
            def update_status(m):
                p = entries[m]['var'].get()
                exists = os.path.isdir(p)
                color = '#0a0' if exists else '#a00'
                txt = 'OK' if exists else 'Missing'
                entries[m]['status']['text'] = txt
                entries[m]['status'].configure(foreground=color)
            for r,(method, path) in enumerate(mapping_dict.items(), start=1):
                ttk.Label(inner, text=method, width=20, anchor='w').grid(row=r, column=0, padx=4, pady=2, sticky='w')
                var = tk.StringVar(value=path)
                ent = ttk.Entry(inner, textvariable=var, width=70)
                ent.grid(row=r, column=1, padx=4, pady=2, sticky='w')
                ttk.Button(inner, text='Browse', command=lambda m=method: browse(m)).grid(row=r, column=1, padx=4, pady=2, sticky='e')
                status_lbl = ttk.Label(inner, text='')
                status_lbl.grid(row=r, column=2, padx=4, pady=2, sticky='w')
                entries[method] = {'var': var, 'status': status_lbl}
                update_status(method)
            # Save button inside tab (applies only this group)
            def apply_group():
                changed = 0
                for m, obj in entries.items():
                    new_path = obj['var'].get().strip()
                    if mapping_dict[m] != new_path:
                        mapping_dict[m] = new_path
                        changed += 1
                        update_status(m)
                if changed:
                    self.status_var.set(f"Updated {changed} paths in {title}")
                    # If current method belongs here, reload list
                    if self.single_method_var.get() in mapping_dict:
                        self.load_file_list()
                else:
                    self.status_var.set("No changes applied")
            btn_bar = ttk.Frame(frame); btn_bar.pack(fill=tk.X, pady=4)
            ttk.Button(btn_bar, text=f"Apply {title}", command=apply_group).pack(side=tk.RIGHT, padx=4)
            return entries

        build_group_tab('Z-axis', self.z_method_paths)
        build_group_tab('Z-axis (Not Filter)', self.z_nf_method_paths)
        build_group_tab('XYZ-axis', self.xyz_method_paths)
        build_group_tab('Hybrid (TLOWESS)', self.hybrid_method_paths)
        build_group_tab('TCN', self.tcn_method_paths)  # new tab

        # NEW: Residual settings tab
        residual_tab = ttk.Frame(notebook)
        notebook.add(residual_tab, text='Residual')
        ttk.Label(residual_tab, text='Select Base Method for Residual Calculation', font=('Segoe UI', 11, 'bold')).pack(anchor='w', padx=10, pady=(10,4))
        ttk.Label(residual_tab, text='Choose the base method for residuals. Other methods will be compared against this.', foreground='#444').pack(anchor='w', padx=10, pady=(0,10))
        res_base_var = tk.StringVar(value=self.residual_base_method)
        # Scrollable list of radio buttons (all methods)
        container = ttk.Frame(residual_tab)
        container.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        canvas = tk.Canvas(container, highlightthickness=0)
        vsb = ttk.Scrollbar(container, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        inner = ttk.Frame(canvas)
        canvas.create_window((0,0), window=inner, anchor='nw')
        inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        all_methods_sorted = list(self.get_all_methods().keys())
        # put Original first if present
        if 'Original' in all_methods_sorted:
            all_methods_sorted.remove('Original')
            all_methods_sorted.insert(0, 'Original')
        for i, m in enumerate(all_methods_sorted):
            ttk.Radiobutton(inner, text=m, value=m, variable=res_base_var).grid(row=i, column=0, sticky='w', padx=6, pady=2)
        apply_frame = ttk.Frame(residual_tab)
        apply_frame.pack(fill=tk.X, pady=6)
        def apply_residual_base():
            new_base = res_base_var.get()
            if new_base != self.residual_base_method:
                self.residual_base_method = new_base
                self.residual_base_label.config(text=f"Residual Base: {self.residual_base_method}")
                self.status_var.set(f'Residual base changed to {new_base}')
                self._update_residual_plot()

            else:
                self.status_var.set('Residual base unchanged')
        ttk.Button(apply_frame, text='Apply Base Method', command=apply_residual_base).pack(side=tk.RIGHT, padx=6)

        # Global bottom buttons
        bottom = ttk.Frame(win); bottom.pack(fill=tk.X, padx=8, pady=4)
        def apply_all():
            # Just trigger reload; paths already updated by per-group Apply buttons if used
            self.load_file_list()
            self.status_var.set('Paths reloaded')
        ttk.Button(bottom, text='Reload File List', command=apply_all).pack(side=tk.RIGHT, padx=4)
        ttk.Button(bottom, text='Close', command=win.destroy).pack(side=tk.RIGHT, padx=4)

if __name__ == "__main__":
    root = tk.Tk()
    app = SimpleCSVViewerApp(root)
    root.mainloop()

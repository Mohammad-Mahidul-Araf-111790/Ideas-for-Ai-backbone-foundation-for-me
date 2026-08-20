import csv
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------
ACTIVATIONS = {
    "sigmoid": {
        "label": "Sigmoid",
        "fn": lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))),
        "deriv": lambda z, a: a * (1.0 - a),
        "latex": "σ(z) = 1 / (1 + e^(-z))",
    },
    "relu": {
        "label": "ReLU",
        "fn": lambda z: np.maximum(0.0, z),
        "deriv": lambda z, a: (z > 0).astype(float),
        "latex": "ReLU(z) = max(0, z)",
    },
    "tanh": {
        "label": "Tanh",
        "fn": lambda z: np.tanh(z),
        "deriv": lambda z, a: 1.0 - a ** 2,
        "latex": "tanh(z)",
    },
    "leaky_relu": {
        "label": "Leaky ReLU",
        "fn": lambda z: np.where(z > 0, z, 0.01 * z),
        "deriv": lambda z, a: np.where(z > 0, 1.0, 0.01),
        "latex": "LeakyReLU(z) = z if z>0 else 0.01*z",
    },
    "linear": {
        "label": "Linear",
        "fn": lambda z: z,
        "deriv": lambda z, a: np.ones_like(z),
        "latex": "f(z) = z",
    },
    "step": {
        "label": "Step (display only)",
        "fn": lambda z: (z >= 0).astype(float),
        "deriv": lambda z, a: np.zeros_like(z),
        "latex": "step(z) = 1 if z>=0 else 0",
    },
}

OUTPUT_ACTIVATIONS = {
    "sigmoid": {"label": "Sigmoid (binary)", "type": "binary"},
    "softmax": {"label": "Softmax (multiclass)", "type": "multiclass"},
    "linear": {"label": "Linear (regression)", "type": "regression"},
}

FONT_FAMILY = "Segoe UI"
FONT_BASE = 11
FONT_TITLE = 13
FONT_MATH_BASE = 11
FONT_CANVAS_BASE = 10


def parse_layer_sizes(text):
    """Parse architecture string like '2,3,4,2' into [2, 3, 4, 2]."""
    parts = [p.strip() for p in text.replace("|", ",").split(",") if p.strip()]
    sizes = [int(p) for p in parts]
    if len(sizes) < 2:
        raise ValueError("Need at least input and output layer sizes.")
    if any(s < 1 for s in sizes):
        raise ValueError("Each layer must have at least 1 neuron.")
    return sizes


def load_csv_dataset(path):
    """Load CSV: last column = label, preceding columns = features."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            try:
                vals = [float(c.strip()) for c in row if c.strip()]
            except ValueError:
                continue
            if len(vals) >= 2:
                rows.append(vals)
    if not rows:
        raise ValueError("No valid numeric rows found in CSV.")
    data = np.array(rows, dtype=float)
    X = data[:, :-1]
    y = data[:, -1]
    return X, y


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


# ---------------------------------------------------------------------------
# Flexible MLP (NumPy)
# ---------------------------------------------------------------------------
class FlexibleNetwork:
    def __init__(self, layer_sizes, hidden_act="relu", output_act="softmax", seed=42):
        self.layer_sizes = list(layer_sizes)
        self.hidden_act = hidden_act
        self.output_act = output_act
        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            scale = np.sqrt(2.0 / max(fan_in, 1))
            self.weights.append(self.rng.normal(0, scale, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self._cache = {}

    def _act(self, z, name):
        if name == "softmax":
            return softmax(z)
        return ACTIVATIONS[name]["fn"](z)

    def _act_deriv(self, z, a, name):
        if name == "softmax":
            return np.ones_like(a)  # handled in output delta
        return ACTIVATIONS[name]["deriv"](z, a)

    def forward_single(self, x):
        """Forward pass for one sample; caches intermediates."""
        a = np.array(x, dtype=float)
        nets, acts, act_names = [], [a], []
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            nets.append(z)
            is_output = i == len(self.weights) - 1
            act_name = self.output_act if is_output else self.hidden_act
            if is_output and act_name == "softmax":
                a = softmax(z)
            else:
                a = self._act(z, act_name)
            acts.append(a)
            act_names.append(act_name)
        self._cache = {"nets": nets, "acts": acts, "act_names": act_names, "x": np.array(x)}
        return acts[-1]

    def predict_proba_single(self, x):
        out = self.forward_single(x)
        if self.output_act == "softmax":
            return out
        if self.output_act == "sigmoid":
            return out
        return out

    def loss_single(self, x, y):
        out = self.forward_single(x)
        if self.output_act == "softmax":
            y_int = int(y)
            eps = 1e-15
            return -np.log(max(out[y_int], eps))
        if self.output_act == "sigmoid":
            eps = 1e-15
            p = np.clip(out[0], eps, 1 - eps)
            return -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return 0.5 * (out[0] - y) ** 2

    def loss_batch(self, X, y):
        return np.mean([self.loss_single(X[i], y[i]) for i in range(len(X))])

    def backward_single(self, x, y):
        self.forward_single(x)
        nets = self._cache["nets"]
        acts = self._cache["acts"]
        n_layers = len(self.weights)
        deltas = [None] * n_layers

        out = acts[-1]
        if self.output_act == "softmax":
            target = np.zeros(len(out))
            target[int(y)] = 1.0
            deltas[-1] = out - target
        elif self.output_act == "sigmoid":
            deltas[-1] = (out - y).reshape(-1)
        else:
            deltas[-1] = (out - np.array([y])).reshape(-1)

        for i in range(n_layers - 2, -1, -1):
            da = deltas[i + 1] @ self.weights[i + 1].T
            act_name = self.hidden_act
            deriv = self._act_deriv(nets[i], acts[i + 1], act_name)
            deltas[i] = da * deriv

        grads_w, grads_b = [], []
        for i in range(n_layers):
            grads_w.append(np.outer(acts[i], deltas[i]))
            grads_b.append(deltas[i].copy())
        return grads_w, grads_b, deltas

    def train_batch(self, X, y, lr):
        acc_w = [np.zeros_like(w) for w in self.weights]
        acc_b = [np.zeros_like(b) for b in self.biases]
        n = len(X)
        for i in range(n):
            gw, gb, _ = self.backward_single(X[i], y[i])
            for j in range(len(self.weights)):
                acc_w[j] += gw[j]
                acc_b[j] += gb[j]
        for j in range(len(self.weights)):
            self.weights[j] -= lr * acc_w[j] / n
            self.biases[j] -= lr * acc_b[j] / n
        return self.loss_batch(X, y)

    def set_weights_from_flat(self, values):
        idx = 0
        for i, W in enumerate(self.weights):
            size = W.size
            self.weights[i] = np.array(values[idx:idx + size], dtype=float).reshape(W.shape)
            idx += size
            self.biases[i] = np.array(values[idx:idx + self.biases[i].size], dtype=float)
            idx += self.biases[i].size

    def randomize(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for i in range(len(self.weights)):
            fan_in = self.layer_sizes[i]
            scale = np.sqrt(2.0 / max(fan_in, 1))
            self.weights[i] = self.rng.normal(0, scale, self.weights[i].shape)
            self.biases[i] = np.zeros_like(self.biases[i])


# ---------------------------------------------------------------------------
# Zoom helpers
# ---------------------------------------------------------------------------
class ZoomableCanvasFrame(ttk.Frame):
    """Canvas with scrollbars and zoom controls."""

    def __init__(self, parent, draw_callback, min_zoom=0.4, max_zoom=3.0, **kwargs):
        super().__init__(parent, **kwargs)
        self.draw_callback = draw_callback
        self.zoom = 1.0
        self.min_zoom = min_zoom
        self.max_zoom = max_zoom

        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(toolbar, text="NN View Zoom:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(toolbar, text="−", width=3, command=lambda: self.adjust_zoom(-0.1)).pack(side=tk.LEFT, padx=2)
        self.zoom_label = ttk.Label(toolbar, text="100%", width=6)
        self.zoom_label.pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="+", width=3, command=lambda: self.adjust_zoom(0.1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Reset", command=self.reset_zoom).pack(side=tk.LEFT, padx=6)

        body = ttk.Frame(self)
        body.pack(fill=tk.BOTH, expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(body, bg="#ffffff", highlightthickness=1, highlightbackground="#cccccc")
        self.h_scroll = ttk.Scrollbar(body, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.v_scroll = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=self.h_scroll.set, yscrollcommand=self.v_scroll.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.v_scroll.grid(row=0, column=1, sticky="ns")
        self.h_scroll.grid(row=1, column=0, sticky="ew")

        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<Control-MouseWheel>", self._on_wheel_zoom)
        self.canvas.bind("<Control-Button-4>", lambda e: self.adjust_zoom(0.1))
        self.canvas.bind("<Control-Button-5>", lambda e: self.adjust_zoom(-0.1))

    def _on_wheel_zoom(self, event):
        delta = 0.1 if event.delta > 0 else -0.1
        self.adjust_zoom(delta)

    def adjust_zoom(self, delta):
        self.zoom = float(np.clip(self.zoom + delta, self.min_zoom, self.max_zoom))
        self.zoom_label.config(text=f"{int(self.zoom * 100)}%")
        self.redraw()

    def reset_zoom(self):
        self.zoom = 1.0
        self.zoom_label.config(text="100%")
        self.redraw()

    def redraw(self):
        self.draw_callback(self.canvas, self.zoom)


class ZoomableTextPanel(ttk.Frame):
    """Text panel with font zoom."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.font_size = FONT_MATH_BASE
        self.min_size = 8
        self.max_size = 22

        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(toolbar, text="Math Zoom:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(toolbar, text="−", width=3, command=lambda: self.adjust_font(-1)).pack(side=tk.LEFT, padx=2)
        self.size_label = ttk.Label(toolbar, text=f"{self.font_size}pt", width=6)
        self.size_label.pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="+", width=3, command=lambda: self.adjust_font(1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Reset", command=self.reset_font).pack(side=tk.LEFT, padx=6)

        text_frame = ttk.Frame(self)
        text_frame.pack(fill=tk.BOTH, expand=True)
        self.text = tk.Text(
            text_frame, wrap=tk.WORD, font=("Consolas", self.font_size),
            bg="#1e1e1e", fg="#e0e0e0", insertbackground="white",
        )
        scroll = ttk.Scrollbar(text_frame, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.text.bind("<Control-MouseWheel>", self._on_wheel)
        self.text.bind("<Control-Button-4>", lambda e: self.adjust_font(1))
        self.text.bind("<Control-Button-5>", lambda e: self.adjust_font(-1))
        self._apply_tags()

    def _on_wheel(self, event):
        self.adjust_font(1 if event.delta > 0 else -1)

    def adjust_font(self, delta):
        self.font_size = int(np.clip(self.font_size + delta, self.min_size, self.max_size))
        self.size_label.config(text=f"{self.font_size}pt")
        self._apply_tags()

    def reset_font(self):
        self.font_size = FONT_MATH_BASE
        self.size_label.config(text=f"{self.font_size}pt")
        self._apply_tags()

    def _apply_tags(self):
        base = ("Consolas", self.font_size)
        self.text.configure(font=base)
        self.text.tag_configure("header", foreground="#4fc1ff", font=("Consolas", self.font_size + 1, "bold"))
        self.text.tag_configure("sub", foreground="#32cd32", font=("Consolas", self.font_size, "bold"))
        self.text.tag_configure("val", foreground="#ffd700", font=("Consolas", self.font_size, "bold"))
        self.text.tag_configure("calc", foreground="#ff6347", font=("Consolas", self.font_size))
        self.text.tag_configure("eq", foreground="#ffffff", font=("Consolas", self.font_size, "bold"))

    def set_content(self, writer_fn):
        self.text.delete("1.0", tk.END)
        writer_fn(self.text)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
class NNVisualizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Interactive Neural Network & MLP Training Visualizer")
        self.root.geometry("1440x900")
        self.root.minsize(1000, 650)

        self._setup_styles()

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.tab_single = ttk.Frame(self.notebook)
        self.tab_universal = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_single, text="  1. Single-Layer Perceptron  ")
        self.notebook.add(self.tab_universal, text="  2. Universal MLP Builder  ")

        self.init_single_layer_variables()
        self.init_universal_variables()
        self.build_single_layer_tab()
        self.build_universal_tab()

        self.root.bind("<Configure>", self._on_root_configure)

    def _setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("TNotebook", background="#f0f2f5")
        self.style.configure("TNotebook.Tab", font=(FONT_FAMILY, FONT_BASE, "bold"), padding=[12, 6])
        self.style.configure("TButton", font=(FONT_FAMILY, FONT_BASE, "bold"), padding=6)
        self.style.configure("TLabel", font=(FONT_FAMILY, FONT_BASE), background="#ffffff")
        self.style.configure("Title.TLabel", font=(FONT_FAMILY, FONT_TITLE, "bold"), background="#ffffff")
        self.style.configure("TLabelframe.Label", font=(FONT_FAMILY, FONT_BASE, "bold"))

    def _on_root_configure(self, event):
        if event.widget is self.root:
            if hasattr(self, "single_zoom_canvas"):
                self.single_zoom_canvas.redraw()
            if hasattr(self, "uni_zoom_canvas"):
                self.uni_zoom_canvas.redraw()

    # =========================================================================
    # SINGLE-LAYER
    # =========================================================================
    def init_single_layer_variables(self):
        self.single_x_toy = np.array([0.1, 0.2, 0.3])
        self.single_y_toy = np.array([0.0, 0.0, 1.0])
        self.single_x_study = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        self.single_y_study = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])

        self.single_x = self.single_x_toy.copy()
        self.single_y = self.single_y_toy.copy()
        self.single_dataset_name = "3-Point Toy Dataset"
        self.single_csv_path = None

        self.single_w = 0.7
        self.single_b = 0.1
        self.single_lr = 1.0
        self.single_activation = "sigmoid"

        self.single_history_loss = []
        self.single_history_w = []
        self.single_history_b = []
        self.single_epochs = 0
        self.single_selected_idx = 0

    def _single_activate(self, z):
        return ACTIVATIONS[self.single_activation]["fn"](z)

    def _single_activate_deriv(self, z, a):
        return ACTIVATIONS[self.single_activation]["deriv"](z, a)

    def calc_single_loss(self, w, b):
        z = w * self.single_x + b
        a = self._single_activate(z)
        if self.single_activation == "step":
            eps = 1e-15
            a = np.clip(a, eps, 1 - eps)
        eps = 1e-15
        a = np.clip(a, eps, 1.0 - eps)
        loss = -(self.single_y * np.log(a) + (1.0 - self.single_y) * np.log(1.0 - a))
        return np.mean(loss)

    def reset_single_layer(self):
        try:
            self.single_w = float(self.single_w_entry.get())
            self.single_b = float(self.single_b_entry.get())
            self.single_lr = float(self.single_lr_entry.get())
            self.single_activation = self.single_act_var.get()
        except ValueError:
            messagebox.showerror("Error", "Enter valid numbers for w, b, and learning rate.")
            return

        self.single_epochs = 0
        self.single_history_loss.clear()
        self.single_history_w.clear()
        self.single_history_b.clear()
        self.single_history_w.append(self.single_w)
        self.single_history_b.append(self.single_b)
        self.single_history_loss.append(self.calc_single_loss(self.single_w, self.single_b))

        self.single_zoom_canvas.redraw()
        self.update_single_layer_plots()
        self.update_single_math_panel()

    def build_single_layer_tab(self):
        main_paned = ttk.PanedWindow(self.tab_single, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        left_outer = ttk.Frame(main_paned)
        right_frame = ttk.Frame(main_paned)
        main_paned.add(left_outer, weight=3)
        main_paned.add(right_frame, weight=2)

        left_paned = ttk.PanedWindow(left_outer, orient=tk.VERTICAL)
        left_paned.pack(fill=tk.BOTH, expand=True)

        controls_outer = ttk.Frame(left_paned)
        viz_frame = ttk.LabelFrame(left_paned, text=" Geometric NN Showcase ", padding=4)
        plot_frame = ttk.LabelFrame(left_paned, text=" Convergence Plot ", padding=4)
        left_paned.add(controls_outer, weight=1)
        left_paned.add(viz_frame, weight=3)
        left_paned.add(plot_frame, weight=2)

        controls_canvas = tk.Canvas(controls_outer, highlightthickness=0, height=180)
        controls_scroll = ttk.Scrollbar(controls_outer, orient=tk.VERTICAL, command=controls_canvas.yview)
        controls_frame = ttk.LabelFrame(controls_canvas, text=" Hyperparameters & Dataset ", padding=8)
        controls_window = controls_canvas.create_window((0, 0), window=controls_frame, anchor="nw")
        controls_canvas.configure(yscrollcommand=controls_scroll.set)
        controls_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        controls_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        def _sync_controls_scroll(event):
            controls_canvas.configure(scrollregion=controls_canvas.bbox("all"))
            controls_canvas.itemconfig(controls_window, width=event.width)

        controls_frame.bind("<Configure>", lambda e: controls_canvas.configure(scrollregion=controls_canvas.bbox("all")))
        controls_canvas.bind("<Configure>", _sync_controls_scroll)

        row = 0
        ttk.Label(controls_frame, text="Weight (w):").grid(row=row, column=0, sticky=tk.W, padx=4, pady=3)
        self.single_w_entry = ttk.Entry(controls_frame, width=10)
        self.single_w_entry.insert(0, str(self.single_w))
        self.single_w_entry.grid(row=row, column=1, padx=4, pady=3)

        ttk.Label(controls_frame, text="Bias (b):").grid(row=row, column=2, sticky=tk.W, padx=4, pady=3)
        self.single_b_entry = ttk.Entry(controls_frame, width=10)
        self.single_b_entry.insert(0, str(self.single_b))
        self.single_b_entry.grid(row=row, column=3, padx=4, pady=3)

        ttk.Label(controls_frame, text="Learning Rate:").grid(row=row, column=4, sticky=tk.W, padx=4, pady=3)
        self.single_lr_entry = ttk.Entry(controls_frame, width=10)
        self.single_lr_entry.insert(0, str(self.single_lr))
        self.single_lr_entry.grid(row=row, column=5, padx=4, pady=3)

        row += 1
        ttk.Label(controls_frame, text="Activation:").grid(row=row, column=0, sticky=tk.W, padx=4, pady=3)
        self.single_act_var = tk.StringVar(value="sigmoid")
        self.single_act_combo = ttk.Combobox(
            controls_frame, textvariable=self.single_act_var,
            values=list(ACTIVATIONS.keys()), state="readonly", width=14,
        )
        self.single_act_combo.grid(row=row, column=1, padx=4, pady=3)

        ttk.Label(controls_frame, text="Dataset:").grid(row=row, column=2, sticky=tk.W, padx=4, pady=3)
        self.single_dataset_var = tk.StringVar(value="Toy Dataset [0.1, 0.2, 0.3]")
        self.single_dataset_combo = ttk.Combobox(
            controls_frame, textvariable=self.single_dataset_var,
            values=["Toy Dataset [0.1, 0.2, 0.3]", "Hours of Study Dataset", "Custom CSV"],
            state="readonly", width=22,
        )
        self.single_dataset_combo.grid(row=row, column=3, columnspan=2, sticky=tk.W, padx=4, pady=3)
        self.single_dataset_combo.bind("<<ComboboxSelected>>", self.on_single_dataset_change)

        ttk.Button(controls_frame, text="Load CSV…", command=self.load_single_csv).grid(row=row, column=5, padx=4, pady=3)

        row += 1
        ttk.Label(controls_frame, text="Train Epochs:").grid(row=row, column=0, sticky=tk.W, padx=4, pady=3)
        self.single_epochs_entry = ttk.Entry(controls_frame, width=10)
        self.single_epochs_entry.insert(0, "100")
        self.single_epochs_entry.grid(row=row, column=1, padx=4, pady=3)

        btn_frame = ttk.Frame(controls_frame)
        btn_frame.grid(row=row, column=2, columnspan=4, sticky=tk.E, pady=3)
        ttk.Button(btn_frame, text="Initialize / Reset", command=self.reset_single_layer).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="Train 1 Epoch", command=self.train_single_one_step).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="Train N Epochs", command=self.train_single_custom_epochs).pack(side=tk.LEFT, padx=3)

        self.single_zoom_canvas = ZoomableCanvasFrame(viz_frame, self.draw_single_network)
        self.single_zoom_canvas.pack(fill=tk.BOTH, expand=True)

        self.single_fig, self.single_ax = plt.subplots(figsize=(6, 2.4))
        self.single_fig.patch.set_facecolor("#ffffff")
        self.single_ax.set_facecolor("#fcfcfc")
        self.single_canvas_plot = FigureCanvasTkAgg(self.single_fig, master=plot_frame)
        self.single_canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.single_canvas_plot, plot_frame).update()

        math_header = ttk.Frame(right_frame)
        math_header.pack(fill=tk.X, padx=4, pady=4)
        ttk.Label(math_header, text="Math Calculation Panel", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(math_header, text="Focus Point:").pack(side=tk.LEFT, padx=(16, 4))
        self.single_sample_combo = ttk.Combobox(math_header, state="readonly", width=18)
        self.single_sample_combo.pack(side=tk.LEFT, padx=4)
        self.single_sample_combo.bind("<<ComboboxSelected>>", self.on_single_sample_changed)

        self.single_math_panel = ZoomableTextPanel(right_frame)
        self.single_math_panel.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.populate_single_sample_combobox()
        self.reset_single_layer()

    def load_single_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            X, y = load_csv_dataset(path)
            if X.shape[1] != 1:
                messagebox.showwarning(
                    "CSV Note",
                    f"Using first feature column only (found {X.shape[1]} features). "
                    "For multi-feature data use the Universal MLP tab.",
                )
            self.single_x = X[:, 0]
            self.single_y = y
            self.single_csv_path = path
            self.single_dataset_name = f"CSV: {path.split('/')[-1].split(chr(92))[-1]}"
            self.single_dataset_var.set("Custom CSV")
            self.populate_single_sample_combobox()
            self.reset_single_layer()
        except Exception as exc:
            messagebox.showerror("CSV Error", str(exc))

    def on_single_dataset_change(self, event=None):
        val = self.single_dataset_var.get()
        if "Toy" in val:
            self.single_x = self.single_x_toy.copy()
            self.single_y = self.single_y_toy.copy()
            self.single_dataset_name = "3-Point Toy Dataset"
        elif "Study" in val:
            self.single_x = self.single_x_study.copy()
            self.single_y = self.single_y_study.copy()
            self.single_dataset_name = "Hours of Study Dataset"
        elif self.single_csv_path and val == "Custom CSV":
            try:
                X, y = load_csv_dataset(self.single_csv_path)
                self.single_x = X[:, 0]
                self.single_y = y
            except Exception as exc:
                messagebox.showerror("CSV Error", str(exc))
                return
        self.populate_single_sample_combobox()
        self.reset_single_layer()

    def populate_single_sample_combobox(self):
        values = [f"Point {i + 1}: X={self.single_x[i]:.3g}, Y={int(self.single_y[i])}" for i in range(len(self.single_x))]
        self.single_sample_combo["values"] = values
        if values:
            self.single_sample_combo.current(0)
            self.single_selected_idx = 0

    def on_single_sample_changed(self, event=None):
        self.single_selected_idx = self.single_sample_combo.current()
        self.single_zoom_canvas.redraw()
        self.update_single_math_panel()

    def train_single_one_step(self):
        self._train_single_steps(1)

    def train_single_custom_epochs(self):
        try:
            n = int(self.single_epochs_entry.get())
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Enter a positive integer for epochs.")
            return
        self._train_single_steps(n)

    def _train_single_steps(self, n):
        for _ in range(n):
            z = self.single_w * self.single_x + self.single_b
            a = self._single_activate(z)
            if self.single_activation == "step":
                dw, db = 0.0, 0.0
            else:
                da_dz = self._single_activate_deriv(z, a)
                dloss_da = (a - self.single_y) / np.clip(a * (1 - a), 1e-15, None)
                grad = dloss_da * da_dz
                dw = np.mean(grad * self.single_x)
                db = np.mean(grad)
            self.single_w -= self.single_lr * dw
            self.single_b -= self.single_lr * db
            self.single_epochs += 1
            self.single_history_w.append(self.single_w)
            self.single_history_b.append(self.single_b)
            self.single_history_loss.append(self.calc_single_loss(self.single_w, self.single_b))

        self.single_w_entry.delete(0, tk.END)
        self.single_w_entry.insert(0, f"{self.single_w:.4f}")
        self.single_b_entry.delete(0, tk.END)
        self.single_b_entry.insert(0, f"{self.single_b:.4f}")
        self.single_zoom_canvas.redraw()
        self.update_single_layer_plots()
        self.update_single_math_panel()

    def update_single_layer_plots(self):
        self.single_ax.clear()
        if self.single_history_loss:
            self.single_ax.plot(
                np.arange(len(self.single_history_loss)), self.single_history_loss,
                color="#ff6347", linewidth=2.2, label="BCE Loss",
            )
        self.single_ax.set_title(f"Loss Over Epochs (Epoch {self.single_epochs})", fontsize=FONT_BASE, fontweight="bold")
        self.single_ax.set_xlabel("Epoch", fontsize=FONT_BASE - 1)
        self.single_ax.set_ylabel("Loss", fontsize=FONT_BASE - 1)
        self.single_ax.grid(True, linestyle="--", alpha=0.6)
        self.single_ax.legend(loc="upper right", fontsize=FONT_BASE - 1)
        self.single_fig.tight_layout()
        self.single_canvas_plot.draw()

    def draw_single_network(self, canvas, zoom=1.0):
        canvas.delete("all")
        cw = max(int(canvas.winfo_width() * zoom), 400)
        ch = max(int(canvas.winfo_height() * zoom), 220)
        canvas.configure(scrollregion=(0, 0, cw, ch))
        fs = max(int(FONT_CANVAS_BASE * zoom), 8)
        fs_sm = max(fs - 2, 7)

        idx = self.single_selected_idx
        x_val = self.single_x[idx]
        y_val = self.single_y[idx]
        z_val = self.single_w * x_val + self.single_b
        a_val = float(self._single_activate(np.array([z_val]))[0])

        input_pos = (cw * 0.15, ch * 0.5)
        bias_pos = (cw * 0.35, ch * 0.2)
        sum_pos = (cw * 0.55, ch * 0.5)
        out_pos = (cw * 0.82, ch * 0.5)
        r = 28 * zoom

        self._draw_arrow(canvas, input_pos, sum_pos, r, f"w={self.single_w:.3f}", fs_sm, zoom)
        self._draw_arrow(canvas, bias_pos, sum_pos, r * 0.8, f"b={self.single_b:.3f}", fs_sm, zoom, dy=-12 * zoom)
        self._draw_arrow(canvas, sum_pos, out_pos, r, "", fs_sm, zoom)

        act_label = ACTIVATIONS[self.single_activation]["label"]
        self._draw_node(canvas, input_pos, r, "Input X", f"{x_val:.2f}", "#e1f5fe", "#0288d1", fs, fs_sm)
        self._draw_node(canvas, bias_pos, r * 0.75, "Bias", "1", "#fff3e0", "#f57c00", fs, fs_sm)
        self._draw_node(canvas, sum_pos, r * 1.1, f"Σ + {act_label}", f"z={z_val:.2f}\na={a_val:.3f}", "#e8f5e9", "#388e3c", fs, fs_sm)
        self._draw_node(canvas, out_pos, r, "Output", f"{a_val:.3f}\n(Y={int(y_val)})", "#fbe9e7", "#d84315", fs, fs_sm)

    def _draw_node(self, canvas, pos, r, title, subtitle, fill, outline, fs, fs_sm):
        x, y = pos
        canvas.create_oval(x - r, y - r, x + r, y + r, fill=fill, outline=outline, width=2)
        canvas.create_text(x, y - r * 0.25, text=title, font=(FONT_FAMILY, fs, "bold"), fill=outline)
        canvas.create_text(x, y + r * 0.2, text=subtitle, font=(FONT_FAMILY, fs_sm), fill=outline)

    def _draw_arrow(self, canvas, p1, p2, r, label, fs, zoom, dy=0):
        x1, y1 = p1
        x2, y2 = p2
        angle = np.arctan2(y2 - y1, x2 - x1)
        sx = x1 + r * np.cos(angle)
        sy = y1 + r * np.sin(angle)
        ex = x2 - r * np.cos(angle)
        ey = y2 - r * np.sin(angle)
        canvas.create_line(sx, sy, ex, ey, arrow=tk.LAST, fill="#78909c", width=max(1.2, 1.5 * zoom))
        if label:
            canvas.create_text((sx + ex) / 2, (sy + ey) / 2 + dy, text=label, font=(FONT_FAMILY, fs, "bold"), fill="#37474f")

    def update_single_math_panel(self):
        def writer(text):
            w, b, lr = self.single_w, self.single_b, self.single_lr
            idx = self.single_selected_idx
            x_val = self.single_x[idx]
            y_val = self.single_y[idx]
            z_val = w * x_val + b
            a_val = float(self._single_activate(np.array([z_val]))[0])
            act_info = ACTIVATIONS[self.single_activation]

            z_all = w * self.single_x + b
            a_all = self._single_activate(z_all)
            if self.single_activation != "step":
                da_dz = self._single_activate_deriv(z_all, a_all)
                grad = (a_all - self.single_y) * da_dz / np.clip(a_all * (1 - a_all), 1e-15, None) * (a_all * (1 - a_all))
                dw_all = np.mean((a_all - self.single_y) * self._single_activate_deriv(z_all, a_all))
                db_all = np.mean((a_all - self.single_y) * self._single_activate_deriv(z_all, a_all))
            else:
                dw_all, db_all = 0.0, 0.0

            text.insert(tk.END, "=== SINGLE-LAYER PERCEPTRON ===\n", "header")
            text.insert(tk.END, f"Dataset: {self.single_dataset_name}\n", "sub")
            text.insert(tk.END, f"Epoch: {self.single_epochs} | LR: {lr} | Activation: {act_info['label']}\n\n", "sub")

            text.insert(tk.END, "1. FORWARD PASS (selected point)\n", "header")
            text.insert(tk.END, f"x={x_val:.4f}, w={w:.4f}, b={b:.4f}, y={int(y_val)}\n", "val")
            text.insert(tk.END, f"z = w*x + b = {z_val:.4f}\n", "calc")
            text.insert(tk.END, f"{act_info['latex']}\n", "eq")
            text.insert(tk.END, f"a = {a_val:.5f}\n\n", "calc")

            text.insert(tk.END, "2. GRADIENTS (batch average)\n", "header")
            text.insert(tk.END, f"dL/dw_avg = {dw_all:.5f}\n", "calc")
            text.insert(tk.END, f"dL/db_avg = {db_all:.5f}\n\n", "calc")

            text.insert(tk.END, "3. UPDATE\n", "header")
            text.insert(tk.END, f"w_new = {w:.4f} - {lr}*{dw_all:.5f} = {w - lr * dw_all:.5f}\n", "calc")
            text.insert(tk.END, f"b_new = {b:.4f} - {lr}*{db_all:.5f} = {b - lr * db_all:.5f}\n", "calc")

        self.single_math_panel.set_content(writer)

    # =========================================================================
    # UNIVERSAL MLP
    # =========================================================================
    def init_universal_variables(self):
        self.uni_layer_sizes = [2, 2, 3]
        self.uni_hidden_act = "relu"
        self.uni_output_act = "softmax"
        self.uni_lr = 0.1
        self.uni_network = FlexibleNetwork(self.uni_layer_sizes, self.uni_hidden_act, self.uni_output_act)
        self.uni_X = np.array([[1.0, 2.0]])
        self.uni_y = np.array([0.0])
        self.uni_dataset_name = "Built-in Demo (1 sample)"
        self.uni_csv_path = None
        self.uni_epochs = 0
        self.uni_history_loss = []
        self.uni_sample_idx = 0
        self.uni_weight_entries = []

    def build_universal_tab(self):
        main_paned = ttk.PanedWindow(self.tab_universal, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        left_outer = ttk.Frame(main_paned)
        right_frame = ttk.Frame(main_paned)
        main_paned.add(left_outer, weight=3)
        main_paned.add(right_frame, weight=2)

        left_paned = ttk.PanedWindow(left_outer, orient=tk.VERTICAL)
        left_paned.pack(fill=tk.BOTH, expand=True)

        controls_outer = ttk.Frame(left_paned)
        viz_frame = ttk.LabelFrame(left_paned, text=" Geometric NN Showcase ", padding=4)
        plot_frame = ttk.LabelFrame(left_paned, text=" Convergence Plot ", padding=4)
        left_paned.add(controls_outer, weight=2)
        left_paned.add(viz_frame, weight=3)
        left_paned.add(plot_frame, weight=2)

        controls_canvas = tk.Canvas(controls_outer, highlightthickness=0, height=260)
        controls_scroll = ttk.Scrollbar(controls_outer, orient=tk.VERTICAL, command=controls_canvas.yview)
        self.uni_controls_frame = ttk.LabelFrame(controls_canvas, text=" Architecture & Training Controls ", padding=8)
        controls_window = controls_canvas.create_window((0, 0), window=self.uni_controls_frame, anchor="nw")
        controls_canvas.configure(yscrollcommand=controls_scroll.set)
        controls_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        controls_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.uni_controls_frame.bind("<Configure>", lambda e: controls_canvas.configure(scrollregion=controls_canvas.bbox("all")))
        controls_canvas.bind("<Configure>", lambda e: controls_canvas.itemconfig(controls_window, width=e.width))

        cf = self.uni_controls_frame
        ttk.Label(cf, text="Layer sizes (comma-separated):").grid(row=0, column=0, sticky=tk.W, padx=4, pady=3)
        self.uni_arch_entry = ttk.Entry(cf, width=28)
        self.uni_arch_entry.insert(0, "2,2,3")
        self.uni_arch_entry.grid(row=0, column=1, columnspan=2, sticky=tk.W, padx=4, pady=3)
        ttk.Label(cf, text="e.g. 3,8,6,2 = 3 inputs, 2 hidden layers, 2 outputs").grid(row=0, column=3, columnspan=2, sticky=tk.W, padx=4)

        ttk.Label(cf, text="Hidden activation:").grid(row=1, column=0, sticky=tk.W, padx=4, pady=3)
        self.uni_hidden_act_var = tk.StringVar(value="relu")
        ttk.Combobox(cf, textvariable=self.uni_hidden_act_var, values=[k for k in ACTIVATIONS if k != "step"], state="readonly", width=14).grid(row=1, column=1, padx=4, pady=3)

        ttk.Label(cf, text="Output activation:").grid(row=1, column=2, sticky=tk.W, padx=4, pady=3)
        self.uni_output_act_var = tk.StringVar(value="softmax")
        ttk.Combobox(cf, textvariable=self.uni_output_act_var, values=list(OUTPUT_ACTIVATIONS.keys()), state="readonly", width=18).grid(row=1, column=3, padx=4, pady=3)

        ttk.Label(cf, text="Learning rate:").grid(row=2, column=0, sticky=tk.W, padx=4, pady=3)
        self.uni_lr_entry = ttk.Entry(cf, width=10)
        self.uni_lr_entry.insert(0, str(self.uni_lr))
        self.uni_lr_entry.grid(row=2, column=1, padx=4, pady=3)

        ttk.Label(cf, text="Train epochs:").grid(row=2, column=2, sticky=tk.W, padx=4, pady=3)
        self.uni_epochs_entry = ttk.Entry(cf, width=10)
        self.uni_epochs_entry.insert(0, "100")
        self.uni_epochs_entry.grid(row=2, column=3, padx=4, pady=3)

        ttk.Button(cf, text="Load CSV…", command=self.load_universal_csv).grid(row=2, column=4, padx=4, pady=3)

        btn_row = ttk.Frame(cf)
        btn_row.grid(row=3, column=0, columnspan=5, sticky=tk.E, pady=4)
        ttk.Button(btn_row, text="Apply Architecture", command=self.apply_universal_architecture).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Random Init", command=self.random_init_universal).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Initialize / Reset", command=self.reset_universal).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Train 1 Epoch", command=self.train_universal_one).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Train N Epochs", command=self.train_universal_custom).pack(side=tk.LEFT, padx=3)

        self.uni_weights_frame = ttk.LabelFrame(cf, text=" Weight & Bias Overrides (optional) ", padding=4)
        self.uni_weights_frame.grid(row=4, column=0, columnspan=5, sticky=tk.EW, padx=4, pady=4)

        self.uni_zoom_canvas = ZoomableCanvasFrame(viz_frame, self.draw_universal_network)
        self.uni_zoom_canvas.pack(fill=tk.BOTH, expand=True)

        self.uni_fig, self.uni_ax = plt.subplots(figsize=(6, 2.4))
        self.uni_fig.patch.set_facecolor("#ffffff")
        self.uni_ax.set_facecolor("#fcfcfc")
        self.uni_canvas_plot = FigureCanvasTkAgg(self.uni_fig, master=plot_frame)
        self.uni_canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.uni_canvas_plot, plot_frame).update()

        math_header = ttk.Frame(right_frame)
        math_header.pack(fill=tk.X, padx=4, pady=4)
        ttk.Label(math_header, text="Math Calculation Panel", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(math_header, text="Sample:").pack(side=tk.LEFT, padx=(16, 4))
        self.uni_sample_combo = ttk.Combobox(math_header, state="readonly", width=22)
        self.uni_sample_combo.pack(side=tk.LEFT, padx=4)
        self.uni_sample_combo.bind("<<ComboboxSelected>>", self.on_universal_sample_changed)

        self.uni_math_panel = ZoomableTextPanel(right_frame)
        self.uni_math_panel.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.apply_universal_architecture()

    def _rebuild_weight_entries(self):
        for w in self.uni_weights_frame.winfo_children():
            w.destroy()
        self.uni_weight_entries = []
        row = 0
        for li, (W, b) in enumerate(zip(self.uni_network.weights, self.uni_network.biases)):
            ttk.Label(self.uni_weights_frame, text=f"Layer {li}->{li+1} W:").grid(row=row, column=0, sticky=tk.W, padx=2, pady=1)
            w_entry = ttk.Entry(self.uni_weights_frame, width=36)
            w_entry.insert(0, np.array2string(W, precision=3, separator=",", suppress_small=True).replace("\n", " "))
            w_entry.grid(row=row, column=1, padx=2, pady=1)
            ttk.Label(self.uni_weights_frame, text="b:").grid(row=row, column=2, padx=2)
            b_entry = ttk.Entry(self.uni_weights_frame, width=18)
            b_entry.insert(0, np.array2string(b, precision=3, separator=",", suppress_small=True).replace("\n", " "))
            b_entry.grid(row=row, column=3, padx=2, pady=1)
            self.uni_weight_entries.append((w_entry, b_entry, W.shape, b.shape))
            row += 1

    def apply_universal_architecture(self):
        try:
            sizes = parse_layer_sizes(self.uni_arch_entry.get())
            hidden_act = self.uni_hidden_act_var.get()
            output_act = self.uni_output_act_var.get()
            if hidden_act not in ACTIVATIONS:
                raise ValueError("Invalid hidden activation.")
            if output_act not in OUTPUT_ACTIVATIONS:
                raise ValueError("Invalid output activation.")
        except Exception as exc:
            messagebox.showerror("Architecture Error", str(exc))
            return

        self.uni_layer_sizes = sizes
        self.uni_hidden_act = hidden_act
        self.uni_output_act = output_act
        self.uni_network = FlexibleNetwork(sizes, hidden_act, output_act)

        if self.uni_X.shape[1] != sizes[0]:
            self.uni_X = np.random.default_rng(0).random((5, sizes[0]))
            if output_act == "softmax":
                self.uni_y = np.array([i % sizes[-1] for i in range(5)], dtype=float)
            elif output_act == "sigmoid":
                self.uni_y = np.array([0, 1, 0, 1, 1], dtype=float)[:5]
            else:
                self.uni_y = np.linspace(0, 1, 5)
            self.uni_dataset_name = f"Auto-generated ({len(self.uni_X)} samples)"

        self._rebuild_weight_entries()
        self.populate_universal_sample_combo()
        self.reset_universal()

    def random_init_universal(self):
        self.uni_network.randomize()
        self._sync_entries_from_network()
        self.reset_universal()

    def _parse_matrix_entry(self, text, shape):
        cleaned = text.replace("[", "").replace("]", "").replace(";", ",")
        vals = [float(v.strip()) for v in cleaned.split(",") if v.strip()]
        arr = np.array(vals, dtype=float).reshape(shape)
        return arr

    def _read_weights_from_entries(self):
        for i, (w_e, b_e, w_shape, b_shape) in enumerate(self.uni_weight_entries):
            self.uni_network.weights[i] = self._parse_matrix_entry(w_e.get(), w_shape)
            self.uni_network.biases[i] = self._parse_matrix_entry(b_e.get(), b_shape)

    def _sync_entries_from_network(self):
        for i, (w_e, b_e, _, _) in enumerate(self.uni_weight_entries):
            W, b = self.uni_network.weights[i], self.uni_network.biases[i]
            w_e.delete(0, tk.END)
            w_e.insert(0, np.array2string(W, precision=4, separator=",", suppress_small=True).replace("\n", " "))
            b_e.delete(0, tk.END)
            b_e.insert(0, np.array2string(b, precision=4, separator=",", suppress_small=True).replace("\n", " "))

    def reset_universal(self):
        try:
            self.uni_lr = float(self.uni_lr_entry.get())
            self._read_weights_from_entries()
        except ValueError:
            messagebox.showerror("Error", "Invalid learning rate or weight/bias values.")
            return

        self.uni_epochs = 0
        self.uni_history_loss.clear()
        self.uni_history_loss.append(self.uni_network.loss_batch(self.uni_X, self.uni_y))
        self.uni_zoom_canvas.redraw()
        self.update_universal_plots()
        self.update_universal_math_panel()

    def load_universal_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            X, y = load_csv_dataset(path)
            self.uni_X = X
            self.uni_y = y
            self.uni_csv_path = path
            self.uni_dataset_name = f"CSV: {path.split('/')[-1].split(chr(92))[-1]}"
            n_in = X.shape[1]
            n_out = len(np.unique(y))
            if self.uni_output_act == "sigmoid":
                n_out = 1
            elif self.uni_output_act == "linear":
                n_out = 1
            hidden = self.uni_layer_sizes[1:-1] if len(self.uni_layer_sizes) > 2 else [max(4, n_in)]
            self.uni_layer_sizes = [n_in] + list(hidden) + [n_out]
            self.uni_arch_entry.delete(0, tk.END)
            self.uni_arch_entry.insert(0, ",".join(str(s) for s in self.uni_layer_sizes))
            self.apply_universal_architecture()
        except Exception as exc:
            messagebox.showerror("CSV Error", str(exc))

    def populate_universal_sample_combo(self):
        values = []
        for i in range(len(self.uni_X)):
            x_str = ", ".join(f"{v:.2g}" for v in self.uni_X[i])
            values.append(f"Sample {i + 1}: X=[{x_str}], y={self.uni_y[i]:.0f}")
        self.uni_sample_combo["values"] = values
        if values:
            self.uni_sample_combo.current(0)
            self.uni_sample_idx = 0

    def on_universal_sample_changed(self, event=None):
        self.uni_sample_idx = self.uni_sample_combo.current()
        self.uni_zoom_canvas.redraw()
        self.update_universal_math_panel()

    def train_universal_one(self):
        self._train_universal_steps(1)

    def train_universal_custom(self):
        try:
            n = int(self.uni_epochs_entry.get())
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Enter a positive integer for epochs.")
            return
        self._train_universal_steps(n)

    def _train_universal_steps(self, n):
        try:
            self.uni_lr = float(self.uni_lr_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Invalid learning rate.")
            return
        for _ in range(n):
            loss = self.uni_network.train_batch(self.uni_X, self.uni_y, self.uni_lr)
            self.uni_epochs += 1
            self.uni_history_loss.append(loss)
        self._sync_entries_from_network()
        self.uni_zoom_canvas.redraw()
        self.update_universal_plots()
        self.update_universal_math_panel()

    def update_universal_plots(self):
        self.uni_ax.clear()
        if self.uni_history_loss:
            self.uni_ax.plot(np.arange(len(self.uni_history_loss)), self.uni_history_loss, color="#1b5e20", linewidth=2.2, label="Loss")
        self.uni_ax.set_title(f"MLP Loss (Epoch {self.uni_epochs})", fontsize=FONT_BASE, fontweight="bold")
        self.uni_ax.set_xlabel("Epoch", fontsize=FONT_BASE - 1)
        self.uni_ax.set_ylabel("Loss", fontsize=FONT_BASE - 1)
        self.uni_ax.grid(True, linestyle="--", alpha=0.6)
        self.uni_ax.legend(loc="upper right", fontsize=FONT_BASE - 1)
        self.uni_fig.tight_layout()
        self.uni_canvas_plot.draw()

    def draw_universal_network(self, canvas, zoom=1.0):
        canvas.delete("all")
        cw = max(int(canvas.winfo_width() * zoom), 500)
        ch = max(int(canvas.winfo_height() * zoom), 260)
        canvas.configure(scrollregion=(0, 0, cw, ch))
        fs = max(int(FONT_CANVAS_BASE * zoom), 7)
        fs_sm = max(fs - 2, 6)

        sizes = self.uni_network.layer_sizes
        n_layers = len(sizes)
        max_nodes = max(sizes)
        margin_x, margin_y = 50 * zoom, 30 * zoom
        x_step = (cw - 2 * margin_x) / max(n_layers - 1, 1)

        idx = min(self.uni_sample_idx, len(self.uni_X) - 1)
        x_sample = self.uni_X[idx]
        self.uni_network.forward_single(x_sample)
        acts = self.uni_network._cache["acts"]
        positions = []

        for layer_i, count in enumerate(sizes):
            x = margin_x + layer_i * x_step
            y_step = (ch - 2 * margin_y) / max(count, 1)
            layer_pos = []
            for node_j in range(count):
                y = margin_y + (node_j + 0.5) * y_step
                layer_pos.append((x, y))
                label = f"L{layer_i}N{node_j}"
                if layer_i == 0:
                    val = f"x={x_sample[node_j]:.2g}" if node_j < len(x_sample) else ""
                    color = ("#e1f5fe", "#0288d1")
                elif layer_i == n_layers - 1:
                    val = f"a={acts[layer_i][node_j]:.3g}"
                    color = ("#fff3e0", "#f57c00")
                else:
                    val = f"a={acts[layer_i][node_j]:.3g}"
                    color = ("#e8f5e9", "#388e3c")
                self._draw_node(canvas, (x, y), 22 * zoom, label, val, color[0], color[1], fs, fs_sm)
            positions.append(layer_pos)

        for layer_i in range(len(self.uni_network.weights)):
            W = self.uni_network.weights[layer_i]
            for j in range(W.shape[0]):
                for k in range(W.shape[1]):
                    if abs(W[j, k]) < 1e-6 and sizes[layer_i] * sizes[layer_i + 1] > 24:
                        continue
                    p1, p2 = positions[layer_i][j], positions[layer_i + 1][k]
                    self._draw_arrow(canvas, p1, p2, 22 * zoom, f"{W[j, k]:.2g}", fs_sm, zoom)

        act_h = ACTIVATIONS[self.uni_hidden_act]["label"]
        act_o = OUTPUT_ACTIVATIONS[self.uni_output_act]["label"]
        canvas.create_text(
            cw / 2, 12 * zoom,
            text=f"Architecture: {'→'.join(str(s) for s in sizes)} | Hidden: {act_h} | Output: {act_o}",
            font=(FONT_FAMILY, fs, "bold"), fill="#37474f",
        )

    def update_universal_math_panel(self):
        def writer(text):
            idx = min(self.uni_sample_idx, len(self.uni_X) - 1)
            x = self.uni_X[idx]
            y = self.uni_y[idx]
            out = self.uni_network.forward_single(x)
            nets = self.uni_network._cache["nets"]
            acts = self.uni_network._cache["acts"]
            loss = self.uni_network.loss_single(x, y)
            _, _, deltas = self.uni_network.backward_single(x, y)

            text.insert(tk.END, "=== UNIVERSAL MLP — STEP-BY-STEP ===\n", "header")
            text.insert(tk.END, f"Dataset: {self.uni_dataset_name}\n", "sub")
            text.insert(tk.END, f"Architecture: {' → '.join(str(s) for s in self.uni_network.layer_sizes)}\n", "sub")
            text.insert(tk.END, f"Hidden: {ACTIVATIONS[self.uni_hidden_act]['label']} | Output: {OUTPUT_ACTIVATIONS[self.uni_output_act]['label']}\n", "sub")
            text.insert(tk.END, f"Epoch: {self.uni_epochs} | LR: {self.uni_lr}\n\n", "sub")

            text.insert(tk.END, "1. FORWARD PASS\n", "header")
            text.insert(tk.END, f"Input x = {np.array2string(x, precision=4, separator=', ')}\n", "val")
            text.insert(tk.END, f"Target y = {y}\n\n", "val")

            for i, (net, act) in enumerate(zip(nets, acts[1:])):
                is_out = i == len(nets) - 1
                act_name = self.uni_output_act if is_out else self.uni_hidden_act
                label = "Output" if is_out else f"Hidden layer {i + 1}"
                text.insert(tk.END, f"{label} (pre-activation z):\n", "sub")
                text.insert(tk.END, f"  z = {np.array2string(net, precision=4, separator=', ')}\n", "calc")
                text.insert(tk.END, f"  activation: {act_name}\n", "eq")
                text.insert(tk.END, f"  a = {np.array2string(act, precision=4, separator=', ')}\n\n", "calc")

            text.insert(tk.END, f"Loss = {loss:.6f}\n\n", "val")

            text.insert(tk.END, "2. BACKPROPAGATION (output deltas)\n", "header")
            for i, d in enumerate(deltas):
                text.insert(tk.END, f"  δ layer {i + 1} = {np.array2string(d, precision=4, separator=', ')}\n", "calc")

            text.insert(tk.END, "\n3. WEIGHT SNAPSHOT\n", "header")
            for i, (W, b) in enumerate(zip(self.uni_network.weights, self.uni_network.biases)):
                text.insert(tk.END, f"Layer {i}->{i+1} W:\n{np.array2string(W, precision=4, separator=', ')}\n", "calc")
                text.insert(tk.END, f"  b = {np.array2string(b, precision=4, separator=', ')}\n\n", "calc")

        self.uni_math_panel.set_content(writer)


if __name__ == "__main__":
    root = tk.Tk()
    app = NNVisualizerApp(root)
    root.mainloop()

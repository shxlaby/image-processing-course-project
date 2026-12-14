"""
gui.py - Tkinter interface. All maths lives in restoration.py.
"""
import csv
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from restoration import (load_gray, sample_image, make_blur, add_noise, butterworth_lp,
                         inverse_filter, wiener_filter, hist_equalize, noise_sweep,
                         mse, psnr, ssim, K_LIST)


BG, PANEL, BTN, FG, ACCENT = "#0b0b0b", "#171717", "#242424", "#e8e8e8", "#3b9cff"

NAMES = ["Original", "Degraded", "Inverse", "Inverse + Butterworth",
         "Wiener", "Hist. Equalization"]


class App:
    def __init__(self, root):
        self.root = root
        root.title("Image Restoration - Blur + Noise")
        root.geometry("1320x820")
        self.f = self.g = self.H = None
        self.randn = self.rand = None
        self.results, self.extra, self.metrics = {}, {}, {}

        # parameters
        self.blur_type = tk.StringVar(value="Gaussian")
        self.ksize = tk.DoubleVar(value=15)
        self.bsigma = tk.DoubleVar(value=3)
        self.angle = tk.DoubleVar(value=30)
        self.noise_type = tk.StringVar(value="Gaussian")
        self.nsigma = tk.DoubleVar(value=0.01)
        self.spamt = tk.DoubleVar(value=0.02)
        self.d0 = tk.DoubleVar(value=40)
        self.order = tk.DoubleVar(value=2)
        self.K = tk.StringVar(value="0.01")
        self.live = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Load an image (or use the sample) to begin.")

        self.apply_theme()
        self.build_ui()
        self.update_visibility()
        self.draw()

    # ---------------- UI construction ----------------
    def apply_theme(self):
        r = self.root
        r.configure(bg=BG)
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL,
                     bordercolor="#333333", lightcolor=BG, darkcolor=BG, troughcolor=PANEL)
        st.configure("TLabelframe", background=BG, bordercolor="#333333")
        st.configure("TLabelframe.Label", background=BG, foreground=ACCENT)
        st.configure("TButton", background=BTN, foreground=FG, padding=4)
        st.map("TButton", background=[("active", "#3a3a3a"), ("pressed", ACCENT)])
        st.configure("TCheckbutton", background=BG, foreground=FG)
        st.map("TCheckbutton", background=[("active", BG)],
               indicatorcolor=[("selected", ACCENT), ("!selected", PANEL)])
        st.configure("TCombobox", fieldbackground=PANEL, background=BTN,
                     foreground=FG, arrowcolor=FG, selectbackground=PANEL, selectforeground=FG)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL)],
               foreground=[("readonly", FG)], background=[("active", "#3a3a3a")])
        st.configure("Horizontal.TScale", background=BG, troughcolor="#2a2a2a")
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=22)
        st.configure("Treeview.Heading", background=BTN, foreground=FG)
        st.map("Treeview", background=[("selected", ACCENT)])
        r.option_add("*TCombobox*Listbox.background", PANEL)
        r.option_add("*TCombobox*Listbox.foreground", FG)
        r.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    def update_visibility(self):
        """Show only the sliders that apply to the chosen blur / noise type."""
        b, n = self.blur_type.get(), self.noise_type.get()
        show = {"ksize": b != "None", "bsigma": b == "Gaussian", "angle": b == "Motion",
                "nsigma": n in ("Gaussian", "Both"), "spamt": n in ("Salt & Pepper", "Both")}
        for key, on in show.items():
            for w in self.rows[key]:
                w.grid() if on else w.grid_remove()

    def build_ui(self):
        self.rows = {}
        left = ttk.Frame(self.root, padding=6)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.root, padding=6)
        right.pack(side="right", fill="both", expand=True)

        # Step 1
        b = ttk.LabelFrame(left, text="Step 1 - Image", padding=5)
        b.pack(fill="x", pady=3)
        ttk.Button(b, text="Load Image...", command=self.load).pack(fill="x")
        ttk.Button(b, text="Use Sample Image", command=self.use_sample).pack(fill="x", pady=2)

        # Step 2
        b = ttk.LabelFrame(left, text="Step 2 - Degrade  g = h*f + n", padding=5)
        b.pack(fill="x", pady=3)
        b.columnconfigure(1, weight=1)
        ttk.Label(b, text="Blur").grid(row=0, column=0, sticky="w")
        cb = ttk.Combobox(b, textvariable=self.blur_type, state="readonly",
                          values=["Gaussian", "Motion", "None"])
        cb.grid(row=0, column=1, columnspan=2, sticky="ew")
        cb.bind("<<ComboboxSelected>>", self.on_param)
        self.slider(b, 1, "Kernel size", self.ksize, 3, 41, 2, "{:.0f}", key="ksize")
        self.slider(b, 2, "Gauss sigma", self.bsigma, 0.5, 10, 0.1, "{:.1f}", key="bsigma")
        self.slider(b, 3, "Motion angle", self.angle, 0, 180, 1, "{:.0f}", key="angle")
        ttk.Label(b, text="Noise").grid(row=4, column=0, sticky="w")
        cb = ttk.Combobox(b, textvariable=self.noise_type, state="readonly",
                          values=["Gaussian", "Salt & Pepper", "Both", "None"])
        cb.grid(row=4, column=1, columnspan=2, sticky="ew")
        cb.bind("<<ComboboxSelected>>", self.on_param)
        self.slider(b, 5, "Noise sigma", self.nsigma, 0, 0.1, 0.001, "{:.3f}", key="nsigma")
        self.slider(b, 6, "S&P amount", self.spamt, 0, 0.2, 0.005, "{:.3f}", key="spamt")
        ttk.Button(b, text="DEGRADE  (new noise)", command=lambda: self.degrade(True)
                   ).grid(row=7, column=0, columnspan=3, sticky="ew", pady=(4, 0))

        # Step 3-5
        b = ttk.LabelFrame(left, text="Steps 3-5 - Restore", padding=5)
        b.pack(fill="x", pady=3)
        b.columnconfigure(1, weight=1)
        ttk.Button(b, text="Inverse Filter", command=lambda: self.run("Inverse")
                   ).grid(row=0, column=0, columnspan=3, sticky="ew")
        self.slider(b, 1, "Butter D0", self.d0, 5, 150, 1, "{:.0f}")
        self.slider(b, 2, "Butter order n", self.order, 1, 6, 1, "{:.0f}")
        ttk.Button(b, text="Inverse + Butterworth",
                   command=lambda: self.run("Inverse + Butterworth")
                   ).grid(row=3, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        ttk.Label(b, text="Wiener K").grid(row=4, column=0, sticky="w")
        kc = ttk.Combobox(b, textvariable=self.K, values=["0.0001", "0.001", "0.01", "0.1"])
        kc.grid(row=4, column=1, columnspan=2, sticky="ew")
        kc.bind("<<ComboboxSelected>>", self.on_param)
        kc.bind("<Return>", self.on_param)
        ttk.Button(b, text="Wiener Filter", command=lambda: self.run("Wiener")
                   ).grid(row=5, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        ttk.Button(b, text="Find Best K (by PSNR)", command=self.best_k
                   ).grid(row=6, column=0, columnspan=3, sticky="ew")
        ttk.Button(b, text="Histogram Equalization",
                   command=lambda: self.run("Hist. Equalization")
                   ).grid(row=7, column=0, columnspan=3, sticky="ew", pady=(4, 0))

        # Step 6
        b = ttk.LabelFrame(left, text="Step 6 - Compare", padding=5)
        b.pack(fill="x", pady=3)
        ttk.Button(b, text="Run ALL Methods", command=self.run_all).pack(fill="x")
        ttk.Button(b, text="PSNR vs Noise Level Plot", command=self.sweep).pack(fill="x", pady=2)
        ttk.Button(b, text="Save Results...", command=self.save).pack(fill="x")
        ttk.Button(b, text="Reset", command=self.reset).pack(fill="x", pady=2)
        ttk.Checkbutton(left, text="Live update when sliders change",
                        variable=self.live).pack(anchor="w", pady=4)

        # right: figure + metrics table + status
        self.fig = Figure(figsize=(9, 6), dpi=100, facecolor=BG)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        cols = ("Method", "MSE", "PSNR (dB)", "SSIM")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=7)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=160 if c == "Method" else 100, anchor="center")
        self.tree.pack(fill="x", pady=4)
        ttk.Label(right, textvariable=self.status, foreground="#7fb8ff").pack(anchor="w")

    def slider(self, parent, row, text, var, lo, hi, res, fmt, key=None):
        lab = ttk.Label(parent, text=text)
        lab.grid(row=row, column=0, sticky="w")
        val = ttk.Label(parent, width=6, text=fmt.format(var.get()))
        val.grid(row=row, column=2)

        def cmd(x):
            val.config(text=fmt.format(round(float(x) / res) * res))

        s = ttk.Scale(parent, from_=lo, to=hi, variable=var, command=cmd)
        s.grid(row=row, column=1, sticky="ew", padx=4)
        s.bind("<ButtonRelease-1>", self.on_param)
        s.bind("<KeyRelease>", self.on_param)
        if key:
            self.rows[key] = (lab, s, val)

    # ---------------- parameters ----------------
    def params(self):
        k = int(round(self.ksize.get()))
        k += 1 if k % 2 == 0 else 0
        if self.f is not None:
            k = min(k, (min(self.f.shape) // 2) * 2 - 1)
        return dict(
            blur=self.blur_type.get(), k=k,
            bsigma=round(self.bsigma.get(), 1), angle=int(round(self.angle.get())),
            noise=self.noise_type.get(), nsigma=round(self.nsigma.get(), 3),
            spamt=round(self.spamt.get() / 0.005) * 0.005,
            d0=int(round(self.d0.get())), order=int(round(self.order.get())))

    def get_K(self):
        try:
            K = float(self.K.get())
            if K < 0:
                raise ValueError
            return K
        except ValueError:
            messagebox.showerror("Invalid K", "K must be a non-negative number, e.g. 0.01")
            return None

    # ---------------- actions ----------------
    def need_image(self):
        if self.f is None:
            messagebox.showinfo("No image", "Load an image first (Step 1).")
            return False
        return True

    def need_degraded(self):
        if self.g is None:
            messagebox.showinfo("Not degraded", "Press DEGRADE first (Step 2).")
            return False
        return True

    def load(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All", "*.*")])
        if path:
            try:
                self.set_image(load_gray(path), os.path.basename(path))
            except Exception as e:
                messagebox.showerror("Could not open image", str(e))

    def use_sample(self):
        self.set_image(sample_image(), "sample image")

    def set_image(self, f, name):
        self.f = f
        self.reset(keep_image=True)
        self.status.set(f"Loaded {name}  ({f.shape[1]}x{f.shape[0]}).  Now press DEGRADE.")

    def reset(self, keep_image=False):
        if not keep_image:
            self.f = None
        self.g = self.H = self.randn = self.rand = None
        self.results.clear(); self.extra.clear(); self.metrics.clear()
        self.draw()

    def new_noise_field(self):
        rng = np.random.default_rng()
        self.randn = rng.standard_normal(self.f.shape)
        self.rand = rng.random(self.f.shape)

    def degrade(self, new_noise=True):
        if not self.need_image():
            return
        if new_noise or self.randn is None:
            self.new_noise_field()
        p = self.params()
        self.H, blurred = make_blur(self.f, p['blur'], p['k'], p['bsigma'], p['angle'])
        self.g = add_noise(blurred, p["noise"], p["nsigma"], p["spamt"], self.randn, self.rand)
        self.status.set(f"Degraded: {p['blur']} blur + {p['noise']} noise (sigma={p['nsigma']}).")
        self.recompute_active()

    def compute(self, name):
        p = self.params()
        if name == "Inverse":
            out, ex = inverse_filter(self.g, self.H), ""
        elif name == "Inverse + Butterworth":
            B = butterworth_lp(self.g.shape, p["d0"], p["order"])
            out, ex = inverse_filter(self.g, self.H, butter=B), f"D0={p['d0']}, n={p['order']}"
        elif name == "Wiener":
            K = self.get_K()
            if K is None:
                return False
            out, ex = wiener_filter(self.g, self.H, K), f"K={K:g}"
        else:
            out, ex = hist_equalize(self.g), ""
        self.results[name], self.extra[name] = out, ex
        return True

    def run(self, name):
        if not self.need_degraded():
            return
        if self.compute(name):
            self.status.set(f"{name} done.")
            self.draw()

    def run_all(self):
        if not self.need_image():
            return
        if self.g is None:
            self.degrade(True)
        for n in NAMES[2:]:
            self.compute(n)
        self.status.set("All methods computed.")
        self.draw()

    def recompute_active(self):
        for n in list(self.results):
            self.compute(n)
        self.draw()

    def on_param(self, _evt=None):
        self.update_visibility()
        if self.live.get() and self.g is not None:
            self.degrade(new_noise=False)

    def best_k(self):
        if not self.need_degraded():
            return
        scores = {K: psnr(self.f, wiener_filter(self.g, self.H, K)) for K in K_LIST}
        best = max(scores, key=scores.get)
        self.K.set(f"{best:g}")
        self.compute("Wiener")
        self.draw()
        self.status.set("Best K = %g   |   " % best +
                        "  ".join(f"K={k:g}: {v:.1f} dB" for k, v in scores.items()))

    # ---------------- display ----------------
    def draw(self):
        imgs = {"Original": self.f, "Degraded": self.g, **self.results}
        self.fig.clear()
        self.metrics.clear()
        for i, name in enumerate(NAMES):
            ax = self.fig.add_subplot(2, 3, i + 1)
            img = imgs.get(name)
            ax.axis("off")
            if img is None:
                msg = "load an image" if name == "Original" else "not run yet"
                ax.text(0.5, 0.5, msg, ha="center", va="center", color="gray",
                        transform=ax.transAxes)
                ax.set_title(name, fontsize=10, color=FG)
                continue
            ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
            if name == "Original":
                ax.set_title("Original", fontsize=10, color=FG)
                continue
            m, p, s = mse(self.f, img), psnr(self.f, img), ssim(self.f, img)
            self.metrics[name] = (m, p, s)
            ex = self.extra.get(name, "")
            ax.set_title(f"{name} {('(' + ex + ')') if ex else ''}\nPSNR {p:.2f} dB  SSIM {s:.3f}",
                         fontsize=9, color=FG)
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()
        self.tree.delete(*self.tree.get_children())
        for name, (m, p, s) in self.metrics.items():
            self.tree.insert("", "end", values=(name, f"{m:.5f}", f"{p:.2f}", f"{s:.4f}"))

    # ---------------- PSNR vs noise sweep ----------------
    def sweep(self):
        if not self.need_image():
            return
        if self.randn is None:
            self.new_noise_field()
        p = self.params()
        H, blurred = make_blur(self.f, p["blur"], p["k"], p["bsigma"], p["angle"])
        sigmas = [0, 0.001, 0.003, 0.01, 0.02, 0.05]
        curves = noise_sweep(self.f, H, blurred, self.randn, sigmas, p["d0"], p["order"])

        win = tk.Toplevel(self.root)
        win.title("PSNR vs noise level")
        win.configure(bg=BG)
        fig = Figure(figsize=(7, 4.5), dpi=100, facecolor=BG)
        ax = fig.add_subplot(111)
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=FG)
        for sp in ax.spines.values():
            sp.set_color("#555555")
        xs = range(len(sigmas))
        for name, ys in curves.items():
            ax.plot(xs, ys, marker="o", label=name)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(s) for s in sigmas])
        ax.set_xlabel("Gaussian noise sigma", color=FG)
        ax.set_ylabel("PSNR (dB)", color=FG)
        ax.set_title(f"Restoration quality vs noise ({p['blur']} blur)", color=FG)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#555555", labelcolor=FG)
        fig.tight_layout()
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)

    # ---------------- save ----------------
    def save(self):
        if self.f is None:
            return self.need_image()
        d = filedialog.askdirectory(title="Choose a folder for the results")
        if not d:
            return
        imgs = {"Original": self.f, "Degraded": self.g, **self.results}
        for name, img in imgs.items():
            if img is not None:
                u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(u8).save(os.path.join(d, name.replace(" ", "_").replace(".", "") + ".png"))
        self.fig.savefig(os.path.join(d, "comparison.png"), dpi=150)
        with open(os.path.join(d, "metrics.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Method", "MSE", "PSNR_dB", "SSIM"])
            for n, (m, p, s) in self.metrics.items():
                w.writerow([n, m, p, s])
        self.status.set(f"Saved images, comparison.png and metrics.csv to {d}")

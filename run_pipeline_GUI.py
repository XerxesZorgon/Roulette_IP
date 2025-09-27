# GUI for testing the roulette wheel image processing pipeline.
from __future__ import annotations

import os
import sys
import argparse
import yaml
import shutil
import logging
from typing import Protocol, Dict, Any, List
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import trim_mean

# NEW: pure skimage + matplotlib for previews (no PIL/Pillow)
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from skimage import io, filters

# Optional: interactive fitter (pure skimage + matplotlib)
try:
    from interactive_fit_skimage import InteractiveFitter, save_overlays_and_json
except ImportError:
    InteractiveFitter = None
    save_overlays_and_json = None

# Correctly import from the roulette_pkg (as in your current project)
from roulette_pkg.io_ops import read_img, save_img
from roulette_pkg.preprocess import rgb_to_gray, image_blur, equalize_adapthist
from roulette_pkg.frst import fast_radial_symmetry_transform
from roulette_pkg.edges import sobel_gradients
from roulette_pkg.transforms import warp_polar
from roulette_pkg.rings import find_rings_from_polar_projection
from roulette_pkg.find import find_ellipses_from_polar_ridges
from roulette_pkg.effects import quantize_image
from roulette_pkg.viz import overlay_circles, overlay_ellipses

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError:
    tk = None

# --- Node and Plugin System ---

class Node(Protocol):
    """A protocol for a single step in the image processing pipeline."""
    name: str
    params: Dict[str, Any]
    def run(self, ctx: "Context", **kwargs) -> "Context": ...

@dataclass
class Context:
    """Holds the state and data passed between nodes in the pipeline."""
    image_path: str
    outdir: str
    data: Dict[str, Any] = field(default_factory=dict)

_REGISTRY: Dict[str, Node] = {}

def register_node(node: Node):
    """Registers a node in the global registry."""
    _REGISTRY[node.name] = node

def list_nodes() -> List[str]:
    """Returns a list of names of all registered nodes (in registration order)."""
    return list(_REGISTRY.keys())

def get_node(name: str) -> Node:
    """Retrieves a node from the registry by name."""
    return _REGISTRY[name]

# --- Pipeline Steps (Nodes) ---

class Step1:
    """Step 1: Converts image to grayscale and applies blur."""
    name = "Step 1: Grayscale + Blur"
    params = {"blur": "gaussian", "clahe": 0.0}

    def run(self, ctx: Context, **kwargs) -> Context:
        img = read_img(ctx.image_path)
        gray = rgb_to_gray(img)
        clahe_clip = float(kwargs.get("clahe", self.params["clahe"]))
        if clahe_clip > 0:
            gray = equalize_adapthist(gray, clip=clahe_clip / 100.0)
        blur = kwargs.get("blur", self.params["blur"])
        gray_blur = image_blur(gray, method=blur, ksize=5, sigma=0) if blur != "none" else gray
        os.makedirs(ctx.outdir, exist_ok=True)
        save_img(os.path.join(ctx.outdir, "01_gray.png"), gray)
        save_img(os.path.join(ctx.outdir, "01b_blur.png"), gray_blur)
        ctx.data.update({"img_orig": img, "gray": gray, "gray_blur": gray_blur})
        ctx.data["final_image"] = os.path.join(ctx.outdir, "01b_blur.png")
        return ctx

class Step2_Quantize:
    """Step 2: Quantizes the image into K gray levels."""
    name = "Step 2: Quantize"
    params = {"k_levels": 5, "spacing": "even"}

    def run(self, ctx: Context, **kwargs) -> Context:
        source_img = ctx.data["gray_blur"]
        k = int(kwargs.get("k_levels", self.params["k_levels"]))
        spacing = kwargs.get("spacing", self.params["spacing"])
        quantized_img = quantize_image(source_img, k=k, spacing=spacing)
        save_path = os.path.join(ctx.outdir, "02_quantized.png")
        save_img(save_path, quantized_img)
        ctx.data["gray_blur"] = quantized_img
        ctx.data["final_image"] = save_path
        return ctx

class Step3_GradientFilter:
    """Step 3: Gradient-based three-level filtering of the image."""
    name = "Step 3: Gradient Filter"
    params = {"grad_thresh_high": 60, "grad_thresh_low": 20}

    def run(self, ctx: Context, **kwargs) -> Context:
        gray = ctx.data["gray_blur"]
        grad_thresh_high = int(kwargs.get("grad_thresh_high", self.params["grad_thresh_high"]))
        grad_thresh_low = int(kwargs.get("grad_thresh_low", self.params["grad_thresh_low"]))
        _, _, grad_mag = sobel_gradients(gray)
        grad_mag_norm = (grad_mag / (grad_mag.max() + 1e-9) * 255).astype("uint8")
        high_grad_mask = grad_mag_norm > grad_thresh_high
        low_grad_mask = grad_mag_norm < grad_thresh_low
        mid_grad_mask = ~(high_grad_mask | low_grad_mask)
        filtered_gray = np.zeros_like(gray, dtype=np.uint8)
        filtered_gray[high_grad_mask] = 255
        filtered_gray[low_grad_mask] = 0
        filtered_gray[mid_grad_mask] = 128
        save_img(os.path.join(ctx.outdir, "03_grad_filter.png"), filtered_gray)
        ctx.data["gray_blur"] = filtered_gray
        ctx.data["final_image"] = os.path.join(ctx.outdir, "03_grad_filter.png")
        return ctx

# Register nodes
register_node(Step1())
register_node(Step2_Quantize())
register_node(Step3_GradientFilter())

# Default parameters
DEFAULTS = {
    "Step 1: Grayscale + Blur": {"blur": "gaussian", "clahe": 0.0},
    "Step 2: Quantize": {"k_levels": 5, "spacing": "even"},
    "Step 3: Gradient Filter": {"grad_thresh_high": 60, "grad_thresh_low": 20},
}

def gui_main(image_path="", outdir="out"):
    if tk is None:
        print("Tkinter is not available; please install it.", file=sys.stderr)
        sys.exit(2)
    root = tk.Tk()
    root.title("Roulette Wheel Pipeline GUI")
    
    # Simple GUI with just basic functionality for now
    frame = ttk.Frame(root, padding=10)
    frame.grid(row=0, column=0, sticky="nsew")
    
    ttk.Label(frame, text="Roulette Wheel Image Processing Pipeline").grid(row=0, column=0, pady=10)
    ttk.Label(frame, text="GUI is now working! Add your image processing controls here.").grid(row=1, column=0, pady=10)
    
    ttk.Button(frame, text="Exit", command=root.destroy).grid(row=2, column=0, pady=10)
    
    root.mainloop()

def cli_main(args):
    """Run pipeline in command-line mode."""
    print("CLI mode - processing would happen here")
    print(f"Image: {args.image}")
    print(f"Output: {args.outdir}")

def main():
    ap = argparse.ArgumentParser(description="Roulette Wheel Image Processing Pipeline GUI")
    ap.add_argument("--image", default="", help="Path to the input image.")
    ap.add_argument("--outdir", default="out", help="Directory to save output images and data.")
    ap.add_argument("--nogui", action="store_true", help="Run in command-line mode without the GUI.")
    args = ap.parse_args()
    
    if args.nogui:
        cli_main(args)
    else:
        gui_main(args.image, args.outdir)

if __name__ == "__main__":
    main()
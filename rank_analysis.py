#!/usr/bin/env python3
"""
rank_analysis.py

Analyze reconstruction accuracy vs. rank k for different methods.
Generates overlay plots showing how accuracy changes with rank.

Usage:
    python rank_analysis.py --epoch 5 --methods raw vec --layers fc1 fc2
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import argparse


def safe_loadtxt(path):
    """Safely loads a CSV file into a numpy array."""
    try:
        arr = np.loadtxt(path)
        return np.atleast_1d(arr)
    except Exception as e:
        print(f"[Warning] Could not load '{path}': {e}")
        return None


def plot_reconstruction_overlay(base_dir, epoch, layers, methods, normalized):
    """Plots reconstruction accuracy vs. rank k for different methods on a single graph."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create layer string
    layer_str = ''.join(layers)
    suffix = "_norm" if normalized else ""
    title_suffix = "Normalized" if normalized else "Raw"
    ylabel = "Normalized Accuracy" if normalized else "Accuracy"
    
    # Method styles
    method_styles = {
        "raw":  {"color": "blue", "ls": "-", "marker": "o"},
        "vec":  {"color": "green", "ls": "--", "marker": "s"},
        "full": {"color": "red", "ls": ":", "marker": "^"},
        "new":  {"color": "purple", "ls": "-.", "marker": "D"},
    }

    plotted_methods = []
    for method in methods:
        if method not in method_styles:
            print(f"[Warning] Unknown method style for '{method}', using default")
            style = {"color": "black", "ls": "-", "marker": "."}
        else:
            style = method_styles[method]
            
        tag = {'raw': 'acc', 'vec': 'vec', 'full': 'full', 'new': 'new'}.get(method, method)
        fn = os.path.join(base_dir, f"recon_{layer_str}_{tag}{suffix}_epoch{epoch}.csv")
        
        if not os.path.isfile(fn):
            print(f"[Missing] {fn}")
            continue
            
        y = safe_loadtxt(fn)
        if y is None:
            continue
            
        ranks = np.arange(1, len(y) + 1)
        ax.plot(ranks, y, color=style["color"], linestyle=style["ls"], 
                marker=style["marker"], markevery=max(1, len(ranks)//10), 
                markersize=4, label=f"{method.upper()}")
        plotted_methods.append(method)

    layer_display = ', '.join([l.upper() for l in layers])
    methods_str = '_'.join([m.upper() for m in plotted_methods])
    
    ax.set_title(f"{layer_display} {title_suffix} Reconstruction Accuracy - Methods: {', '.join([m.upper() for m in plotted_methods])} (Epoch {epoch})")
    ax.set_xlabel("Rank k")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend()

    # Clear filename with methods included
    out_fn = os.path.join(base_dir, f"rank_plot_{layer_str}_{methods_str}{suffix}_epoch{epoch}.png")
    fig.savefig(out_fn, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[Saved] {out_fn}")


def find_all_layer_combinations(base_dir, epoch):
    """Find all available layer combinations from saved files."""
    combinations = set()
    
    # Look for files matching pattern recon_*_acc_epoch{epoch}.csv
    for file in os.listdir(base_dir):
        if file.startswith('recon_') and f'_epoch{epoch}.csv' in file:
            # Extract layer combination
            parts = file.split('_')
            if len(parts) >= 3:
                layer_str = parts[1]
                # Validate it's a layer combination (contains only fc1, fc2, fc3)
                if all(c in 'fc123' for c in layer_str):
                    combinations.add(layer_str)
    
    return sorted(list(combinations))


def main():
    parser = argparse.ArgumentParser(description='Analyze reconstruction accuracy vs. rank k')
    parser.add_argument('--layers', type=str, nargs='+', default=None,
                        help='Layers to analyze (e.g., fc1 fc2). If not specified, finds all available.')
    parser.add_argument('--methods', type=str, nargs='+', default=['raw', 'vec', 'full', 'new'],
                        help='Methods to plot')
    parser.add_argument('--epoch', type=int, default=5,
                        help='Epoch to analyze')
    parser.add_argument('--base_dir', type=str, default='./results',
                        help='Base directory containing results')
    args = parser.parse_args()
    
    base_dir = args.base_dir
    
    # Ensure base_dir exists
    if not os.path.isdir(base_dir):
        print(f"Warning: Base directory '{base_dir}' not found. Trying current directory.")
        base_dir = "."
    
    # Determine which layer combinations to analyze
    if args.layers:
        layer_combinations = [''.join(args.layers)]
    else:
        # Find all available layer combinations
        layer_combinations = find_all_layer_combinations(base_dir, args.epoch)
        if not layer_combinations:
            print(f"No reconstruction results found for epoch {args.epoch}")
            return
        print(f"Found layer combinations: {layer_combinations}")
    
    # Generate reconstruction overlay plots for each layer combination
    print("\n--- Generating Rank vs Accuracy Plots ---")
    for layer_str in layer_combinations:
        layers = []
        if 'fc1' in layer_str:
            layers.append('fc1')
        if 'fc2' in layer_str:
            layers.append('fc2')
        if 'fc3' in layer_str:
            layers.append('fc3')
        
        print(f"Processing layers: {layers}")
        plot_reconstruction_overlay(base_dir, args.epoch, layers, args.methods, normalized=True)
        plot_reconstruction_overlay(base_dir, args.epoch, layers, args.methods, normalized=False)


if __name__ == "__main__":
    main() 
#!/usr/bin/env python3
"""
epoch_analysis.py

Analyze accuracy curves across epochs for train, test, and reconstruction.
Generates plots showing how accuracy changes with training epochs.

Usage:
    python epoch_analysis.py --total_epochs 5 --recon_rank 18 --recon_method raw --layers fc1 fc2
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


def plot_train_test(train_fn, test_fn, base_dir):
    """Plots train and test accuracy vs. epoch."""
    train_acc = safe_loadtxt(train_fn)
    test_acc = safe_loadtxt(test_fn)
    if train_acc is None or test_acc is None:
        print("[Skipping] Train/test plot due to load error.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(np.arange(1, len(train_acc) + 1), train_acc, 'o-', label="Train", color='blue', linewidth=2)
    ax.plot(np.arange(1, len(test_acc) + 1), test_acc, 's-', label="Test", color='red', linewidth=2)

    ax.set_title("Train/Test Accuracy per Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend()

    out_fn = os.path.join(base_dir, "epoch_train_test_accuracy.png")
    fig.savefig(out_fn, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[Saved] {out_fn}")


def plot_combined_accuracy_curves(train_fn, test_fn, base_dir, total_epochs,
                                  layers, recon_rank=18, recon_method="raw"):
    """
    Plots Train, Test, and Reconstruction accuracy against Epochs.
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    train_acc = safe_loadtxt(train_fn)
    test_acc = safe_loadtxt(test_fn)
    if train_acc is None or test_acc is None:
        print("[Skipping] Combined plot due to missing train/test data.")
        return

    epochs_axis = np.arange(1, len(train_acc) + 1)
    ax.plot(epochs_axis, train_acc, "o-", label="Train Accuracy", color='blue', linewidth=2, markersize=6)
    ax.plot(epochs_axis, test_acc, "s-", label="Test Accuracy", color='red', linewidth=2, markersize=6)

    # Create layer string
    layer_str = ''.join(layers)
    layer_display = ', '.join([l.upper() for l in layers])
    
    recon_acc_vs_epoch = []
    recon_tag = {'raw': 'acc', 'vec': 'vec', 'full': 'full', 'new': 'new'}.get(recon_method, recon_method)
    
    for ep in range(1, total_epochs + 1):
        recon_fn = os.path.join(base_dir, f"recon_{layer_str}_{recon_tag}_epoch{ep}.csv")
        all_ranks_acc = safe_loadtxt(recon_fn)
        if all_ranks_acc is not None and len(all_ranks_acc) >= recon_rank:
            acc_at_rank = all_ranks_acc[recon_rank - 1]
            recon_acc_vs_epoch.append(acc_at_rank)
        else:
            recon_acc_vs_epoch.append(np.nan)
            if all_ranks_acc is not None:
                print(f"[Warning] recon_rank={recon_rank} is out of bounds for {recon_fn} (max rank: {len(all_ranks_acc)})")

    recon_label = f"{layer_display} Recon Acc (k={recon_rank}, method: {recon_method.upper()})"
    ax.plot(epochs_axis, recon_acc_vs_epoch, "^-", label=recon_label, color='green', linewidth=2, markersize=6)

    ax.set_title(f"Accuracy Curves vs. Epoch - {layer_display} Reconstruction (k={recon_rank}, {recon_method.upper()})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend()

    out_fn = os.path.join(base_dir, f"epoch_combined_{layer_str}_accuracy_k{recon_rank}_{recon_method}.png")
    fig.savefig(out_fn, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[Saved] Combined accuracy plot: {out_fn}")


def find_all_layer_combinations(base_dir, epoch=1):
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
    parser = argparse.ArgumentParser(description='Analyze accuracy curves across epochs')
    parser.add_argument('--layers', type=str, nargs='+', default=None,
                        help='Layers to analyze (e.g., fc1 fc2). If not specified, finds all available.')
    parser.add_argument('--total_epochs', type=int, default=5,
                        help='Total number of epochs to analyze')
    parser.add_argument('--recon_rank', type=int, default=18,
                        help='Rank k for reconstruction accuracy (default: 18)')
    parser.add_argument('--recon_method', type=str, default='raw',
                        choices=['raw', 'vec', 'full', 'new'],
                        help='Reconstruction method to use for epoch analysis')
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
        layer_combinations = find_all_layer_combinations(base_dir)
        if not layer_combinations:
            print(f"No reconstruction results found")
            return
        print(f"Found layer combinations: {layer_combinations}")
    
    # Train/Test curve
    print("\n--- Generating Train/Test Accuracy Plot ---")
    train_fn = "./train_accuracy.csv" if os.path.isfile("./train_accuracy.csv") else os.path.join(base_dir, "train_accuracy.csv")
    test_fn = "./test_accuracy.csv" if os.path.isfile("./test_accuracy.csv") else os.path.join(base_dir, "test_accuracy.csv")
    if os.path.isfile(train_fn) and os.path.isfile(test_fn):
        plot_train_test(train_fn, test_fn, base_dir)
    else:
        print("[Warning] Train/test accuracy files not found")
    
    # Combined curves for each layer combination
    print("\n--- Generating Combined Epoch Analysis ---")
    if os.path.isfile(train_fn) and os.path.isfile(test_fn):
        for layer_str in layer_combinations:
            layers = []
            if 'fc1' in layer_str:
                layers.append('fc1')
            if 'fc2' in layer_str:
                layers.append('fc2')
            if 'fc3' in layer_str:
                layers.append('fc3')
            
            print(f"Processing layers: {layers}")
            plot_combined_accuracy_curves(
                train_fn, test_fn, base_dir,
                total_epochs=args.total_epochs,
                layers=layers,
                recon_rank=args.recon_rank,
                recon_method=args.recon_method
            )
    else:
        print("[Warning] Cannot generate combined plots without train/test data")


if __name__ == "__main__":
    main() 
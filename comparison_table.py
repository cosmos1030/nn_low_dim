#!/usr/bin/env python3
"""
comparison_table.py

Generate comparison tables between different reconstruction methods.
Shows accuracy differences at specific ranks.

Usage:
    python comparison_table.py --epoch 5 --base_method raw --compare_methods vec full --layers fc1 fc2
"""

import os
import numpy as np
import pandas as pd
import argparse


def safe_loadtxt(path):
    """Safely loads a CSV file into a numpy array."""
    try:
        arr = np.loadtxt(path)
        return np.atleast_1d(arr)
    except Exception as e:
        print(f"[Warning] Could not load '{path}': {e}")
        return None


def comparison_table(spike_list, base_dir, epoch, layers, base_method='raw', compare_method='vec'):
    """Creates a comparison table for two methods at different ranks."""
    # Create layer string
    layer_str = ''.join(layers)
    layer_display = ', '.join([l.upper() for l in layers])
    
    # Define file paths
    base_tag = {'raw': 'acc', 'vec': 'vec', 'full': 'full', 'new': 'new'}.get(base_method, base_method)
    compare_tag = {'raw': 'acc', 'vec': 'vec', 'full': 'full', 'new': 'new'}.get(compare_method, compare_method)
    
    base_fn = os.path.join(base_dir, f"recon_{layer_str}_{base_tag}_epoch{epoch}.csv")
    compare_fn = os.path.join(base_dir, f"recon_{layer_str}_{compare_tag}_epoch{epoch}.csv")

    if not os.path.isfile(base_fn) or not os.path.isfile(compare_fn):
        print(f"[Missing] for comparison: {base_fn} or {compare_fn}")
        return None

    # Load data
    base_data = safe_loadtxt(base_fn)
    compare_data = safe_loadtxt(compare_fn)
    
    if base_data is None or compare_data is None:
        print("[Error] Could not load comparison data")
        return None

    rows = []
    for k in spike_list:
        if k <= len(base_data) and k <= len(compare_data):
            diff = compare_data[k-1] - base_data[k-1]
            rows.append({
                "rank_k": k,
                f"{base_method}_acc": base_data[k-1],
                f"{compare_method}_acc": compare_data[k-1],
                "difference": diff,
                "improvement_%": (diff / base_data[k-1] * 100) if base_data[k-1] != 0 else 0
            })
        else:
            print(f"[Note] rank k={k} exceeds available ranks")

    df = pd.DataFrame(rows)
    print(f"\n=== {layer_display} Comparison Table ({base_method.upper()} vs. {compare_method.upper()}) - Epoch {epoch} ===")
    print(df.to_string(index=False, float_format='%.6f'))

    out_csv = os.path.join(base_dir, f"table_{layer_str}_{base_method}_vs_{compare_method}_epoch{epoch}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv}")
    
    return df


def multi_method_comparison(spike_list, base_dir, epoch, layers, base_method, compare_methods):
    """Creates a comparison table with one base method vs multiple compare methods."""
    # Create layer string
    layer_str = ''.join(layers)
    layer_display = ', '.join([l.upper() for l in layers])
    
    # Load base method data
    base_tag = {'raw': 'acc', 'vec': 'vec', 'full': 'full', 'new': 'new'}.get(base_method, base_method)
    base_fn = os.path.join(base_dir, f"recon_{layer_str}_{base_tag}_epoch{epoch}.csv")
    
    if not os.path.isfile(base_fn):
        print(f"[Missing] base file: {base_fn}")
        return None
    
    base_data = safe_loadtxt(base_fn)
    if base_data is None:
        print("[Error] Could not load base method data")
        return None
    
    # Prepare data structure
    rows = []
    for k in spike_list:
        if k <= len(base_data):
            row = {"rank_k": k, f"{base_method}_acc": base_data[k-1]}
            
            # Add compare methods
            for compare_method in compare_methods:
                compare_tag = {'raw': 'acc', 'vec': 'vec', 'full': 'full', 'new': 'new'}.get(compare_method, compare_method)
                compare_fn = os.path.join(base_dir, f"recon_{layer_str}_{compare_tag}_epoch{epoch}.csv")
                
                if os.path.isfile(compare_fn):
                    compare_data = safe_loadtxt(compare_fn)
                    if compare_data is not None and k <= len(compare_data):
                        row[f"{compare_method}_acc"] = compare_data[k-1]
                        diff = compare_data[k-1] - base_data[k-1]
                        row[f"diff_{compare_method}"] = diff
                        row[f"improve_{compare_method}_%"] = (diff / base_data[k-1] * 100) if base_data[k-1] != 0 else 0
                    else:
                        row[f"{compare_method}_acc"] = np.nan
                        row[f"diff_{compare_method}"] = np.nan
                        row[f"improve_{compare_method}_%"] = np.nan
                else:
                    print(f"[Missing] {compare_fn}")
                    row[f"{compare_method}_acc"] = np.nan
                    row[f"diff_{compare_method}"] = np.nan
                    row[f"improve_{compare_method}_%"] = np.nan
            
            rows.append(row)
        else:
            print(f"[Note] rank k={k} exceeds available ranks")
    
    df = pd.DataFrame(rows)
    methods_str = '_'.join([m.upper() for m in compare_methods])
    
    print(f"\n=== {layer_display} Multi-Method Comparison ({base_method.upper()} vs. {methods_str}) - Epoch {epoch} ===")
    print(df.to_string(index=False, float_format='%.6f'))
    
    out_csv = os.path.join(base_dir, f"table_multi_{layer_str}_{base_method}_vs_{methods_str}_epoch{epoch}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv}")
    
    return df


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
    parser = argparse.ArgumentParser(description='Generate comparison tables between reconstruction methods')
    parser.add_argument('--layers', type=str, nargs='+', default=None,
                        help='Layers to analyze (e.g., fc1 fc2). If not specified, finds all available.')
    parser.add_argument('--epoch', type=int, default=5,
                        help='Epoch to analyze')
    parser.add_argument('--base_method', type=str, default='raw',
                        choices=['raw', 'vec', 'full', 'new'],
                        help='Base method for comparison')
    parser.add_argument('--compare_methods', type=str, nargs='+', default=['vec', 'full', 'new'],
                        choices=['raw', 'vec', 'full', 'new'],
                        help='Methods to compare against base method')
    parser.add_argument('--ranks', type=int, nargs='+', 
                        default=[1, 2, 5, 10, 20, 50, 100],
                        help='Ranks to include in comparison table')
    parser.add_argument('--base_dir', type=str, default='./results',
                        help='Base directory containing results')
    parser.add_argument('--multi_table', action='store_true',
                        help='Generate multi-method comparison table instead of pairwise')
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
    
    # Generate comparison tables
    print("\n--- Generating Comparison Tables ---")
    for layer_str in layer_combinations:
        layers = []
        if 'fc1' in layer_str:
            layers.append('fc1')
        if 'fc2' in layer_str:
            layers.append('fc2')
        if 'fc3' in layer_str:
            layers.append('fc3')
        
        print(f"\nProcessing layers: {layers}")
        
        if args.multi_table:
            # Generate multi-method comparison table
            multi_method_comparison(
                args.ranks, base_dir, args.epoch, 
                layers, args.base_method, args.compare_methods
            )
        else:
            # Generate pairwise comparison tables
            for compare_method in args.compare_methods:
                if compare_method != args.base_method:
                    comparison_table(
                        args.ranks, base_dir, args.epoch, 
                        layers, args.base_method, compare_method
                    )


if __name__ == "__main__":
    main() 
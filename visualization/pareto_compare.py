"""
This file was written with the assistance of GenAI (Google Gemini)
"""

import os
import glob
import argparse
import re
import numpy as np
import matplotlib

matplotlib.use('TkAgg')  # Force interactive backend
import matplotlib.pyplot as plt


def parse_log_file(file_path, vit_in_reduce_only=True):
    """Extracts valid_acc, flops, and architecture type from a single log.txt file."""
    data = {}
    try:
        with open(file_path, 'r') as f:
            content = f.read()

            acc_match = re.search(r'valid_acc\s*=\s*([\d\.]+)', content)
            if acc_match:
                data['acc'] = float(acc_match.group(1))

            flops_match = re.search(r'flops\s*=\s*([\d\.]+)', content)
            if flops_match:
                data['flops'] = float(flops_match.group(1))

            size_match = re.search(r'param size\s*=\s*([\d\.]+)', content)
            if size_match:
                data['size'] = float(size_match.group(1))

            acc_match = re.search(r'Zigzag result\s*=\s*([\d\.]+)', content)
            if acc_match:
                data['zigzag'] = float(acc_match.group(1))

            if vit_in_reduce_only:
                reduce_match = re.search(r'reduce\s*=\s*\[(.*?)\]', content, re.DOTALL)
                if reduce_match:
                    reduction_cell_str = reduce_match.group(1)
                    data['has_vit'] = 'vit_block' in reduction_cell_str
                else:
                    data['has_vit'] = False
            else:
                data['has_vit'] = 'vit_block' in content

    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return {}

    return data


def get_pareto_front(xs, ys):
    """Calculates the Pareto frontier for minimization of Y (Error) and X (Complexity)."""
    if len(xs) == 0:
        return [], []

    # Sort by X (Complexity)
    sorted_indices = np.argsort(xs)
    xs = xs[sorted_indices]
    ys = ys[sorted_indices]

    pareto_x = [xs[0]]
    pareto_y = [ys[0]]

    # Iterate and keep points that improve on the best (lowest) Y seen so far
    current_min_y = ys[0]
    for x, y in zip(xs[1:], ys[1:]):
        if y < current_min_y:
            # Add a step point for the visual "staircase" effect
            pareto_x.append(x)
            pareto_y.append(current_min_y)

            # Add the new Pareto point
            pareto_x.append(x)
            pareto_y.append(y)
            current_min_y = y

    return pareto_x, pareto_y


def main():
    parser = argparse.ArgumentParser(description='Plot Pareto Fronts for Multiple Searches')
    parser.add_argument('--vit_anywhere', action='store_true', default=True,
                        help='If set, counts as ViT if vit_block is in normal OR reduction cells.')
    parser.add_argument('--metric', type=str, default="zigzag",
                        help='What to plot against accuracy (e.g., flops, size, zigzag).')
    args = parser.parse_args()
    
    paths = [
        "..\\results_euroSAT/eurosat_aimc_latency_no_proxy",
        "..\\results_euroSAT/eurosat_aimc_latency",
    ]
    labels = [
        "λ = 1",
        "λ = 10"
    ]

    vit_in_reduce_only = not args.vit_anywhere
    metric = args.metric

    # Setup the plot
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.grid(True, linestyle='--', alpha=0.6)

    # Generate distinct colors for the different search paths
    cmap = plt.get_cmap('tab10')
    colors = cmap(np.linspace(0, 1, max(10, len(paths))))

    print(f"Comparing {len(paths)} search folders...")

    for idx, folder_path in enumerate(paths):
        # Determine the label for this folder
        if labels and idx < len(labels):
            label = labels[idx]
        else:
            label = os.path.basename(os.path.normpath(folder_path))

        # Find all log files
        search_pattern = os.path.join(folder_path, 'arch_*', 'training_log_*.txt')
        files = glob.glob(search_pattern)

        if not files:
            print(f"Warning: No log files found in {folder_path}. Skipping.")
            continue

        all_errors = []
        all_metrics = []

        # Parse files for this specific search folder
        for file_path in files:
            data = parse_log_file(file_path, vit_in_reduce_only=vit_in_reduce_only)

            # Check if required metric exists in the parsed data
            if 'acc' in data and metric in data:
                error = 100 - data['acc']
                metric_val = data[metric]

                all_errors.append(error)
                all_metrics.append(metric_val)

        if not all_errors:
            print(f"Warning: Could not extract valid '{metric}' or 'acc' data from {folder_path}.")
            continue

        all_errors_np = np.array(all_errors)
        all_metrics_np = np.array(all_metrics)

        # Calculate the Pareto front
        pareto_x, pareto_y = get_pareto_front(all_metrics_np, all_errors_np)

        # Plot the Pareto front line
        ax.plot(pareto_x, pareto_y, marker='o', markersize=4, linewidth=2, linestyle='-',
                label=f'{label}', color=colors[idx])

        print(f"Successfully processed {label}: {len(all_errors)} valid architectures found.")

    # Format the axes and titles
    label_map = {"flops": "FLOPs (Millions)", "size": "Params size (MB)", "zigzag": "Zigzag Result"}
    ax.set_xlabel("Latency (cycles)", fontsize=12, fontweight='bold')
    ax.set_ylabel('Classification Error (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'Pareto Fronts Comparison for euroSAT in analog IMC (Latency vs Error)', fontsize=14)
    ax.legend(loc='best', fontsize=10)
    ax.set_xscale('log')

    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
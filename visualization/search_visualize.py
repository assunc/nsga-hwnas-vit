"""
This file was written with the assistance of GenAI (Google Gemini)
"""

import os
import glob
import argparse
import re
from typing import Optional

import numpy as np
import matplotlib

matplotlib.use('TkAgg')  # Force interactive backend to avoid PyCharm's static plot pane
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

# ── All possible operations ────────────────────────────────────────────────────
OPERATIONS = [
    'identity',
    'max_pool_3x3',
    'avg_pool_3x3',
    'skip_connect',
    'sep_conv_3x3',
    'sep_conv_5x5',
    'dil_conv_3x3',
    'dil_conv_5x5',
    'conv_7x1_1x7',
    'vanilla_vit',
    'ffn_block_4x',
    'ffn_block_2x',
    'pool_mixer_3x3',
    'l1_attention',
    'linear_sra',
    'hydra_attn',
    'eff_relu_attn',
]
N_OPS = len(OPERATIONS)
# Fast lookup set for the parser
_OPS_SET = set(OPERATIONS)

CNN_OPS = {
    'sep_conv_3x3',
    'sep_conv_5x5',
    'dil_conv_3x3',
    'dil_conv_5x5',
    'conv_7x1_1x7',
}


# ── Log parsing ────────────────────────────────────────────────────────────────

def parse_log_file(file_path):
    """Extracts valid_acc, flops, size, zigzag, architecture type, and the set
    of operations used in this architecture from a single training log file.

    Args:
        file_path (str): Path to the training log file.
    """
    data = {}
    try:
        with open(file_path, 'r') as f:
            content = f.read()

        # ── Scalar metrics ──────────────────────────────────────────────────
        acc_match = re.search(r'valid_acc\s*=\s*([\d\.]+)', content)
        if acc_match:
            data['acc'] = float(acc_match.group(1))

        flops_match = re.search(r'flops\s*=\s*([\d\.]+)', content)
        if flops_match:
            data['flops'] = float(flops_match.group(1))

        size_match = re.search(r'param size\s*=\s*([\d\.]+)', content)
        if size_match:
            data['size'] = float(size_match.group(1))

        zigzag_match = re.search(r'Zigzag result\s*=\s*([\d\.]+)', content)
        if zigzag_match:
            data['zigzag'] = float(zigzag_match.group(1)) * 10e-9

        # ── Operation set ───────────────────────────────────────────────────
        # Parse every quoted token inside the normal=[ ] and reduce=[ ] blocks
        # and keep only tokens that belong to the known OPERATIONS list.
        ops_found: set = set()
        reduce_ops: set = set()
        for cell_type in ('normal', 'reduce'):
            cell_match = re.search(
                rf'{cell_type}\s*=\s*\[(.*?)\]', content, re.DOTALL
            )
            if cell_match:
                for token in re.findall(r"'([^']+)'", cell_match.group(1)):
                    if token in _OPS_SET:
                        ops_found.add(token)
                        if cell_type == 'reduce':
                            reduce_ops.add(token)
        data['ops'] = ops_found

        data['has_cnn'] = bool(ops_found.intersection(CNN_OPS))

    except Exception as exc:
        print(f"Error reading {file_path}: {exc}")
        return {}

    return data


# ── Pareto front ───────────────────────────────────────────────────────────────

def get_pareto_front(xs, ys):
    """Staircase Pareto frontier for minimisation of both axes."""
    if len(xs) == 0:
        return [], []
    sorted_idx = np.argsort(xs)
    xs, ys = xs[sorted_idx], ys[sorted_idx]
    pareto_x, pareto_y = [xs[0]], [ys[0]]
    min_y = ys[0]
    for x, y in zip(xs[1:], ys[1:]):
        if y < min_y:
            pareto_x += [x, x]
            pareto_y += [min_y, y]
            min_y = y
    return pareto_x, pareto_y


# ── Helpers ────────────────────────────────────────────────────────────────────

def extract_arch_id(file_path):
    m = re.search(r'arch_(\d+)', file_path)
    return int(m.group(1)) if m else -1


def _empty_arch_dict():
    return {k: [] for k in ('flops', 'size', 'zigzag', 'error',
                            'gen', 'id', 'acc', 'metric', 'ops')}


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # =========================================================================
    # FLAG TO TOGGLE OPERATIONS PANEL
    # =========================================================================
    SHOW_OPS_PANEL = True

    parser = argparse.ArgumentParser(description='Plot Search Results with Generations')
    parser.add_argument('--path', type=str,
                        default="..\\results_flowers102/flowers102_dimc_energy",
                        help='Path to the experiment folder containing arch_* folders')
    parser.add_argument('--metric', type=str, default="Energy (mJ)",
                        help='Complexity metric to plot on the x-axis.')
    args = parser.parse_args()

    pop_size = 40
    n_children = 20

    metric = args.metric

    # ── Collect & sort log files ─────────────────────────────────────────────
    search_pattern = os.path.join(args.path, 'arch_*', 'training_log_*.txt')
    files = sorted(glob.glob(search_pattern), key=extract_arch_id)

    if not files:
        print(f"No log files found in {args.path}. Make sure the path is correct.")
        return

    print(f"Found {len(files)} evaluated architectures. Parsing …")

    mix_data = _empty_arch_dict()
    att_data = _empty_arch_dict()
    all_errors, all_metrics = [], []

    for i, file_path in enumerate(files):
        generation = (i - pop_size) // n_children + 1 if i >= pop_size else 0
        data = parse_log_file(file_path)
        arch_id = extract_arch_id(file_path)

        if not all(k in data for k in ('acc', 'flops', 'size', 'zigzag')):
            continue

        error = 100.0 - data['acc']
        metric_val = data['zigzag']

        all_errors.append(error)
        all_metrics.append(metric_val)

        target = mix_data if data['has_cnn'] else att_data
        target['flops'].append(data['flops'])
        target['size'].append(data['size'])
        target['zigzag'].append(data.get('zigzag', 0.0))
        target['error'].append(error)
        target['gen'].append(generation)
        target['id'].append(arch_id)
        target['acc'].append(data['acc'])
        target['metric'].append(metric_val)
        target['ops'].append(data['ops'])  # ← set of op names

    if not all_errors:
        print("Could not extract valid data from any log file.")
        return

    # Print operation frequency summary
    all_ops_list = mix_data['ops'] + att_data['ops']
    op_counts = {op: sum(1 for ops in all_ops_list if op in ops) for op in OPERATIONS}
    present_ops = {op for op in OPERATIONS if op_counts[op] > 0}
    print(f"\nOperation frequencies across {len(all_ops_list)} architectures:")
    for op in OPERATIONS:
        if op_counts[op] > 0:
            print(f"  {op:20s}: {op_counts[op]:4d}")

    pareto_x, pareto_y = get_pareto_front(
        np.array(all_metrics), np.array(all_errors)
    )

    # ── Figure layout ────────────────────────────────────────────────────────
    if SHOW_OPS_PANEL:
        # Three columns: [main plot | colorbar | operations panel]
        fig = plt.figure(figsize=(14, 7))
        gs = GridSpec(1, 3, figure=fig,
                      width_ratios=[7, 0.2, 1.5],
                      left=0.06, right=0.05, wspace=0.15)
        ax = fig.add_subplot(gs[0])  # main scatter
        ax_cbar = fig.add_subplot(gs[1])  # colorbar
        ax_ops = fig.add_subplot(gs[2])  # operations panel
    else:
        # Two columns: [main plot | colorbar]
        fig = plt.figure(figsize=(8, 5))
        gs = GridSpec(1, 2, figure=fig,
                      width_ratios=[7, 0.15],
                      left=0.06, right=0.90, wspace=0.05)
        ax = fig.add_subplot(gs[0])  # main scatter
        ax_cbar = fig.add_subplot(gs[1])  # colorbar
        ax_ops = None

    ax.grid(True, linestyle='--', alpha=0.4)

    # ── Colour map (one colour per generation) ───────────────────────────────
    all_gens = mix_data['gen'] + att_data['gen']
    max_gen = max(all_gens) if all_gens else 0
    num_gens = max_gen + 1

    base_cmap = plt.cm.viridis
    color_list = [base_cmap(v) for v in np.linspace(0, 1, num_gens)]
    cmap = mcolors.ListedColormap(color_list)
    bounds = np.arange(num_gens + 1) - 0.5
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    # ── Draw scatter plots (one scatter per gen per arch-type) ───────────────
    sc_dict = {'cnn': {}, 'vit': {}}
    cnn_lbl_done = vit_lbl_done = False

    for g in range(num_gens):
        idxs = [i for i, gen in enumerate(mix_data['gen']) if gen == g]
        if idxs:
            x = [mix_data['metric'][i] for i in idxs]
            y = [mix_data['error'][i] for i in idxs]
            lbl = 'Mixed' if not cnn_lbl_done else ''
            sc = ax.scatter(x, y, color=cmap(norm(g)), s=30, alpha=0.7,
                            label=lbl, marker='o',
                            edgecolors='k', linewidth=0.3)
            sc_dict['cnn'][g] = (sc, idxs)
            cnn_lbl_done = True

    for g in range(num_gens):
        idxs = [i for i, gen in enumerate(att_data['gen']) if gen == g]
        if idxs:
            x = [att_data['metric'][i] for i in idxs]
            y = [att_data['error'][i] for i in idxs]
            lbl = 'Pure Attention' if not vit_lbl_done else ''
            sc = ax.scatter(x, y, color=cmap(norm(g)), s=45, alpha=0.8,
                            label=lbl, marker='^',
                            edgecolors='k', linewidth=0.3)
            sc_dict['vit'][g] = (sc, idxs)
            vit_lbl_done = True

    ax.plot(pareto_x, pareto_y, color='black', linewidth=2,
            linestyle='--', label='Pareto Front')

    # ── Colourbar ────────────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax_cbar, ticks=np.arange(num_gens))
    cbar.set_label('Generation Index', rotation=270, labelpad=15)

    # ── Axis labels & legend ─────────────────────────────────────────────────
    ax.set_xlabel(metric, fontsize=12)
    ax.set_ylabel('Validation Error (%)', fontsize=12)
    ax.legend(loc='upper right')
    ax.set_xscale('log')

    op_texts: dict[str, plt.Text] = {}  # op_name → Text object

    # ── Operations panel ─────────────────────────────────────────────────────
    if SHOW_OPS_PANEL:
        ax_ops.set_xlim(0, 1)
        ax_ops.set_ylim(0, N_OPS + 1)  # +1 row for the header
        ax_ops.invert_yaxis()  # row 0 → top, row N → bottom
        ax_ops.set_facecolor('#f0f0f0')
        for spine in ax_ops.spines.values():
            spine.set_visible(False)
        ax_ops.set_xticks([])
        ax_ops.set_yticks([])

        # Header label
        ax_ops.text(
            0.5, 0.5, 'Operations',
            ha='center', va='center',
            fontsize=9, fontweight='bold', color='#333333',
            transform=ax_ops.transData,
        )

        # One text widget per operation (row i+1 so the header occupies row 0)
        # Rows: header=0, OPERATIONS=1, …, OPERATIONS[-1]=N_OPS
        for i, op in enumerate(OPERATIONS):
            y_center = i + 1.5  # centre of the i-th data row
            greyed = op not in present_ops  # dim ops never seen in any arch
            txt = ax_ops.text(
                0.5, y_center, op,
                ha='center', va='center',
                fontsize=7.2, fontfamily='monospace',
                color='#888888' if greyed else '#222222',
                bbox=dict(
                    boxstyle='round,pad=0.28',
                    facecolor='#e0e0e0' if greyed else '#ffffff',
                    edgecolor='#cccccc',
                    linewidth=0.7,
                    alpha=0.85,
                ),
            )
            op_texts[op] = txt

    # ── Style helpers ─────────────────────────────────────────────────────────

    def _set_op_style(op: str, style: str):
        """Apply 'default' | 'hover' | 'active' style to an op label."""
        if not SHOW_OPS_PANEL:
            return

        txt = op_texts[op]
        bp = txt.get_bbox_patch()
        present = op in present_ops
        if style == 'active':
            bp.set_facecolor('#ffb300')
            bp.set_edgecolor('#e65100')
            bp.set_linewidth(2.0)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        elif style == 'hover':
            bp.set_facecolor('#ffe082')
            bp.set_edgecolor('#f59e00')
            bp.set_linewidth(1.4)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:  # default
            bp.set_facecolor('#e0e0e0' if not present else '#ffffff')
            bp.set_edgecolor('#cccccc')
            bp.set_linewidth(0.7)
            txt.set_fontweight('normal')
            txt.set_color('#888888' if not present else '#222222')

    def _refresh_op_labels():
        if not SHOW_OPS_PANEL:
            return

        for op in OPERATIONS:
            if op == active_op:
                _set_op_style(op, 'active')
            elif op == hovered_op:
                _set_op_style(op, 'hover')
            else:
                _set_op_style(op, 'default')

    def _op_from_ydata(ydata) -> Optional[str]:
        """Convert ax_ops y-coordinate to an operation name (None if out of range)."""
        # Row 0 = header, rows 1…N_OPS = OPERATIONS[0…N_OPS-1]
        row = int(ydata)  # floor; ydata is in data coords
        idx = row - 1  # 0-based index into OPERATIONS
        if 0 <= idx < N_OPS:
            return OPERATIONS[idx]
        return None

    # ── Scatter colour updater ────────────────────────────────────────────────

    def _update_scatter_colors():
        """Recompute per-point RGBA based on current gen & op filters."""
        eff_gen = active_gen if active_gen is not None else hovered_gen
        eff_op = active_op if active_op is not None else hovered_op

        for g in range(num_gens):
            vis = (eff_gen is None) or (g == eff_gen)

            for arch_type in ('cnn', 'vit'):
                if g not in sc_dict[arch_type]:
                    continue
                sc, orig_idxs = sc_dict[arch_type][g]
                sc.set_visible(vis)

                if vis:
                    data_dict = mix_data if arch_type == 'cnn' else att_data
                    face_rgba = []
                    edge_rgba = []

                    for idx in orig_idxs:
                        base = cmap(norm(data_dict['gen'][idx]))[:3]
                        if eff_op is not None:
                            # Highlight architectures with the operation, fade others heavily
                            a = 0.85 if eff_op in data_dict['ops'][idx] else 0.2
                            ea = 0.85 if eff_op in data_dict['ops'][idx] else 0.2
                        else:
                            # Default opacities when nothing is hovered/clicked
                            a = 0.75
                            ea = 0.70

                        face_rgba.append((*base, a))
                        edge_rgba.append((0.0, 0.0, 0.0, ea))

                    # CRITICAL FIX: Remove the global alpha lock so per-point RGBA works
                    sc.set_alpha(None)

                    sc.set_facecolors(face_rgba)
                    sc.set_edgecolors(edge_rgba)

        fig.canvas.draw_idle()

    # ── Hover annotation ──────────────────────────────────────────────────────
    annot = ax.annotate(
        "", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
        bbox=dict(boxstyle="round4,pad=0.5", fc="white", ec="gray", alpha=0.9),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
    )
    annot.set_visible(False)

    def _update_annot(filt_idx, orig_idx, sc, data_dict, arch_type):
        pos = sc.get_offsets()[filt_idx]
        annot.xy = pos
        aid = data_dict['id'][orig_idx]
        gen = data_dict['gen'][orig_idx]
        acc = data_dict['acc'][orig_idx]
        flops = data_dict['flops'][orig_idx]
        size = data_dict['size'][orig_idx]
        ops = ', '.join(sorted(data_dict['ops'][orig_idx])) or '—'
        annot.set_text(
            f"Type: {arch_type}\n"
            f"Arch ID: {aid}   Gen: {gen}\n"
            f"Acc: {acc:.2f}%\n"
            f"FLOPs: {flops:.2f}M  Size: {size:.2f}MB\n"
            f"Ops: {ops}"
        )
        annot.get_bbox_patch().set_edgecolor(cmap(norm(gen)))

    # ── Interactive state ─────────────────────────────────────────────────────
    active_gen = None  # pinned generation  (int | None)
    hovered_gen = None  # hovered generation (int | None)
    active_op = None  # pinned operation   (str | None)
    hovered_op = None  # hovered operation  (str | None)

    # ── Unified event handler ─────────────────────────────────────────────────

    def on_mouse_event(event):
        nonlocal active_gen, hovered_gen, active_op, hovered_op

        # ── CLICK ─────────────────────────────────────────────────────────────
        if event.name == 'button_press_event':

            # Colorbar → pin / unpin a generation
            if event.inaxes == ax_cbar and event.ydata is not None:
                gen = int(round(event.ydata))
                if 0 <= gen <= max_gen:
                    active_gen = None if active_gen == gen else gen
                    _update_scatter_colors()
                return

            # Operations panel → pin / unpin an operation
            if SHOW_OPS_PANEL and event.inaxes == ax_ops and event.ydata is not None:
                op = _op_from_ydata(event.ydata)
                if op is not None:
                    active_op = None if active_op == op else op
                    _refresh_op_labels()
                    _update_scatter_colors()
                return

        # ── HOVER ─────────────────────────────────────────────────────────────
        if event.name == 'motion_notify_event':
            scatter_dirty = False

            # — Generation hover (colorbar) —
            if event.inaxes == ax_cbar and active_gen is None and event.ydata is not None:
                gen = int(round(event.ydata))
                if 0 <= gen <= max_gen and hovered_gen != gen:
                    hovered_gen = gen
                    scatter_dirty = True
            elif event.inaxes != ax_cbar and hovered_gen is not None and active_gen is None:
                hovered_gen = None
                scatter_dirty = True

            # — Operation hover (ops panel) —
            if SHOW_OPS_PANEL:
                if event.inaxes == ax_ops and active_op is None and event.ydata is not None:
                    op = _op_from_ydata(event.ydata)
                    if op != hovered_op:
                        hovered_op = op
                        _refresh_op_labels()
                        scatter_dirty = True
                elif event.inaxes != ax_ops and hovered_op is not None and active_op is None:
                    hovered_op = None
                    _refresh_op_labels()
                    scatter_dirty = True

            if scatter_dirty:
                _update_scatter_colors()

            # — Point annotation (main scatter) —
            if event.inaxes == ax:
                vis = annot.get_visible()
                found = False

                for g, (sc, orig_idxs) in sc_dict['cnn'].items():
                    if not sc.get_visible():
                        continue
                    hit, ind = sc.contains(event)
                    if hit:
                        fi = ind['ind'][0]
                        _update_annot(fi, orig_idxs[fi], sc, mix_data, 'Mixed')
                        annot.set_visible(True)
                        fig.canvas.draw_idle()
                        found = True
                        break

                if not found:
                    for g, (sc, orig_idxs) in sc_dict['vit'].items():
                        if not sc.get_visible():
                            continue
                        hit, ind = sc.contains(event)
                        if hit:
                            fi = ind['ind'][0]
                            _update_annot(fi, orig_idxs[fi], sc, att_data, 'Pure Attention')
                            annot.set_visible(True)
                            fig.canvas.draw_idle()
                            found = True
                            break

                if not found and vis:
                    annot.set_visible(False)
                    fig.canvas.draw_idle()

    fig.canvas.mpl_connect('motion_notify_event', on_mouse_event)
    fig.canvas.mpl_connect('button_press_event', on_mouse_event)

    print(f"\nStats: {len(mix_data['metric'])} Mixed  |  "
          f"{len(att_data['metric'])} Pure Attention models.")
    plt.show()


if __name__ == '__main__':
    main()
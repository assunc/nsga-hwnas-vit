"""
This file was written with the assistance of GenAI (Google Gemini)
"""

import os
import glob
import argparse
import re
import numpy as np

# --- FIX PYMOO COMPATIBILITY ---
if not hasattr(np, 'int'):
    np.int = int
# -------------------------------

import matplotlib
matplotlib.use('TkAgg')  # Force interactive backend
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pymoo.util.non_dominated_sorting import NonDominatedSorting

# =========================================================================
# GLOBAL SETTINGS & FLAGS
# =========================================================================
# Toggle this to False for a clean figure for your thesis document
SHOW_OPS_LIST_PANEL = False

OP_GROUPS = {
    'Skip': ['skip_connect'],
    'Pooling': ['max_pool_3x3', 'avg_pool_3x3', 'pool_mixer_3x3'],
    'Attention': ['vanilla_vit', 'l1_attention', 'linear_sra', 'hydra_attn', 'eff_relu_attn'],
    'FFN': ['ffn_block_4x', 'ffn_block_2x'],
    'Convolutions': ['sep_conv_3x3', 'sep_conv_5x5', 'dil_conv_3x3', 'dil_conv_5x5', 'conv_7x1_1x7'],
}

OPERATIONS = [op for group in OP_GROUPS.values() for op in group]
_OPS_SET = set(OPERATIONS)

GROUP_CMAPS = {
    'Skip': 'Greys',
    'Pooling': 'Blues',
    'Convolutions': 'Greens',
    'FFN': 'Purples',
    'Attention': 'Reds'
}

# ── Log parsing ────────────────────────────────────────────────────────────────

def parse_log_file(file_path):
    """Unified parser for error, zigzag, and cell-specific operations."""
    data = {}
    try:
        with open(file_path, 'r') as f:
            content = f.read()

        acc_match = re.search(r'valid_acc\s*=\s*([\d\.]+)', content)
        if acc_match:
            data['acc'] = float(acc_match.group(1))
            data['error'] = 100.0 - data['acc']

        zigzag_match = re.search(r'Zigzag result\s*=\s*([\d\.]+)', content)
        if zigzag_match:
            # Scaling as per the user's objective space script
            data['zigzag'] = float(zigzag_match.group(1))

        ops_normal, ops_reduce = [], []
        for cell_type in ('normal', 'reduce'):
            cell_match = re.search(rf'{cell_type}\s*=\s*\[(.*?)\]', content, re.DOTALL)
            if cell_match:
                for token in re.findall(r"'([^']+)'", cell_match.group(1)):
                    if token in _OPS_SET:
                        if cell_type == 'normal': ops_normal.append(token)
                        else: ops_reduce.append(token)

        data['ops_tuple'] = (ops_normal, ops_reduce)
    except Exception as exc:
        print(f"Error reading {file_path}: {exc}")
        return {}
    return data

def extract_arch_id(file_path):
    m = re.search(r'arch_(\d+)', file_path)
    return int(m.group(1)) if m else -1

# ── Pareto & Survival Logic ────────────────────────────────────────────────────

def get_pareto_front(xs, ys):
    if len(xs) == 0: return [], []
    idx = np.argsort(xs)
    xs, ys = xs[idx], ys[idx]
    px, py = [xs[0]], [ys[0]]
    min_y = ys[0]
    for x, y in zip(xs[1:], ys[1:]):
        if y < min_y:
            px += [x, x]; py += [min_y, y]
            min_y = y
    return px, py

def calc_crowding_distance_mock(F):
    inf = 1e+14
    n, m = F.shape
    if n <= 2: return np.full(n, inf)
    I = np.argsort(F, axis=0, kind='mergesort')
    F = F[I, np.arange(m)]
    dist = np.concatenate([F, np.full((1, m), np.inf)]) - np.concatenate([np.full((1, m), -np.inf), F])
    norm = np.max(F, axis=0) - np.min(F, axis=0)
    norm[norm == 0] = np.nan
    d_last, d_next = dist[:-1] / norm, dist[1:] / norm
    d_last[np.isnan(d_last)] = 0.0; d_next[np.isnan(d_next)] = 0.0
    J = np.argsort(I, axis=0)
    cr = np.sum(d_last[J, np.arange(m)] + d_next[J, np.arange(m)], axis=1) / m
    cr[np.isinf(cr)] = inf
    return cr

def get_survivors(pool_F, pool_ops, pop_size):
    fronts = NonDominatedSorting().do(pool_F, n_stop_if_ranked=pop_size)
    surv = []
    for front in fronts:
        cr = calc_crowding_distance_mock(pool_F[front, :])
        if len(surv) + len(front) > pop_size:
            I = np.argsort(cr)[::-1][:pop_size - len(surv)]
            surv.extend(front[I]); break
        else: surv.extend(front)
    return pool_F[surv], [pool_ops[i] for i in surv]

# ── Main Plotting ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, default="..\\results_euroSAT/eurosat_tpu_latency")
    parser.add_argument('--metric', type=str, default="Latency (cycles)")
    args = parser.parse_args()

    pop_size, n_child = 40, 20
    files = sorted(glob.glob(os.path.join(args.path, 'arch_*', 'training_log_*.txt')), key=extract_arch_id)
    if not files: return

    step = 1

    # Data reconstruction
    arch_list = [d for f in files if (d := parse_log_file(f)) and all(k in d for k in ('error', 'zigzag', 'ops_tuple'))]
    op_counts_n = {op: [] for op in OPERATIONS}
    op_counts_r = {op: [] for op in OPERATIONS}
    snapshot_gens = [14, 29]
    snapshots_F = {}

    def record(ops):
        for op in OPERATIONS:
            op_counts_n[op].append(sum(t[0].count(op) for t in ops))
            op_counts_r[op].append(sum(t[1].count(op) for t in ops))

    curr_F = np.array([[a['error'], a['zigzag']] for a in arch_list[:pop_size]])
    curr_ops = [a['ops_tuple'] for a in arch_list[:pop_size]]
    record(curr_ops)
    snapshots_F[0] = curr_F.copy()

    total_gens = (len(arch_list) - pop_size) // n_child
    for g in range(1, total_gens + 1):
        off_data = arch_list[pop_size + (g-1)*n_child : pop_size + g*n_child]
        off_F = np.array([[a['error'], a['zigzag']] for a in off_data])
        off_ops = [a['ops_tuple'] for a in off_data]
        curr_F, curr_ops = get_survivors(np.vstack([curr_F, off_F]), curr_ops + off_ops, pop_size)
        record(curr_ops)
        if g in snapshot_gens: snapshots_F[g] = curr_F.copy()

    # Layout Setup
    fig = plt.figure(figsize=(12, 5))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1], hspace=0.2, wspace=0.2, left=0.06, right=0.81)

    ax_scat = fig.add_subplot(gs[:, 0])
    ax_norm = fig.add_subplot(gs[1])
    # Explicitly link ax_red's x-axis to ax_norm
    ax_red = fig.add_subplot(gs[1, 1], sharex=ax_norm)

    plt.rc('font', size=12)  # controls default text sizes
    plt.rc('axes', titlesize=16)  # fontsize of the axes title
    plt.rc('axes', labelsize=14)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=12)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=12)  # fontsize of the tick labels
    plt.rc('legend', fontsize=12)  # legend fontsize

    # 1. Scatter Search
    styles = {
        0               : {'c':'#888888', 'z':1},
        snapshot_gens[0]: {'c':'#7eaac1', 'z':2},
        snapshot_gens[1]: {'c':'#084594', 'z':4}
    }
    for g, F in snapshots_F.items():
        ax_scat.scatter(F[:, 1], F[:, 0], c=styles[g]['c'], label=f'Gen {g+1}', s=40, edgecolors='white', alpha=0.9, zorder=styles[g]['z'])
        px, py = get_pareto_front(F[:, 1], F[:, 0])
        if g == max(snapshots_F.keys()):
            ax_scat.plot(px, [i for i in py], c='black', lw=1.5, zorder=10, label='Final Pareto')
        else:
            ax_scat.plot(px, [i for i in py], c=styles[g]['c'], ls='--', lw=1.5, alpha=0.7)
    ax_scat.set_xscale('log')
    # ax_scat.set_xlim([0, 1.2e6])
    ax_scat.set_xlabel(args.metric); ax_scat.set_ylabel('Error (%)')
    ax_scat.legend(loc='upper right', fontsize=9)
    ax_scat.set_title("Objective Space Search", fontsize=12)

    # 2. Stacked Areas
    present_ops = [op for op in OPERATIONS if sum(op_counts_n[op]) + sum(op_counts_r[op]) > 0]
    colors = []
    for g_name, ops in OP_GROUPS.items():
        p_in_g = [o for o in ops if o in present_ops]
        if not p_in_g: continue
        cmap = plt.get_cmap(GROUP_CMAPS[g_name])
        for idx, o in enumerate(p_in_g): colors.append(cmap(np.linspace(0.4, 0.85, len(p_in_g))[idx]))

    n_stack = ax_norm.stackplot(range(0, total_gens+1, step), *[op_counts_n[op][::step] for op in present_ops], colors=colors, alpha=0.9, edgecolor='white', lw=0.5)
    r_stack = ax_red.stackplot(range(0, total_gens+1, step), *[op_counts_r[op][::step] for op in present_ops], colors=colors, alpha=0.9, edgecolor='white', lw=0.5)
    ax_norm.set_title("Normal Cell Composition", fontsize=11); ax_red.set_title("Reduce Cell Composition", fontsize=11)
    ax_red.set_xlabel("Generation"); ax_norm.set_ylabel("Op Count"); ax_red.set_ylabel("Op Count")
    ax_norm.set_xlim(0, total_gens); ax_red.set_xlim(0, total_gens)
    ax_norm.tick_params(labelbottom=False)

    # Unified Legend
    leg = ax_norm.legend(reversed(n_stack), reversed(present_ops), loc='upper left', bbox_to_anchor=(1.05, 1.1),
                         title="Operations")

    # Interactive Logic
    op_to_poly_norm = {op: n_stack[i] for i, op in enumerate(present_ops)}
    op_to_poly_red = {op: r_stack[i] for i, op in enumerate(present_ops)}
    op_to_leg_patch = {}
    op_to_leg_text = {}

    # Extract the operation names directly from the legend to guarantee a 1:1 match
    for leg_patch, leg_text in zip(leg.get_patches(), leg.get_texts()):
        op = leg_text.get_text()
        leg_patch.set_picker(True)  # CRITICAL: Enables proper mouse hitboxes
        leg_text.set_picker(True)
        op_to_leg_patch[op] = leg_patch
        op_to_leg_text[op] = leg_text

    active_op = None

    def update(eff_op):
        for op in present_ops:
            poly_n = op_to_poly_norm[op]
            poly_r = op_to_poly_red[op]
            leg_patch = op_to_leg_patch[op]
            leg_text = op_to_leg_text[op]

            if not eff_op:
                poly_n.set_alpha(0.9)
                poly_r.set_alpha(0.9)
                leg_patch.set_alpha(1.0)
                leg_text.set_alpha(1.0)
                leg_text.set_fontweight('normal')
            else:
                if op == eff_op:
                    poly_n.set_alpha(1.0)
                    poly_r.set_alpha(1.0)
                    leg_patch.set_alpha(1.0)
                    leg_text.set_alpha(1.0)
                    leg_text.set_fontweight('bold')
                else:
                    poly_n.set_alpha(0.15)
                    poly_r.set_alpha(0.15)
                    leg_patch.set_alpha(0.2)
                    leg_text.set_alpha(0.2)
                    leg_text.set_fontweight('normal')
        fig.canvas.draw_idle()

    def on_event(event):
        nonlocal active_op

        # Find which operation the mouse is currently hitting
        target_op = None
        for op in present_ops:
            hit_text, _ = op_to_leg_text[op].contains(event)
            hit_patch, _ = op_to_leg_patch[op].contains(event)
            if hit_text or hit_patch:
                target_op = op
                break

        if event.name == 'button_press_event' and event.button == 1:
            # Pin or un-pin the selection
            if target_op:
                active_op = None if active_op == target_op else target_op
                update(active_op)
            elif active_op:  # Clicking anywhere else unpins the chart
                active_op = None
                update(active_op)

        elif event.name == 'motion_notify_event':
            # Hover effects only apply if nothing is currently pinned
            if not active_op:
                update(target_op)

    fig.canvas.mpl_connect('motion_notify_event', on_event)
    fig.canvas.mpl_connect('button_press_event', on_event)

    plt.show()

if __name__ == '__main__': main()
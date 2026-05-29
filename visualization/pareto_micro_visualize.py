"""
This file was written with the assistance of GenAI (Google Gemini)
"""

import glob
import re
import sys

import numpy as np
import os

from models.micro_genotypes import Genotype
from visualization.search_visualize import extract_arch_id, parse_log_file

# sys.path.insert(0, '/path/to/nsga-net')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
from models import micro_genotypes as genotypes
from graphviz import Digraph

# op_labels = {
#     'avg_pool_3x3': 'avg\n3x3',
#     'max_pool_3x3': 'max\n3x3',
#     'skip_connect': 'iden\ntity',
#     'sep_conv_3x3': 'sep\n3x3',
#     'sep_conv_5x5': 'sep\n5x5',
#     'sep_conv_7x7': 'sep\n7x7',
#     'dil_conv_3x3': 'dil\n3x3',
#     'dil_conv_5x5': 'dil\n5x5',
#     'conv_7x1_1x7': '7x1\n1x7',
# }

op_labels = {
    'none'          : 'zero',
    'avg_pool_3x3'  : 'avg 3x3',
    'max_pool_3x3'  : 'max 3x3',
    'skip_connect'  : 'identity',
    'sep_conv_3x3'  : 'sep 3x3',
    'sep_conv_5x5'  : 'sep 5x5',
    'sep_conv_7x7'  : 'sep 7x7',
    'dil_conv_3x3'  : 'dil 3x3',
    'dil_conv_5x5'  : 'dil 5x5',
    'conv_7x1_1x7'  : '7x1 1x7',
    'vanilla_vit'   : 'vit mhsa',
    'ffn_block_4x'  : 'ffn 4x',
    'ffn_block_2x'  : 'ffn 2x',
    'pool_mixer_3x3': 'pool mix',
    'l1_attention'  : 'l1 attn',
    'linear_sra'    : 'lin sra',
    'hydra_attn'    : 'hydra',
    'eff_relu_attn' : 'relu attn',
}


def plot(genotype_tup, filename, file_type='pdf', view=False):
    genotype = genotype_tup[0]
    concat = genotype_tup[1]
    g = Digraph(
        format=file_type,
        # graph_attr=dict(margin='0.2', nodesep='0.1', ranksep='0.3'),
        edge_attr=dict(fontsize='20', fontname="times"),
        node_attr=dict(style='filled', shape='rect', align='center', fontsize='20', height='0.5', width='0.5',
                       penwidth='2', fontname="times"),
        engine='dot',
    )
    g.body.extend(['rankdir=LR'])

    g.node("h[i-1]", fillcolor='darkseagreen2')
    g.node("h[i]", fillcolor='darkseagreen2')

    assert len(genotype) % 2 == 0
    steps = len(genotype) // 2

    for i in range(steps):
        g.node(str(i), label="add", fillcolor='lightblue')

    for i in range(steps):
        for k in [2 * i, 2 * i + 1]:
            op, j = genotype[k]
            # g.node(str(steps+k+1), label=op_labels[op], fillcolor='yellow')
            if j == 0:
                u = "h[i-1]"
            elif j == 1:
                u = "h[i]"
            else:
                u = str(j - 2)
            v = str(i)
            # g.edge(u, str(steps+k+1), fillcolor="gray")
            # g.edge(str(steps+k+1), v, fillcolor="gray")
            g.edge(u, v, label=op_labels[op], fillcolor="gray")

    g.node("h[i+1]", label="concat", fillcolor='lightpink')

    for i in range(steps):
        if int(i + 2) in concat:
            g.edge(str(i), "h[i+1]", fillcolor="gray")

    g.node("output", label="h[i+1]", fillcolor='palegoldenrod')
    g.edge("h[i+1]", "output", fillcolor="gray")

    # g.attr(rank='same')

    g.render(filename, view=view)

    os.remove(filename)


def get_pareto_front(candidates):
    """
    Finds the non-dominated solutions (Pareto front) for Minimization of both objectives.
    candidates: list of tuples (error, flops, genotype)
    """
    # 1. Sort by primary objective (Error) ascending.
    #    If errors are tied, sort by secondary objective (FLOPs) ascending.
    candidates.sort(key=lambda x: (x[0], x[1]))

    pareto_front = []
    min_zigzag_seen = float('inf')

    # 2. Iterate through sorted list.
    #    Since we are sorted by Error (low to high), a candidate is only
    #    on the front if its FLOPs are strictly lower than the best we've seen so far.
    for error, flops, zigzag, geno, idx in candidates:
        if zigzag < min_zigzag_seen:
            pareto_front.append((error, flops, zigzag, geno, idx))
            min_zigzag_seen = zigzag

    return pareto_front


if __name__ == '__main__':
    path = "C:\\Users\\rafa2\\PycharmProjects\\nsga-imc\\results_euroSAT\\eurosat_tpu_energy"

    search_pattern = os.path.join(path, 'arch_*', 'training_log_*.txt')
    files = glob.glob(search_pattern)
    files.sort(key=extract_arch_id)

    population = []

    for file_path in files:
        current_genotype = None
        match = re.search(r'arch_(\d+)', file_path)
        arch_index = int(match.group(1)) if match else -1
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('Architecture ='):
                    try:
                        content = line.split('=', 1)[1].strip()
                        current_genotype = eval(content, {'Genotype': Genotype})
                    except Exception as e:
                        print(f"Error parsing genotype in {file_path}: {e}")
                    break

        data = parse_log_file(file_path)

        if current_genotype and 'acc' in data and 'flops' in data:
            error = 100 - data['acc']
            flops_val = data['flops']
            zigzag = data['zigzag']
            population.append((error, flops_val, zigzag, current_genotype, arch_index))

    pareto_results = get_pareto_front(population)

    for item in pareto_results:
        error, flops, zigzag, genotype, index = item
        plot([genotype.normal, genotype.normal_concat], f"cells/euroSAT_tpu_energy/{index}_{round(error, 2)}_{round(zigzag, 0)}/normal_{index}_{round(error, 2)}_{round(zigzag, 0)}")
        plot([genotype.reduce, genotype.reduce_concat], f"cells/euroSAT_tpu_energy/{index}_{round(error, 2)}_{round(zigzag, 0)}/reduction_{index}_{round(error, 2)}_{round(zigzag, 0)}")



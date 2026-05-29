import os
import glob
import pickle
import argparse
import numpy as np
from numpy import array  # Required to evaluate the logged string

def parse_log(filepath):
    """Extracts Genome, valid_acc, and Zigzag result from a single log file."""
    genome = None
    valid_acc = None
    zigzag = None

    with open(filepath, 'r') as f:
        content = f.read()

    # Extract Genome
    for line in content.splitlines():
        if line.startswith("Genome = "):
            genome_str = line.split("Genome = ")[1].strip()
            try:
                # Safely evaluate the string into a list of numpy arrays
                genome = eval(genome_str)
            except Exception as e:
                print(f"Error parsing genome in {filepath}: {e}")

        elif "valid_acc =" in line:
            valid_acc = float(line.split("valid_acc =")[1].strip())

        elif "Zigzag result =" in line:
            zigzag = float(line.split("Zigzag result =")[1].strip())

    return genome, valid_acc, zigzag


def main():
    parser = argparse.ArgumentParser(description="Recover PyMoo state from text logs.")
    parser.add_argument('--search_dir', type=str, default="../cifar_experiments/search-GA-BiObj-micro-20260405-004935", help="Path to the unfinished search directory")
    parser.add_argument('--pop_size', type=int, default=40, help="Size of the population")
    parser.add_argument('--n_offspring', type=int, default=20, help="Number of offspring per generation")
    parser.add_argument('--total_gens', type=int, default=30, help="Total number of generations for the search")
    parser.add_argument('--pkl_name', type=str, default="test2.pkl", help="Path and filename for the output .pkl file")
    args = parser.parse_args()

    search_dir = args.search_dir
    pop_size = args.pop_size
    n_offspring = args.n_offspring
    total_gens = args.total_gens
    checkpoint_file = args.pkl_name

    # 1. Determine the last complete generation
    arch_dirs = glob.glob(os.path.join(search_dir, "arch_*"))
    total_archs_found = len(arch_dirs)

    print(f"Found {total_archs_found} architecture logs in {search_dir}.")

    if total_archs_found < pop_size:
        print("Not even the initial population finished evaluating. Cannot resume.")
        return

    # 2. Extract Data
    all_X = []
    all_F = []

    print("Parsing logs...")
    for arch_id in range(1, total_archs_found + 1):
        log_path = os.path.join(search_dir, f"arch_{arch_id}", f"training_log_{arch_id}.txt")
        if not os.path.exists(log_path):
            print(f"WARNING: Missing log for arch_{arch_id}!")
            continue

        genome, valid_acc, zigzag = parse_log(log_path)

        if genome is not None and valid_acc is not None and zigzag is not None:
            # Flatten the nested genome structure into a 1D array for PyMoo's X matrix
            flat_genome = np.array([item for sublist in genome for pair in sublist for item in pair]).flatten().astype(int)

            all_X.append(flat_genome)
            all_F.append([100.0 - valid_acc, zigzag])  # F1: Error, F2: Latency/Energy
        else:
            print(f"WARNING: Incomplete data in arch_{arch_id}")

    X = np.array(all_X)
    F = np.array(all_F)

    print(f"Successfully extracted {len(X)} architectures.")

    total_archs_found = len(X)

    completed_gens = (total_archs_found - pop_size) // n_offspring
    last_valid_id = pop_size + (completed_gens * n_offspring)
    remaining_gens = total_gens - (completed_gens + 1)  # +1 accounts for init

    print(f"Last fully completed generation: {completed_gens} (Arch ID {last_valid_id})")
    print(f"Remaining generations to run: {remaining_gens}")

    # 3. Reconstruct PyMoo Population (Compatible with PyMoo 0.3.0)
    from pymoo.model.population import Population
    from pymoo.model.individual import Individual
    from pymoo.util.non_dominated_sorting import NonDominatedSorting

    # Create an empty population of the required size
    pool = Population(len(X))

    # Manually populate it with Individuals using direct attribute assignment
    for i in range(len(X)):
        ind = Individual()
        ind.X = X[i]
        ind.F = F[i]
        ind.CV = np.array([0.0])  # Constraint violation must be an array
        ind.feasible = True  # Feasibility
        pool[i] = ind

    # Replicate RankAndCrowdingSurvival logic
    fronts = NonDominatedSorting().do(F, n_stop_if_ranked=pop_size)

    survivors = []
    for k, front in enumerate(fronts):
        crowding_of_front = calc_crowding_distance_mock(F[front, :])

        for j, i in enumerate(front):
            # Set via .set() for the data dict, AND directly as attributes just to be safe
            pool[i].set("rank", k)
            pool[i].set("crowding", crowding_of_front[j])
            pool[i].rank = k
            pool[i].crowding = crowding_of_front[j]

        if len(survivors) + len(front) > pop_size:
            I = np.argsort(crowding_of_front)[::-1]
            I = I[:(pop_size - len(survivors))]
            survivors.extend(front[I])
        else:
            survivors.extend(front)

    final_pop = pool[survivors]

    # 4. Save State
    with open(checkpoint_file, 'wb') as f:
        pickle.dump({'pop': final_pop, 'remaining_gens': remaining_gens, 'n_evaluated': last_valid_id}, f)

    print(f"\nState successfully saved to '{checkpoint_file}'")


def calc_crowding_distance_mock(F):
    """Simplified copy of your crowding distance logic for standalone execution"""
    infinity = 1e+14
    n_points, n_obj = F.shape
    if n_points <= 2:
        return np.full(n_points, infinity)

    I = np.argsort(F, axis=0, kind='mergesort')
    F = F[I, np.arange(n_obj)]
    dist = np.concatenate([F, np.full((1, n_obj), np.inf)]) - np.concatenate([np.full((1, n_obj), -np.inf), F])

    index_dist_is_zero = np.where(dist == 0)
    dist_to_last = np.copy(dist)
    for i, j in zip(*index_dist_is_zero):
        dist_to_last[i, j] = dist_to_last[i - 1, j]

    dist_to_next = np.copy(dist)
    for i, j in reversed(list(zip(*index_dist_is_zero))):
        dist_to_next[i, j] = dist_to_next[i + 1, j]

    norm = np.max(F, axis=0) - np.min(F, axis=0)
    norm[norm == 0] = np.nan
    dist_to_last, dist_to_next = dist_to_last[:-1] / norm, dist_to_next[1:] / norm
    dist_to_last[np.isnan(dist_to_last)] = 0.0
    dist_to_next[np.isnan(dist_to_next)] = 0.0

    J = np.argsort(I, axis=0)
    crowding = np.sum(dist_to_last[J, np.arange(n_obj)] + dist_to_next[J, np.arange(n_obj)], axis=1) / n_obj
    crowding[np.isinf(crowding)] = infinity
    return crowding


if __name__ == "__main__":
    main()
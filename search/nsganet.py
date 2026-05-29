import numpy as np
from datetime import datetime

from pymoo.algorithms.genetic_algorithm import GeneticAlgorithm
from pymoo.docs import parse_doc_string
from pymoo.model.individual import Individual
from pymoo.model.population import Population
from pymoo.model.survival import Survival
from pymoo.operators.crossover.point_crossover import PointCrossover
from pymoo.operators.mutation.polynomial_mutation import PolynomialMutation
from pymoo.operators.sampling.random_sampling import RandomSampling
from pymoo.operators.selection.tournament_selection import compare, TournamentSelection
from pymoo.util.display import disp_multi_objective
from pymoo.util.dominator import Dominator
from pymoo.util.non_dominated_sorting import NonDominatedSorting
from pymoo.util.randomized_argsort import randomized_argsort


# =========================================================================================================
# Implementation
# based on nsga2 from https://github.com/msu-coinlab/pymoo
# =========================================================================================================


class NSGANet(GeneticAlgorithm):

    def __init__(self, proxy_scaling_factor=20, **kwargs):
        kwargs['individual'] = Individual(rank=np.inf, crowding=-1)
        super().__init__(**kwargs)

        self.tournament_type = 'comp_by_dom_and_crowding'
        self.func_display_attrs = disp_multi_objective

        # How many times larger than n_offsprings the proxy pool will be.
        # E.g. n_offsprings=20, proxy_scaling_factor=20 → 400-candidate massive pool.
        self.proxy_scaling_factor = proxy_scaling_factor

    # ------------------------------------------------------------------
    # Proxy-Filtered Generation Loop
    # ------------------------------------------------------------------

    def _initialize(self):
        """
        Executes proxy-filtered initialization:
          1. Generates a massive random initial pool (pop_size * proxy_scaling_factor)
          2. Evaluates proxies (MOTE + AUE)
          3. Truncates down to pop_size using proxy Non-Dominated Sorting
          4. Evaluates the surviving elite initial population with high-fidelity measures
        """
        log_file = getattr(self.problem, '_logging_file', None)

        # --- RESUME INJECTION START ---
        if hasattr(self, 'resume_pop') and self.resume_pop is not None:
            self._log(
                log_file,
                f"\n[{datetime.now().strftime('%H:%M:%S')}] WARM START: Resuming from checkpoint population."
            )
            return self.resume_pop
        # --- RESUME INJECTION END ---

        # ----------------------------------------------------------------
        # Step 1 – Massive Initial Pool Generation
        # ----------------------------------------------------------------
        n_massive = self.pop_size * self.proxy_scaling_factor

        self._log(
            log_file,
            f"\n[{datetime.now().strftime('%H:%M:%S')}] INITIALIZATION: "
            f"Generating {n_massive} random candidates (pop_size={self.pop_size} × "
            f"scale={self.proxy_scaling_factor})..."
        )

        pop = Population(0, individual=self.individual)
        # Sample the massive initial population
        massive_pop = self.sampling.sample(self.problem, pop, n_massive, algorithm=self)

        # ----------------------------------------------------------------
        # Step 2 – Zero-Cost Proxy Evaluation
        # ----------------------------------------------------------------
        proxy_F = self.problem.evaluate_proxies(massive_pop.get("X"))

        # Replace any NaN / failed evaluations with a conservative worst-case value
        for col in range(proxy_F.shape[1]):
            nan_mask = np.isnan(proxy_F[:, col])
            if nan_mask.any():
                finite_vals = proxy_F[~nan_mask, col]
                worst = float(np.max(finite_vals) * 2) if len(finite_vals) > 0 else 1e12
                proxy_F[nan_mask, col] = worst

        # ----------------------------------------------------------------
        # Step 3 & 4 – Pre-Screening & Truncation
        # ----------------------------------------------------------------
        fronts = NonDominatedSorting().do(proxy_F, n_stop_if_ranked=self.pop_size)

        selected_indices = []
        for front in fronts:
            crowding = calc_crowding_distance(proxy_F[front, :])
            slots_left = self.pop_size - len(selected_indices)

            if len(front) <= slots_left:
                # Entire front fits
                selected_indices.extend(front.tolist())
            else:
                # Splitting front: rank by crowding distance (descending)
                I = randomized_argsort(crowding, order='descending', method='numpy')
                selected_indices.extend(front[I[:slots_left]].tolist())

            if len(selected_indices) >= self.pop_size:
                break

        filtered_pop = massive_pop[np.array(selected_indices)]

        self._log(
            log_file,
            f"[{datetime.now().strftime('%H:%M:%S')}] Init Proxy filter: "
            f"{n_massive} → {len(filtered_pop)} elite starting candidates selected. "
            f"Starting high-fidelity evaluation..."
        )

        # ----------------------------------------------------------------
        # Step 5 – High-Fidelity Evaluation on Elite Starting Population
        # ----------------------------------------------------------------
        # This will run the 25-epoch training and ZigZag only on the filtered population
        self.evaluator.eval(self.problem, filtered_pop, algorithm=self)

        # ----------------------------------------------------------------
        # Step 6 – Dummy Survival
        # ----------------------------------------------------------------
        # PyMoo requires this to set the initial "rank" and "crowding" attributes
        # so that mating selection works in Generation 2.
        if self.survival:
            filtered_pop = self.survival.do(self.problem, filtered_pop, self.pop_size, algorithm=self)

        return filtered_pop

    def _next(self, pop):
        """
        Executes one generation of the proxy-filtered NSGA-Net loop:

          1. Massive pool generation  – oversample offspring by proxy_scaling_factor
          2. Proxy evaluation         – MOTE (train) + AUE (hardware) for every candidate
          3. Proxy non-dominated sort – divide the pool into predicted Pareto fronts
          4. Truncation               – keep only the top n_offsprings elite candidates
          5. High-fidelity evaluation – 25-epoch training + ZigZag on the elite subset
          6. Merge & survival         – standard NSGA-II rank-and-crowding selection
        """
        n_offsprings_original = self.n_offsprings
        log_file = getattr(self.problem, '_logging_file', None)

        # ----------------------------------------------------------------
        # Step 1 – Massive Pool Generation
        # ----------------------------------------------------------------
        self.n_offsprings = n_offsprings_original * self.proxy_scaling_factor
        massive_off = self._mating(pop)
        self.n_offsprings = n_offsprings_original          # restore for next generation

        n_massive = len(massive_off)
        self._log(
            log_file,
            f"\n[{datetime.now().strftime('%H:%M:%S')}] PROXY FILTER GEN {self.n_gen}: "
            f"Generated {n_massive} candidates (budget={n_offsprings_original} × "
            f"scale={self.proxy_scaling_factor}). Running zero-cost proxy evaluation..."
        )

        # ----------------------------------------------------------------
        # Step 2 – Zero-Cost Proxy Evaluation (parallel, via NAS.evaluate_proxies)
        # ----------------------------------------------------------------
        proxy_F = self.problem.evaluate_proxies(massive_off.get("X"))
        # proxy_F  shape: (n_massive, 2)  –  [MOTE score, AUE tiled-MACs]

        # Replace any NaN / failed evaluations with a conservative worst-case value
        # so they are guaranteed to be dominated by any valid candidate.
        for col in range(proxy_F.shape[1]):
            nan_mask = np.isnan(proxy_F[:, col])
            if nan_mask.any():
                finite_vals = proxy_F[~nan_mask, col]
                worst = float(np.max(finite_vals) * 2) if len(finite_vals) > 0 else 1e12
                proxy_F[nan_mask, col] = worst

        # ----------------------------------------------------------------
        # Step 3 – Pre-Screening via Non-Dominated Sorting on Proxy Scores
        # ----------------------------------------------------------------
        fronts = NonDominatedSorting().do(proxy_F, n_stop_if_ranked=n_offsprings_original)

        # ----------------------------------------------------------------
        # Step 4 – Truncation: keep exactly n_offsprings_original candidates,
        #           using crowding distance within the splitting front as a
        #           tie-breaker to preserve diversity.
        # ----------------------------------------------------------------
        selected_indices = []
        for front in fronts:
            crowding = calc_crowding_distance(proxy_F[front, :])

            slots_left = n_offsprings_original - len(selected_indices)

            if len(front) <= slots_left:
                # Entire front fits – accept it wholesale
                selected_indices.extend(front.tolist())
            else:
                # Splitting front: rank by crowding distance (descending) and take the top slice
                I = randomized_argsort(crowding, order='descending', method='numpy')
                selected_indices.extend(front[I[:slots_left]].tolist())

            if len(selected_indices) >= n_offsprings_original:
                break

        filtered_off = massive_off[np.array(selected_indices)]

        self._log(
            log_file,
            f"[{datetime.now().strftime('%H:%M:%S')}] Proxy filter: "
            f"{n_massive} → {len(filtered_off)} elite candidates selected "
            f"({n_massive - len(filtered_off)} discarded). "
            f"Starting high-fidelity evaluation..."
        )

        # ----------------------------------------------------------------
        # Step 5 – High-Fidelity Evaluation (25-epoch training + ZigZag)
        # ----------------------------------------------------------------
        # The temporary proxy scores are intentionally NOT written back to
        # the individuals; evaluator.eval() will overwrite .F with true values.
        self.evaluator.eval(self.problem, filtered_off, algorithm=self)

        # ----------------------------------------------------------------
        # Step 6 – Population Merge and Survival
        # ----------------------------------------------------------------
        pop = pop.merge(filtered_off)
        pop = self.survival.do(self.problem, pop, self.pop_size, algorithm=self)

        return pop

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _log(log_file, msg):
        """Thread-safe best-effort file logging (no lock needed – only called from main thread)."""
        if log_file is not None:
            try:
                with open(log_file, 'a') as f:
                    f.write(msg + '\n')
            except OSError:
                pass


# ---------------------------------------------------------------------------------------------------------
# Binary Tournament Selection Function
# ---------------------------------------------------------------------------------------------------------


def binary_tournament(pop, P, algorithm, **kwargs):
    if P.shape[1] != 2:
        raise ValueError("Only implemented for binary tournament!")

    tournament_type = algorithm.tournament_type
    S = np.full(P.shape[0], np.nan)

    for i in range(P.shape[0]):

        a, b = P[i, 0], P[i, 1]

        # if at least one solution is infeasible
        if pop[a].CV > 0.0 or pop[b].CV > 0.0:
            S[i] = compare(a, pop[a].CV, b, pop[b].CV, method='smaller_is_better', return_random_if_equal=True)

        # both solutions are feasible
        else:

            if tournament_type == 'comp_by_dom_and_crowding':
                rel = Dominator.get_relation(pop[a].F, pop[b].F)
                if rel == 1:
                    S[i] = a
                elif rel == -1:
                    S[i] = b

            elif tournament_type == 'comp_by_rank_and_crowding':
                S[i] = compare(a, pop[a].rank, b, pop[b].rank,
                               method='smaller_is_better')

            else:
                raise Exception("Unknown tournament type.")

            # if rank or domination relation didn't make a decision compare by crowding
            if np.isnan(S[i]):
                S[i] = compare(a, pop[a].get("crowding"), b, pop[b].get("crowding"),
                               method='larger_is_better', return_random_if_equal=True)

    return S[:, None].astype(np.int)


# ---------------------------------------------------------------------------------------------------------
# Survival Selection
# ---------------------------------------------------------------------------------------------------------


class RankAndCrowdingSurvival(Survival):

    def __init__(self) -> None:
        super().__init__(True)

    def _do(self, pop, n_survive, D=None, **kwargs):

        # get the objective space values and objects
        F = pop.get("F")

        # the final indices of surviving individuals
        survivors = []

        # do the non-dominated sorting until splitting front
        fronts = NonDominatedSorting().do(F, n_stop_if_ranked=n_survive)

        for k, front in enumerate(fronts):

            # calculate the crowding distance of the front
            crowding_of_front = calc_crowding_distance(F[front, :])

            # save rank and crowding in the individual class
            for j, i in enumerate(front):
                pop[i].set("rank", k)
                pop[i].set("crowding", crowding_of_front[j])

            # current front sorted by crowding distance if splitting
            if len(survivors) + len(front) > n_survive:
                I = randomized_argsort(crowding_of_front, order='descending', method='numpy')
                I = I[:(n_survive - len(survivors))]

            # otherwise take the whole front unsorted
            else:
                I = np.arange(len(front))

            # extend the survivors by all or selected individuals
            survivors.extend(front[I])

        return pop[survivors]


def calc_crowding_distance(F):
    infinity = 1e+14

    n_points = F.shape[0]
    n_obj = F.shape[1]

    if n_points <= 2:
        return np.full(n_points, infinity)
    else:

        # sort each column and get index
        I = np.argsort(F, axis=0, kind='mergesort')

        # now really sort the whole array
        F = F[I, np.arange(n_obj)]

        # get the distance to the last element in sorted list and replace zeros with actual values
        dist = np.concatenate([F, np.full((1, n_obj), np.inf)]) \
               - np.concatenate([np.full((1, n_obj), -np.inf), F])

        index_dist_is_zero = np.where(dist == 0)

        dist_to_last = np.copy(dist)
        for i, j in zip(*index_dist_is_zero):
            dist_to_last[i, j] = dist_to_last[i - 1, j]

        dist_to_next = np.copy(dist)
        for i, j in reversed(list(zip(*index_dist_is_zero))):
            dist_to_next[i, j] = dist_to_next[i + 1, j]

        # normalize all the distances
        norm = np.max(F, axis=0) - np.min(F, axis=0)
        norm[norm == 0] = np.nan
        dist_to_last, dist_to_next = dist_to_last[:-1] / norm, dist_to_next[1:] / norm

        # if we divided by zero because all values in one columns are equal replace by none
        dist_to_last[np.isnan(dist_to_last)] = 0.0
        dist_to_next[np.isnan(dist_to_next)] = 0.0

        # sum up the distance to next and last and norm by objectives - also reorder from sorted list
        J = np.argsort(I, axis=0)
        crowding = np.sum(dist_to_last[J, np.arange(n_obj)] + dist_to_next[J, np.arange(n_obj)], axis=1) / n_obj

    # replace infinity with a large number
    crowding[np.isinf(crowding)] = infinity

    return crowding


# =========================================================================================================
# Interface
# =========================================================================================================


def nsganet(
        pop_size=100,
        n_var=10,
        sampling=RandomSampling(var_type=np.int),
        selection=TournamentSelection(func_comp=binary_tournament),
        crossover=PointCrossover(n_points=2),
        mutation=PolynomialMutation(eta=3, var_type=np.int),
        eliminate_duplicates=True,
        n_offsprings=None,
        proxy_scaling_factor=20,
        **kwargs):
    """

    Parameters
    ----------
    pop_size : {pop_size}
    sampling : {sampling}
    selection : {selection}
    crossover : {crossover}
    mutation : {mutation}
    eliminate_duplicates : {eliminate_duplicates}
    n_offsprings : {n_offsprings}
    proxy_scaling_factor : int
        Multiplier applied to n_offsprings to form the oversized proxy pool.
        E.g. n_offsprings=20, proxy_scaling_factor=20 → 400 proxy candidates.

    Returns
    -------
    nsganet : :class:`~pymoo.model.algorithm.Algorithm`
        Returns an NSGANet algorithm object.
    """
    init_row = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    init_pop = np.tile(init_row, (pop_size, 1))  # noqa: F841  (kept for reference)

    return NSGANet(
        pop_size=pop_size,
        sampling=sampling,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        survival=RankAndCrowdingSurvival(),
        eliminate_duplicates=eliminate_duplicates,
        n_offsprings=n_offsprings,
        proxy_scaling_factor=proxy_scaling_factor,
        **kwargs,
    )


parse_doc_string(nsganet)
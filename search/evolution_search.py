import argparse
import concurrent.futures
from datetime import datetime
import logging
import os
import sys
import time
import traceback

from scipy.stats import boxcox

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from misc import utils
from search import nsganet as engine

from pymop.problem import Problem
from pymoo.optimize import minimize

import torch.multiprocessing as mp

try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

# Global variable for the logging path so the callback can access it safely
logging_file = None

# ---------------------------------------------------------------------------------------------------------
# ProcessPool Worker Initializer (Runs exactly ONCE per spawned GPU worker process)
# ---------------------------------------------------------------------------------------------------------
worker_proxy_train_queue = None
worker_train_queue = None
worker_valid_queue = None


def init_worker_data(batch_size, cutout, cutout_length, dataroot):
    """
    Initializes the PyTorch DataLoaders globally inside the worker process memory.
    This avoids pickling DataLoaders across process boundaries and guarantees the
    dataset is only loaded into RAM once per worker.
    """
    global worker_proxy_train_queue, worker_train_queue, worker_valid_queue
    # choose dataset here
    from search.datasets.cifar10_dataset import get_data_loaders
    # from search.datasets.euroSAT_dataset import get_data_loaders
    # from search.datasets.flowers102_dataset import get_data_loaders

    # Automatically fallback to standard disk if RAM disk isn't available
    if dataroot.startswith('/dev/shm') and not os.path.exists('/dev/shm'):
        dataroot = './data'

    worker_proxy_train_queue, worker_train_queue, worker_valid_queue = get_data_loaders(
        batch_size=batch_size,
        cutout=cutout,
        cutout_length=cutout_length,
        dataroot=dataroot,
        train_workers=3,
        valid_workers=2,
    )


# ---------------------------------------------------------------------------------------------------------
# High-Fidelity Workers  (used by NAS._evaluate)
# ---------------------------------------------------------------------------------------------------------

def evaluate_train_worker(x_i, arch_id, kwargs_dict, gpu_queue, log_lock):
    global worker_train_queue, worker_valid_queue
    from search import train_search_imc, micro_encoding, macro_encoding

    gpu_id = gpu_queue.get()
    log_file = kwargs_dict['logging_file_path']
    start_time = datetime.now().strftime('%H:%M:%S')
    with log_lock:
        with open(log_file, 'a') as f:
            f.write(f"[{start_time}] GPU Worker {gpu_id} STARTING training for Arch {arch_id}...\n")
    try:
        search_space = kwargs_dict['search_space']
        genome = micro_encoding.convert(x_i) if search_space == 'micro' else macro_encoding.convert(x_i, kwargs_dict[
            'n_phases'])

        valid_error = train_search_imc.train_gpu(
            genome=genome, arch_id=arch_id, epochs=kwargs_dict['epochs'],
            train_queue=worker_train_queue, valid_queue=worker_valid_queue,
            search_space=search_space, save=f"arch_{arch_id}", expr_root=kwargs_dict['save_dir'],
            init_channels=kwargs_dict['init_channels'], layers=kwargs_dict['layers'],
            gpu=gpu_id, learning_rate=kwargs_dict['learning_rate'], n_classes=kwargs_dict['n_classes']
        )
        end_time = datetime.now().strftime('%H:%M:%S')
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(f"[{end_time}] GPU Worker {gpu_id} FINISHED training for Arch {arch_id}: {valid_error:.2e}\n")
        return valid_error
    except Exception as e:
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(f"\n--- Architecture {arch_id} GPU evaluation failed: {e} ---\n")
        traceback.print_exc()
        return float("inf")
    finally:
        gpu_queue.put(gpu_id)


def evaluate_hardware_worker(x_i, arch_id, kwargs_dict, log_lock):
    from search import train_search_imc, micro_encoding, macro_encoding
    log_file = kwargs_dict['logging_file_path']
    start_time = datetime.now().strftime('%H:%M:%S')

    with log_lock:
        with open(log_file, 'a') as f:
            f.write(f"[{start_time}] CPU Worker STARTING ZigZag for Arch {arch_id}...\n")
    try:
        search_space = kwargs_dict['search_space']
        genome = micro_encoding.convert(x_i) if search_space == 'micro' else macro_encoding.convert(x_i, kwargs_dict[
            'n_phases'])

        zigzag_result = train_search_imc.hardware_cpu(
            genome=genome, arch_id=arch_id, nsga_directory=kwargs_dict['nsga_directory'],
            zigzag_directory=kwargs_dict['zigzag_directory'], hardware=kwargs_dict['hardware'], img_size=kwargs_dict['img_size'],
            search_space=search_space, save=f"arch_{arch_id}", expr_root=kwargs_dict['save_dir'],
            init_channels=kwargs_dict['init_channels'], metric=kwargs_dict['optim_objective'],
            layers=kwargs_dict['layers'], n_classes=kwargs_dict['n_classes'], environment=kwargs_dict['env']
        )
        end_time = datetime.now().strftime('%H:%M:%S')
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(f"[{end_time}] 🏁 CPU Worker FINISHED ZigZag for Arch {arch_id}: {zigzag_result:.2e}\n")
        return zigzag_result
    except Exception as e:
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(f"\n--- Architecture {arch_id} CPU evaluation failed: {e} ---\n")
        print(f"\n--- Architecture {arch_id} CPU evaluation failed ---")
        traceback.print_exc()
        return 1e12


# ---------------------------------------------------------------------------------------------------------
# Proxy Workers  (used by NAS.evaluate_proxies)
#
# Both workers mirror the high-fidelity versions but call the cheap proxy functions:
#   • evaluate_train_proxy_worker  →  train_search_imc.train_proxy   (MOTE score, GPU)
#   • evaluate_hardware_proxy_worker → train_search_imc.hardware_proxy (AUE tiled-MACs, CPU-only)
# ---------------------------------------------------------------------------------------------------------

def evaluate_train_proxy_worker(x_i, arch_id, kwargs_dict, gpu_queue, log_lock):
    """
    GPU worker that computes the MOTE proxy score for a single candidate architecture.
    Uses the same initialised DataLoaders as the high-fidelity GPU worker.
    """
    global worker_proxy_train_queue
    from search import train_search_imc, micro_encoding, macro_encoding

    gpu_id = gpu_queue.get()
    log_file = kwargs_dict['logging_file_path']
    start_time = datetime.now().strftime('%H:%M:%S')
    with log_lock:
        with open(log_file, 'a') as f:
            f.write(f"[{start_time}] GPU Worker {gpu_id} STARTING proxy (MOTE) for Arch {arch_id}...\n")
    try:
        search_space = kwargs_dict['search_space']
        genome = micro_encoding.convert(x_i) if search_space == 'micro' else macro_encoding.convert(
            x_i, kwargs_dict['n_phases'])

        mote_score = train_search_imc.train_proxy(
            genome=genome,
            arch_id=arch_id,
            epochs=kwargs_dict['proxy_epochs'],
            train_queue=worker_proxy_train_queue,
            search_space=search_space,
            save=f"proxy_{arch_id}",
            expr_root=kwargs_dict['save_dir'],
            init_channels=kwargs_dict['init_channels'],
            layers=kwargs_dict['layers'],
            gpu=gpu_id,
            learning_rate=kwargs_dict['learning_rate'],
            n_classes=kwargs_dict['n_classes'],
        )
        end_time = datetime.now().strftime('%H:%M:%S')
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"[{end_time}] GPU Worker {gpu_id} FINISHED proxy (MOTE) for Arch {arch_id}: {mote_score:.4f}\n"
                )
        return mote_score
    except Exception as e:
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(f"\n--- Proxy (MOTE) Arch {arch_id} GPU evaluation failed: {e} ---\n")
        traceback.print_exc()
        return float("inf")
    finally:
        gpu_queue.put(gpu_id)


def evaluate_hardware_proxy_worker(x_i, arch_id, kwargs_dict, log_lock):
    """
    CPU worker that computes the Array Utilization Efficiency (AUE / tiled-MACs) proxy
    for a single candidate architecture.  No ZigZag – purely a model forward pass.
    """
    from search import train_search_imc, micro_encoding, macro_encoding
    log_file = kwargs_dict['logging_file_path']
    start_time = datetime.now().strftime('%H:%M:%S')

    with log_lock:
        with open(log_file, 'a') as f:
            f.write(f"[{start_time}] CPU Worker STARTING proxy (AUE) for Arch {arch_id}...\n")
    try:
        search_space = kwargs_dict['search_space']
        genome = micro_encoding.convert(x_i) if search_space == 'micro' else macro_encoding.convert(
            x_i, kwargs_dict['n_phases'])

        tiled_macs = train_search_imc.hardware_proxy(
            genome=genome,
            arch_id=arch_id,
            hardware=kwargs_dict['hardware'],
            img_size=kwargs_dict['img_size'],
            search_space=search_space,
            save=f"proxy_{arch_id}",
            expr_root=kwargs_dict['save_dir'],
            init_channels=kwargs_dict['init_channels'],
            layers=kwargs_dict['layers'],
            n_classes=kwargs_dict['n_classes'],
        )
        end_time = datetime.now().strftime('%H:%M:%S')
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"[{end_time}] CPU Worker FINISHED proxy (AUE) for Arch {arch_id}: {tiled_macs:.2e}\n"
                )
        return tiled_macs
    except Exception as e:
        with log_lock:
            with open(log_file, 'a') as f:
                f.write(f"\n--- Proxy (AUE) Arch {arch_id} CPU evaluation failed: {e} ---\n")
        traceback.print_exc()
        return float("inf")


# ---------------------------------------------------------------------------------------------------------
# Define your NAS Problem
# ---------------------------------------------------------------------------------------------------------
class NAS(Problem):
    def __init__(self, search_space='micro', n_var=20, n_phases=3, n_obj=1, n_constr=0, lb=None, ub=None,
                 init_channels=24, layers=8, epochs=25, proxy_epochs=5, learning_rate=0.025, n_classes=None, save_dir=None,
                 optim_objective='energy', img_size=32,
                 nsga_directory=None, zigzag_directory=None, hardware='digital', logging_file=None,
                 gpu_queue=None, log_lock=None, gpu_executor=None, cpu_executor=None, env=None):
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, type_var=np.int)
        self.xl = lb
        self.xu = ub
        self._search_space = search_space
        self._init_channels = init_channels
        self._layers = layers
        self._epochs = epochs
        self._proxy_epochs = proxy_epochs
        self._learning_rate = learning_rate
        self._n_classes = n_classes
        self._save_dir = save_dir
        self._n_evaluated = 0
        self._n_proxy_evaluated = 0   # separate counter so proxy IDs never collide with HF IDs
        self._n_phases = n_phases
        self._optim_objective = optim_objective
        self._nsga_directory = nsga_directory
        self._zigzag_directory = zigzag_directory
        self._hardware = hardware
        self._img_size = img_size
        self._logging_file = logging_file
        self._env = env

        # Persistent multiprocessing objects (shared with proxy evaluation)
        self.gpu_queue = gpu_queue
        self.log_lock = log_lock
        self.gpu_executor = gpu_executor
        self.cpu_executor = cpu_executor

    def _build_kwargs_dict(self):
        """Centralised factory for the kwargs passed to both HF and proxy workers."""
        return {
            'search_space': self._search_space,
            'n_phases': self._n_phases,
            'epochs': self._epochs,
            'proxy_epochs': self._proxy_epochs,
            'learning_rate': self._learning_rate,
            'n_classes': self._n_classes,
            'save_dir': self._save_dir,
            'init_channels': self._init_channels,
            'layers': self._layers,
            'nsga_directory': self._nsga_directory,
            'zigzag_directory': self._zigzag_directory,
            'optim_objective': self._optim_objective,
            'hardware': self._hardware,
            'img_size': self._img_size,
            'logging_file_path': self._logging_file,
            'env': self._env,
        }

    def _evaluate(self, x, out, *args, **kwargs):
        """High-fidelity evaluation: 25-epoch training + ZigZag simulation."""
        objs = np.full((x.shape[0], self.n_obj), np.nan)
        kwargs_dict = self._build_kwargs_dict()

        gpu_futures = {}
        cpu_futures = {}

        log_file = self._logging_file
        gen_start = datetime.now().strftime('%H:%M:%S')
        with self.log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"\n[{gen_start}] 🌍 HF EVAL START: Submitting {x.shape[0]} architectures "
                    f"to CPU and GPU pools...\n"
                )

        # 1. Submit all tasks to their respective executors asynchronously
        for i in range(x.shape[0]):
            arch_id = self._n_evaluated + 1 + i

            # Queue GPU Task (full training)
            g_fut = self.gpu_executor.submit(
                evaluate_train_worker, x[i, :], arch_id, kwargs_dict, self.gpu_queue, self.log_lock
            )
            gpu_futures[g_fut] = i

            # Queue CPU Task (ZigZag)
            c_fut = self.cpu_executor.submit(
                evaluate_hardware_worker, x[i, :], arch_id, kwargs_dict, self.log_lock
            )
            cpu_futures[c_fut] = i

        with self.log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"[{datetime.now().strftime('%H:%M:%S')}] 📦 All HF tasks submitted! "
                    f"Main thread is now waiting for sync...\n"
                )

        # 2. Sync: Wait for GPU tasks to complete and collect MOTE score
        for future in concurrent.futures.as_completed(gpu_futures):
            i = gpu_futures[future]
            objs[i, 0] = future.result()

        # 3. Sync: Wait for CPU tasks to complete and collect energy/latency
        for future in concurrent.futures.as_completed(cpu_futures):
            i = cpu_futures[future]
            objs[i, 1] = future.result()

        with self.log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"[{datetime.now().strftime('%H:%M:%S')}] 🎉 HF EVAL COMPLETE: "
                    f"All {x.shape[0]} GPU and CPU tasks synced successfully.\n\n"
                )

        self._n_evaluated += x.shape[0]
        out["F"] = objs

    # ------------------------------------------------------------------
    # Proxy Evaluation  (called by NSGANet._next, Step 2)
    # ------------------------------------------------------------------

    def evaluate_proxies(self, X):
        """
        Evaluates the zero-cost proxy objectives for the entire massive offspring pool.

        Mirrors the parallelism strategy of _evaluate: MOTE scores are computed on
        GPUs via the shared gpu_executor (same initialised DataLoader workers), while
        AUE tiled-MACs are computed on CPUs via the shared cpu_executor.

        Parameters
        ----------
        X : np.ndarray, shape (n_candidates, n_var)
            Genotype matrix of the oversized candidate pool.

        Returns
        -------
        proxy_F : np.ndarray, shape (n_candidates, 2)
            Column 0 – MOTE score (proxy for validation error; lower is better)
            Column 1 – AUE tiled-MACs (proxy for ZigZag energy;  lower is better)
        """
        n = X.shape[0]
        proxy_F = np.full((n, 2), np.nan)
        kwargs_dict = self._build_kwargs_dict()

        log_file = self._logging_file
        with self.log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"\n[{datetime.now().strftime('%H:%M:%S')}] PROXY EVAL START: "
                    f"Submitting {n} proxy tasks (MOTE + AUE) to executors...\n"
                )

        gpu_futures = {}
        cpu_futures = {}

        # Submit all proxy tasks asynchronously.
        # Proxy arch-IDs use a "px" prefix so their log files never collide with HF logs.
        for i in range(n):
            proxy_arch_id = f"px{self._n_proxy_evaluated + 1 + i}"

            g_fut = self.gpu_executor.submit(
                evaluate_train_proxy_worker,
                X[i, :], proxy_arch_id, kwargs_dict, self.gpu_queue, self.log_lock,
            )
            gpu_futures[g_fut] = i

            c_fut = self.cpu_executor.submit(
                evaluate_hardware_proxy_worker,
                X[i, :], proxy_arch_id, kwargs_dict, self.log_lock,
            )
            cpu_futures[c_fut] = i

        with self.log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"[{datetime.now().strftime('%H:%M:%S')}] All {n} proxy tasks submitted. "
                    f"Waiting for sync...\n"
                )

        # Collect MOTE scores (GPU)
        for future in concurrent.futures.as_completed(gpu_futures):
            i = gpu_futures[future]
            proxy_F[i, 0] = future.result()

        # Collect AUE scores (CPU)
        for future in concurrent.futures.as_completed(cpu_futures):
            i = cpu_futures[future]
            proxy_F[i, 1] = future.result()

        self._n_proxy_evaluated += n

        with self.log_lock:
            with open(log_file, 'a') as f:
                f.write(
                    f"[{datetime.now().strftime('%H:%M:%S')}] PROXY EVAL COMPLETE: "
                    f"{n} candidates scored. \n"
                )

        return proxy_F


def do_every_generations(algorithm):
    gen = algorithm.n_gen
    pop_obj = algorithm.pop.get("F")

    global logging_file
    if logging_file is None:
        return

    with open(logging_file, 'a') as f:
        f.write("generation = {}\n".format(gen))
        f.write("population error: best = {}, mean = {}, median = {}, worst = {}\n".format(
            np.min(pop_obj[:, 0]), np.mean(pop_obj[:, 0]), np.median(pop_obj[:, 0]), np.max(pop_obj[:, 0])
        ))
        f.write("population complexity: best = {}, mean = {}, median = {}, worst = {}\n".format(
            np.min(pop_obj[:, 1]), np.mean(pop_obj[:, 1]), np.median(pop_obj[:, 1]), np.max(pop_obj[:, 1])
        ))


def main():
    global logging_file

    parser = argparse.ArgumentParser("Multi-objetive Genetic Algorithm for NAS")
    parser.add_argument('--save', type=str, default='GA-BiObj', help='experiment name')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--search_space', type=str, default='micro', help='macro or micro search space')
    parser.add_argument('--hardware', type=str, default='tpu', help='accelerator type')
    parser.add_argument('--optim_objective', type=str, default='energy', help='optimisation objective')
    parser.add_argument('--nsga_directory', type=str, default="/mnt/c/Users/rafa2/PycharmProjects/nsga-imc", help='location of nsganet files')
    parser.add_argument('--zigzag_directory', type=str, default="/mnt/c/Users/rafa2/PycharmProjects/nsga-imc/zigzag_imc_public", help='location of zigzag files')
    parser.add_argument('--n_blocks', type=int, default=5, help='number of blocks in a cell')
    parser.add_argument('--n_ops', type=int, default=17, help='number of operations considered')
    parser.add_argument('--n_cells', type=int, default=2, help='number of cells to search')
    parser.add_argument('--n_nodes', type=int, default=4, help='number of nodes per phases')
    parser.add_argument('--n_phases', type=int, default=3, help='number of phases')
    parser.add_argument('--pop_size', type=int, default=40, help='population size of networks')
    parser.add_argument('--n_gens', type=int, default=30, help='population size')
    parser.add_argument('--n_offspring', type=int, default=20, help='number of offspring created per generation')
    parser.add_argument('--proxy_scaling_factor', type=int, default=5, help='multiplier for the proxy pool size (n_offspring × factor = proxy candidates)')
    parser.add_argument('--init_channels', type=int, default=16, help='# of filters for first cell')
    parser.add_argument('--layers', type=int, default=3, help='equivalent with N = 3')
    parser.add_argument('--epochs', type=int, default=25, help='# of epochs to train during architecture search')
    parser.add_argument('--proxy_epochs', type=int, default=5, help='# of epochs to train during MOTE score proxy evaluation')
    parser.add_argument('--environment', type=str, default='laptop', help='environment the code is running in')
    parser.add_argument('--n_gpus', type=int, default=1, help='number of gpus to use for training')
    parser.add_argument('--n_cpus', type=int, default=4, help='number of cpus to use for zigzag')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--lr_init', type=float, default=0.05, help='initial learning rate')
    parser.add_argument('--pkl_path', type=str, default="", help='path to resumed population pkl')
    args = parser.parse_args()

    args.save = 'search-{}-{}-{}'.format(args.save, args.search_space, time.strftime("%Y%m%d-%H%M%S"))
    utils.create_exp_dir(args.save)

    log_format = '%(asctime)s %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format=log_format, datefmt='%m/%d %I:%M:%S %p')
    fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
    fh.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(fh)

    path = os.path.join(os.getcwd(), "complete_logging")
    if not os.path.exists(path):
        os.mkdir(path)
    logging_file = os.path.join(path, "logging.txt")

    np.random.seed(args.seed)

    with open(logging_file, 'a') as f:
        f.write("args = {}\n".format(args))

    if args.search_space == 'micro':
        n_var = int(4 * args.n_blocks * 2)
        lb = np.zeros(n_var)
        ub = np.ones(n_var)
        h = 1
        for b in range(0, n_var // 2, 4):
            ub[b] = args.n_ops - 1
            ub[b + 1] = h
            ub[b + 2] = args.n_ops - 1
            ub[b + 3] = h
            h += 1
        ub[n_var // 2:] = ub[:n_var // 2]
    elif args.search_space == 'macro':
        n_var = int(((args.n_nodes - 1) * args.n_nodes / 2 + 1) * args.n_phases)
        lb = np.zeros(n_var)
        ub = np.ones(n_var)
    else:
        raise NameError('Unknown search space type')

    # ---------------------------------------------------------
    # PERSISTENT MULTIPROCESSING SETUP
    # The same gpu_executor and cpu_executor are reused by both
    # the high-fidelity evaluator and the proxy evaluator.
    # ---------------------------------------------------------
    n_gpus = args.n_gpus
    n_cpus = args.n_cpus

    m = mp.Manager()
    gpu_queue = m.Queue()
    log_lock = m.Lock()
    for gpu_id in range(n_gpus):
        gpu_queue.put(gpu_id)

    batch_size = args.batch_size
    learning_rate = args.lr_init
    cutout_length = 16
    n_classes = 10
    img_size = 32
    dataroot = '/dev/shm/datasets' if os.path.exists('/dev/shm/datasets') else './data'

    # Create BOTH executors.
    # The GPU executor uses init_worker_data so each worker process has its DataLoaders
    # ready for both train_gpu (HF) and train_proxy (proxy) calls.
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_gpus, initializer=init_worker_data,
            initargs=(batch_size, False, cutout_length, dataroot)
    ) as gpu_executor, \
            concurrent.futures.ProcessPoolExecutor(max_workers=n_cpus) as cpu_executor:

        problem = NAS(
            n_var=n_var, n_phases=args.n_phases, search_space=args.search_space,
            n_obj=2, n_constr=0, lb=lb, ub=ub, img_size=img_size,
            init_channels=args.init_channels, layers=args.layers,
            epochs=args.epochs, proxy_epochs=args.proxy_epochs, save_dir=args.save, optim_objective=args.optim_objective,
            zigzag_directory=args.zigzag_directory, nsga_directory=args.nsga_directory,
            hardware=args.hardware, logging_file=logging_file, n_classes=n_classes,
            gpu_queue=gpu_queue, log_lock=log_lock, learning_rate=learning_rate,
            gpu_executor=gpu_executor, cpu_executor=cpu_executor, env=args.environment,
        )

        method = engine.nsganet(
            pop_size=args.pop_size,
            n_var=n_var,
            n_offsprings=args.n_offspring,
            eliminate_duplicates=True,
            # Proxy filter: each generation generates (n_offspring × proxy_scaling_factor)
            # candidates, scores them with MOTE + AUE, then keeps only the top n_offspring
            # for expensive high-fidelity evaluation.
            proxy_scaling_factor=args.proxy_scaling_factor,
        )

        termination_gens = args.n_gens

        # --- RESUME LOGIC ---
        # uncomment this to resume a search from a saved state
        # import pickle
        # from pymoo.model.individual import Individual
        # checkpoint_path = args.pkl_path
        #
        # if os.path.exists(checkpoint_path):
        #     with open(checkpoint_path, 'rb') as f:
        #         state = pickle.load(f)
        #
        #     # 1. Inject the population
        #     state['pop'].individual = Individual(rank=np.inf, crowding=-1)
        #     method.resume_pop = state['pop']
        #
        #     # 2. Update the termination criteria
        #     termination_gens = state['remaining_gens']+1
        #
        #     # 3. Synchronize your custom Problem counters so it continues naming archs correctly
        #     problem._n_evaluated = state['n_evaluated']
        #     problem._n_proxy_evaluated = state['n_evaluated'] * args.proxy_scaling_factor
        #
        #     print(f"Resuming search. Remaining gens: {termination_gens-1}. Next HF Arch ID: {problem._n_evaluated + 1}")
        # else:
        #     termination_gens = args.n_gens
        # --------------------

        res = minimize(
            problem,
            method,
            callback=do_every_generations,
            termination=('n_gen', termination_gens),  # Use the adjusted remaining generations
        )


if __name__ == "__main__":
    main()
import os
import sys

import numpy as np

# update your projecty root path before running
# sys.path.insert(0, '/apollo/lhe/nsga-imc-analog-cifar-bigger-dataset-latency')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import datetime
import torch.nn as nn
# import torch.utils
import torch.backends.cudnn as cudnn
from torch.amp import autocast
from torchinfo import summary
import torch.nn.functional as F


from misc.zigzag_imc import make_imc_mainstage
from scripts.onnx_shape import make_onnx_model, run_shape_inference
from misc.process_imc import get_zigzag_imc_parameters
from misc import utils

from models.macro_models import EvoNetwork
from models.micro_models import NetworkCIFAR as Network


import time
from search import micro_encoding
from search import macro_encoding

import torch.multiprocessing as mp

import torch._dynamo

torch._dynamo.config.recompile_limit = 2000  # Set high for NAS
torch._dynamo.config.cache_size_limit = 2000  # Allow more specialized kernels

try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

device = 'cuda'
report_freq = 50


def run_zigzag_background(onnx_inferred_path, hardware, arch_id, zigzag_results_path):
    """Helper function to run ZigZag in a separate thread/process"""
    zigzag_start = time.time()

    zigzag_engine = make_imc_mainstage(onnx_inferred_path, hardware, arch_id)
    zigzag_engine.run()

    zigzag_end = time.time()
    print(f"ZigZag took: {(zigzag_end - zigzag_start) / 60:.2f} minutes\n")
    return get_zigzag_imc_parameters(zigzag_results_path)


def train_gpu(genome, arch_id, epochs, train_queue, valid_queue, search_space='micro',
              save='arch_', expr_root='search', seed=0, gpu=0, init_channels=24,
              layers=11, auxiliary=False, drop_path_prob=0.0, learning_rate=0.2, n_classes=None):
    """Handles strictly the PyTorch training on the GPU."""
    save_pth = os.path.join(expr_root, '{}'.format(save))
    utils.create_exp_dir(save_pth)
    arch_log_path = os.path.join(save_pth, f'training_log_{arch_id}.txt')

    def log_local(msg):
        with open(arch_log_path, 'a') as f: f.write(msg + '\n')

    # Model Initialization

    if search_space == 'micro':
        genotype = micro_encoding.decode(genome)
        model = Network(init_channels, n_classes, layers, auxiliary, genotype)
        model.droprate.fill_(0.0)
    elif search_space == 'macro':
        genotype = macro_encoding.decode(genome)
        mobilenet_channels = [(32, 16), (16, 24), (24, 32), (32, 64), (64, 96), (96, 160), (160, 160)]
        model = EvoNetwork(genotype, mobilenet_channels, 10, (32, 32), decoder='inverted-residual')

    log_local(f"Genome = {genome}")
    log_local(f"Architecture = {genotype}")

    # PyTorch Setup
    torch.cuda.set_device(gpu)
    device = torch.device(f'cuda:{gpu}')
    cudnn.benchmark = False
    torch.manual_seed(seed)
    cudnn.enabled = True
    torch.cuda.manual_seed(seed)

    model = model.to(device)
    torch._dynamo.reset()

    criterion = nn.CrossEntropyLoss().to(device)
    parameters = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.SGD(parameters, learning_rate, momentum=0.9, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, int(epochs))

    train_params = {'auxiliary': auxiliary, 'auxiliary_weight': 0.4, 'grad_clip': 5, 'report_freq': 50}

    # Training Loop
    start_time = time.time()
    for epoch in range(epochs):
        model.droprate.fill_(drop_path_prob * epoch / epochs)
        train_acc, train_obj = train(train_queue, model, criterion, optimizer, train_params, device)
        log_local(f'epoch {epoch} lr {scheduler.get_last_lr()[0]} train_acc {train_acc} at {datetime.datetime.now()}')
        scheduler.step()

    # Validation
    valid_acc, valid_obj = infer(valid_queue, model, criterion, device)

    log_local(f"PyTorch Training took: {(time.time() - start_time) / 60:.2f} minutes")
    log_local(f"valid_acc = {valid_acc}")

    del model, optimizer, criterion
    # torch.cuda.empty_cache() # Optional: Keep uncommented if OOM issues arise

    return 100.0 - valid_acc


def train_proxy(genome, arch_id, epochs, train_queue, search_space='micro',
              save='arch_', expr_root='search', seed=0, gpu=0, init_channels=24,
              layers=11, auxiliary=False, drop_path_prob=0.0, learning_rate=0.2, n_classes=None):
    """Handles strictly the PyTorch training on the GPU."""
    save_pth = os.path.join(expr_root, '{}'.format(save))
    utils.create_exp_dir(save_pth)
    arch_log_path = os.path.join(save_pth, f'training_log_{arch_id}.txt')

    def log_local(msg):
        with open(arch_log_path, 'a') as f:
            f.write(msg + '\n')

    # Model Initialization

    if search_space == 'micro':
        genotype = micro_encoding.decode(genome)
        model = Network(init_channels, n_classes, layers, auxiliary, genotype)
        model.droprate.fill_(0.0)
    elif search_space == 'macro':
        genotype = macro_encoding.decode(genome)
        mobilenet_channels = [(32, 16), (16, 24), (24, 32), (32, 64), (64, 96), (96, 160), (160, 160)]
        model = EvoNetwork(genotype, mobilenet_channels, 10, (32, 32), decoder='inverted-residual')

    log_local(f"Genome = {genome}")
    log_local(f"Architecture = {genotype}")

    # PyTorch Setup
    torch.cuda.set_device(gpu)
    device = torch.device(f'cuda:{gpu}')
    cudnn.benchmark = False
    torch.manual_seed(seed)
    cudnn.enabled = True
    torch.cuda.manual_seed(seed)

    model = model.to(device)
    torch._dynamo.reset()

    criterion = nn.CrossEntropyLoss().to(device)
    parameters = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.SGD(parameters, learning_rate, momentum=0.9, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, int(epochs))

    train_params = {'auxiliary': auxiliary, 'auxiliary_weight': 0.4, 'grad_clip': 5, 'report_freq': 50}

    # ==========================================
    # MOTE STEP 1: Capture Initial Weights
    # ==========================================
    # Clone to CPU to save GPU memory during training
    initial_state_dict = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}

    # ==========================================
    # MOTE STEP 2: Training Loop & Speed Term
    # ==========================================
    start_time = time.time()
    speed_term = 0.0

    for epoch in range(epochs):
        model.droprate.fill_(drop_path_prob * epoch / epochs)

        epoch_start_time = time.time()
        train_acc, train_obj = train(train_queue, model, criterion, optimizer, train_params, device)
        epoch_end_time = time.time()

        # Calculate unit time training loss (loss / time_cost)
        t_e = epoch_end_time - epoch_start_time
        speed_term += (train_obj / t_e)

        log_local(f'epoch {epoch} lr {scheduler.get_last_lr()[0]} train_acc {train_acc} at {datetime.datetime.now()}')
        scheduler.step()

    # ==========================================
    # MOTE STEP 3: Landscape Term Calculation
    # ==========================================
    log_local("Calculating MOTE Landscape Term...")
    final_state_dict = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}
    landscape_term = 0.0
    G = 10

    for g in range(G + 1):
        alpha = g / G
        interpolated_state_dict = {}

        # θ(g) = (g/G) * θ_init + (1 - g/G) * θ_final
        for k in initial_state_dict.keys():
            if initial_state_dict[k].is_floating_point():
                interpolated_state_dict[k] = (alpha * initial_state_dict[k] + (1.0 - alpha) * final_state_dict[k]).to(device)
            else:
                # For non-floats (like BN tracking), just keep the final state
                interpolated_state_dict[k] = final_state_dict[k].to(device)

        model.load_state_dict(interpolated_state_dict)

        # Evaluate loss using your existing infer function, but only on the mini queue
        _, valid_loss = infer(train_queue, model, criterion, device)
        log_local(f'step {g} valid_loss {valid_loss} at {datetime.datetime.now()}')
        landscape_term += valid_loss

    # ==========================================
    # MOTE STEP 4: Final Estimate Calculation
    # ==========================================
    # Using Reciprocal transformation as a robust alternative to Box-Cox for isolated candidate scoring
    # mote_score = -1.0 / (landscape_term + 1e-8) - 1.0 / (speed_term + 1e-8)
    mote_score = landscape_term / (G * np.log(n_classes)) + speed_term

    log_local(f"PyTorch Training took: {(time.time() - start_time) / 60:.2f} minutes")
    log_local(f"Speed Term = {speed_term:.4f}, Landscape Term = {landscape_term:.4f}")
    log_local(f"MOTE Score = {mote_score:.4f}")

    del model, optimizer, criterion
    # torch.cuda.empty_cache() # Optional: Keep uncommented if OOM issues arise

    return mote_score


def hardware_cpu(genome, arch_id, nsga_directory, zigzag_directory, hardware, img_size, metric='energy',
                          search_space='micro', save='arch_', expr_root='search', init_channels=24, layers=11,
                          auxiliary=False, n_classes=None, environment='vsc'):
    """Handles strictly the ONNX export and ZigZag estimation on the CPU."""
    save_pth = os.path.join(expr_root, '{}'.format(save))
    utils.create_exp_dir(save_pth)
    arch_log_path = os.path.join(save_pth, f'training_log_{arch_id}.txt')

    def log_local(msg):
        with open(arch_log_path, 'a') as f: f.write(msg + '\n')

    # Model Initialization (CPU only)
    if search_space == 'micro':
        genotype = micro_encoding.decode(genome)
        model = Network(init_channels, n_classes, layers, auxiliary, genotype)
    elif search_space == 'macro':
        genotype = macro_encoding.decode(genome)
        mobilenet_channels = [(32, 16), (16, 24), (24, 32), (32, 64), (64, 96), (96, 160), (160, 160)]
        model = EvoNetwork(genotype, mobilenet_channels, 10, (32, 32), decoder='inverted-residual')

    # ONNX Export
    if environment == 'vsc':
        onnx_model_path = f"/dev/shm/nsganet_model_{arch_id}.onnx"
        onnx_inferred_path = f"/dev/shm/nsganet_model_inferred_{arch_id}.onnx"
    else:
        temp_dir = os.path.join(os.getcwd(), 'temp_onnx')
        os.makedirs(temp_dir, exist_ok=True)
        onnx_model_path = os.path.join(temp_dir, f"nsganet_model_{arch_id}.onnx")
        onnx_inferred_path = os.path.join(temp_dir, f"nsganet_model_inferred_{arch_id}.onnx")

    model_stats = summary(
        model,
        input_size=(1, 3, img_size, img_size),
        col_names=["num_params", "output_size", "mult_adds"],
        verbose=0,
        device="cpu"
    )

    n_params = model_stats.total_params / 1e6
    total_bytes = (
            model_stats.total_param_bytes +
            (model_stats.total_output_bytes * 2) +
            model_stats.total_input
    )
    n_size = total_bytes / (1024 ** 2)  # Size in MB
    n_flops = model_stats.total_mult_adds / 1e6

    log_local(f"param size = {n_params}MB")
    log_local(f"size = {n_size}MB")
    log_local(f"flops = {n_flops}")

    make_onnx_model(model, img_size, onnx_model_path)
    run_shape_inference(onnx_model_path, onnx_inferred_path)

    # Run ZigZag
    zigzag_results_path = os.path.join(nsga_directory, 'outputs')
    zigzag_energy, zigzag_latency = run_zigzag_background(onnx_inferred_path, hardware, arch_id, zigzag_results_path)

    if metric == 'energy':
        n_zigzag = zigzag_energy
    elif metric == 'latency':
        n_zigzag = zigzag_latency
    else:
        raise ValueError('metric must be either energy or latency')

    log_local(f"Zigzag result = {n_zigzag}")

    # Cleanup
    if os.path.exists(onnx_model_path): os.remove(onnx_model_path)
    if os.path.exists(onnx_inferred_path): os.remove(onnx_inferred_path)
    del model

    return n_zigzag


def hardware_proxy(genome, arch_id, hardware, img_size, search_space='micro', save='arch_', expr_root='search',
                   init_channels=24, layers=11, auxiliary=False, n_classes=None,
                   tile_h=32, tile_w=32):
    """
    Calculates the Array Utilization Efficiency (Tiled MACs) as a zero-cost
    hardware proxy for spatial architectures (Analog IMC, Digital IMC, TPU, NPU).
    This function was written with the assistance of GenAI (Gemini)
    """
    torch.set_num_threads(1)
    save_pth = os.path.join(expr_root, '{}'.format(save))
    utils.create_exp_dir(save_pth)
    arch_log_path = os.path.join(save_pth, f'training_log_{arch_id}.txt')

    def log_local(msg):
        with open(arch_log_path, 'a') as f:
            f.write(msg + '\n')

    t0 = time.time()

    # Model Initialization (CPU only)
    if search_space == 'micro':
        genotype = micro_encoding.decode(genome)
        model = Network(init_channels, n_classes, layers, auxiliary, genotype)
    elif search_space == 'macro':
        genotype = macro_encoding.decode(genome)
        mobilenet_channels = [(32, 16), (16, 24), (24, 32), (32, 64), (64, 96), (96, 160), (160, 160)]
        model = EvoNetwork(genotype, mobilenet_channels, 10, (32, 32), decoder='inverted-residual')

    t1 = time.time()
    log_local(f"Model Initialization took {t1 - t0:.2f} seconds")

    # values from the ZigZag input hardware descriptions
    is_3d = False
    if hardware == "analog":
        tile_h = 4
        tile_w = 32
    elif hardware == "digital":
        tile_h = 4
        tile_w = 32
    elif hardware == "tpu":
        tile_h = 32
        tile_w = 32
    elif hardware == "npu":
        # Enable 3D spatial mapping
        is_3d = True
        d1, d2, d3 = 32, 8, 4
        # Fallback flattened grid for non-spatial operations (Linear, Attn)
        tile_h, tile_w = 32, 32

    tiled_macs = 0.0
    actual_macs = 0.0
    hooks = []

    # 1. Forward hook to capture spatial output shapes for Conv2d, Linear, and Element-wise Attn
    def array_utilization_hook(module, input, output):
        nonlocal tiled_macs, actual_macs

        if isinstance(module, nn.Conv2d):
            M = module.out_channels
            N = (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
            out_h, out_w = output.shape[2], output.shape[3]

            layer_actual_macs = (M * N) * out_h * out_w

            if is_3d:
                tiles_d1 = np.ceil(M / d1)
                tiles_d2 = np.ceil(out_w / d2)
                tiles_d3 = np.ceil(out_h / d3)
                tiles = tiles_d1 * tiles_d2 * tiles_d3
                layer_tiled_macs = tiles * (d1 * d2 * d3) * N
            else:
                tiles = np.ceil(M / tile_h) * np.ceil(N / tile_w)
                layer_tiled_macs = tiles * (tile_h * tile_w) * out_h * out_w

            actual_macs += layer_actual_macs
            tiled_macs += layer_tiled_macs

        elif isinstance(module, nn.Linear):
            M = module.out_features
            N = module.in_features

            batch_size = input[0].numel() // N

            layer_actual_macs = batch_size * M * N

            if is_3d:
                tiles_d1 = np.ceil(M / d1)
                tiles_d2 = np.ceil(batch_size / d2)
                tiles = tiles_d1 * tiles_d2
                layer_tiled_macs = tiles * (d1 * d2 * d3) * N
            else:
                tiles = np.ceil(M / tile_h) * np.ceil(N / tile_w)
                layer_tiled_macs = batch_size * tiles * (tile_h * tile_w)

            actual_macs += layer_actual_macs
            tiled_macs += layer_tiled_macs

        elif module.__class__.__name__ == 'HydraAttentionOp':
            B, C, H, W = input[0].shape
            N_seq = H * W

            layer_actual_macs = 2 * (B * C * N_seq)

            if is_3d:
                tiles = np.ceil((B * C * N_seq) / (d1 * d2 * d3))
                layer_tiled_macs = 2 * tiles * (d1 * d2 * d3)
            else:
                tiles = np.ceil((B * C * N_seq) / (tile_h * tile_w))
                layer_tiled_macs = 2 * tiles * (tile_h * tile_w)

            actual_macs += layer_actual_macs
            tiled_macs += layer_tiled_macs

    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)) or layer.__class__.__name__ == 'HydraAttentionOp':
            hooks.append(layer.register_forward_hook(array_utilization_hook))

    # 2. Intercept functional Matrix Multiplications for Attention
    original_bmm = torch.bmm
    original_matmul = torch.matmul

    def patched_matmul(input, mat2):
        nonlocal tiled_macs, actual_macs

        if input.dim() == 1 and mat2.dim() == 1:
            M, K, N_dim = 1, input.shape[0], 1
            batch_size = 1
        elif input.dim() == 2 and mat2.dim() == 2:
            M, K = input.shape
            _, N_dim = mat2.shape
            batch_size = 1
        else:
            M = input.shape[-2] if input.dim() >= 2 else 1
            K = input.shape[-1]
            N_dim = mat2.shape[-1] if mat2.dim() >= 2 else 1

            b_shape1 = input.shape[:-2] if input.dim() > 2 else (1,)
            b_shape2 = mat2.shape[:-2] if mat2.dim() > 2 else (1,)

            batch_size = torch.broadcast_tensors(torch.empty(b_shape1), torch.empty(b_shape2))[0].numel()

        mm_actual_macs = batch_size * (M * N_dim * K)

        if is_3d:
            tiles_d1 = np.ceil(M / d1)
            tiles_d2 = np.ceil(N_dim / d2)
            tiles = batch_size * tiles_d1 * tiles_d2
            mm_tiled_macs = tiles * (d1 * d2 * d3) * K
        else:
            tiles = np.ceil(M / tile_h) * np.ceil(N_dim / tile_w)
            mm_tiled_macs = batch_size * tiles * (tile_h * tile_w) * K

        actual_macs += mm_actual_macs
        tiled_macs += mm_tiled_macs

        return original_matmul(input, mat2)

    def patched_bmm(input, mat2):
        return patched_matmul(input, mat2)

    original_sdpa = F.scaled_dot_product_attention

    def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False):
        nonlocal tiled_macs, actual_macs

        B, num_heads, N_seq, head_dim = query.shape
        _, _, _, v_dim = value.shape

        attn_actual_macs = B * num_heads * N_seq * N_seq * head_dim
        out_actual_macs = B * num_heads * N_seq * v_dim * N_seq

        actual_macs += (attn_actual_macs + out_actual_macs)

        if is_3d:
            tiles_attn_d1 = np.ceil(N_seq / d1)
            tiles_attn_d2 = np.ceil(N_seq / d2)
            attn_tiled_macs = B * num_heads * (tiles_attn_d1 * tiles_attn_d2) * (d1 * d2 * d3) * head_dim

            tiles_out_d1 = np.ceil(N_seq / d1)
            tiles_out_d2 = np.ceil(v_dim / d2)
            out_tiled_macs = B * num_heads * (tiles_out_d1 * tiles_out_d2) * (d1 * d2 * d3) * N_seq
        else:
            tiles_attn = np.ceil(N_seq / tile_h) * np.ceil(N_seq / tile_w)
            attn_tiled_macs = B * num_heads * tiles_attn * (tile_h * tile_w) * head_dim

            tiles_out = np.ceil(N_seq / tile_h) * np.ceil(v_dim / tile_w)
            out_tiled_macs = B * num_heads * tiles_out * (tile_h * tile_w) * N_seq

        tiled_macs += (attn_tiled_macs + out_tiled_macs)

        return original_sdpa(query, key, value, attn_mask, dropout_p, is_causal)

    t2 = time.time()

    # ---------------------------------------------------------
    # Trigger the hooks with a dummy forward pass
    # ---------------------------------------------------------
    model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, img_size, img_size)

        torch.bmm = patched_bmm
        torch.matmul = patched_matmul
        F.scaled_dot_product_attention = patched_sdpa
        Tensor_matmul = torch.Tensor.__matmul__
        torch.Tensor.__matmul__ = patched_matmul

        try:
            _ = model(dummy_input)
        finally:
            torch.bmm = original_bmm
            torch.matmul = original_matmul
            F.scaled_dot_product_attention = original_sdpa
            torch.Tensor.__matmul__ = Tensor_matmul

    t3 = time.time()
    log_local(f"Dummy Forward Pass took {t3 - t2:.2f} seconds")

    for h in hooks:
        h.remove()

    efficiency_ratio = actual_macs / tiled_macs if tiled_macs > 0 else 0

    log_local(f"Actual MACs = {actual_macs / 1e6:.2f} M")
    log_local(f"Tiled MACs (Hardware Footprint) = {tiled_macs / 1e6:.2f} M")
    log_local(f"Array Utilization Efficiency = {efficiency_ratio * 100:.2f}%")

    del model

    return tiled_macs


def train(train_queue, net, criterion, optimizer, params, device):
    net.train()
    # Initialize both as tensors on the device to avoid synchronization
    train_loss = torch.tensor(0.0, device=device)
    correct = torch.tensor(0, device=device)  # Accumulate on GPU
    total = 0

    for step, (inputs, targets) in enumerate(train_queue):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type='cuda', dtype=torch.bfloat16):
            outputs, outputs_aux = net(inputs)
            loss = criterion(outputs, targets)

            if params['auxiliary']:
                loss_aux = criterion(outputs_aux, targets)
                loss += params['auxiliary_weight'] * loss_aux

        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), params['grad_clip'])
        optimizer.step()

        # Accumulate metrics on GPU without blocking the CPU
        train_loss += loss.detach().float()
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum()
        total += targets.size(0)

    # Call .item() ONLY ONCE at the end of the epoch to sync results
    return 100. * correct.item() / total, (train_loss / (step + 1)).item()


def infer(valid_queue, net, criterion, device):
    net.eval()
    valid_loss = torch.tensor(0.0, device=device)
    correct = torch.tensor(0, device=device)  # Accumulate on GPU
    total = 0

    with torch.no_grad():
        for step, (inputs, targets) in enumerate(valid_queue):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs, _ = net(inputs)
                loss = criterion(outputs, targets)

            # Accumulate metrics on GPU without blocking the CPU
            valid_loss += loss.detach().float()
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum()  # NO .item() HERE
            total += targets.size(0)

    # Final sync happens here for the whole validation set
    return 100. * correct.item() / total, (valid_loss / (step + 1)).item()


# if __name__ == "__main__":
#     DARTS_V2 = [[[[3, 0], [3, 1]], [[3, 0], [3, 1]], [[3, 1], [2, 0]], [[2, 0], [5, 2]]],
#                [[[0, 0], [0, 1]], [[2, 2], [0, 1]], [[0, 0], [2, 2]], [[2, 2], [0, 1]]]]
#     start = time.time()
#     print(main(genome=DARTS_V2, arch_id=1, epochs=20, save='DARTS_V2_16', seed=1, init_channels=16, auxiliary=False,
#                cutout=False, drop_path_prob=0.0))
#     print('Time elapsed = {} mins'.format((time.time() - start)/60))
#     # start = time.time()
#     # print(main(genome=DARTS_V2, epochs=20, save='DARTS_V2_32', seed=1, init_channels=32))
#     # print('Time elapsed = {} mins'.format((time.time() - start) / 60))


import os
import torch
import torchvision
import torchvision.datasets as datasets
from torchvision.transforms import v2
from torch.utils.data import DataLoader, Subset
from filelock import FileLock
import torch.nn.functional as F
import numpy as np

# Assuming misc.utils exists in your project
from misc import utils


def _get_multi_proxy_indices(train_subset, base_eval_dataset, fractions=None, beta=0.9):
    """
    Calculates entropy ONCE and extracts multiple tail-end proxy datasets simultaneously.
    Returns a list of absolute index lists corresponding to the requested fractions.
    """
    if fractions is None:
        fractions = [0.04, 0.008]
    print(f"\n--- Distilling Datasets to {fractions} using Tail-End Selection ---")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Scout Model Initialization
    scout_model = torchvision.models.resnet18(num_classes=10)

    checkpoint_path = 'search/datasets/scout_resnet18_cifar10.pth'
    if os.path.exists(checkpoint_path):
        scout_model.load_state_dict(torch.load(checkpoint_path))
    else:
        fallback_path = 'scout_resnet18_cifar10.pth'
        if os.path.exists(fallback_path):
            scout_model.load_state_dict(torch.load(fallback_path))
        else:
            print(f"⚠️ WARNING: Scout model not found at {checkpoint_path}. Using random initialization.")

    scout_model = scout_model.to(device)
    scout_model.eval()

    eval_loader = DataLoader(base_eval_dataset, batch_size=128, shuffle=False, num_workers=4)

    entropies = []
    labels = []

    print("Scoring data entropy (this only happens once)...")
    with torch.no_grad():
        for inputs, targets in eval_loader:
            inputs = inputs.to(device)
            logits = scout_model(inputs)
            probs = F.softmax(logits, dim=1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

            entropies.extend(entropy.cpu().tolist())
            labels.extend(targets.tolist())

    entropies = np.array(entropies)
    labels = np.array(labels)

    results = {frac: [] for frac in fractions}
    num_classes = 10

    print(f"Extracting subsets...")
    for c in range(num_classes):
        c_idx = np.where(labels == c)[0]
        c_entropies = entropies[c_idx]

        # Sort indices by entropy (ascending: easiest first)
        sorted_c_idx_relative = np.argsort(c_entropies)
        sorted_c_idx = c_idx[sorted_c_idx_relative]

        # Extract for each requested fraction
        for frac in fractions:
            k = int(len(c_idx) * frac)
            num_easy = int(k * beta)
            num_hard = k - num_easy

            easy_indices = sorted_c_idx[:num_easy]
            hard_indices = sorted_c_idx[-num_hard:] if num_hard > 0 else []

            results[frac].extend(easy_indices)
            results[frac].extend(hard_indices)

    # Shuffle and map to absolute indices for each fraction
    final_results = []
    for frac in fractions:
        np.random.shuffle(results[frac])

        # Safely handle both Subsets and full Datasets
        absolute_indices = [
            train_subset.indices[i] if isinstance(train_subset, Subset) else i
            for i in results[frac]
        ]

        final_results.append(absolute_indices)
        print(f" -> {frac * 100}% Distillation complete: {len(absolute_indices)} images.")

    print()
    return final_results


def get_data_loaders(batch_size, cutout=False, cutout_length=16, dataroot='./data', train_workers=6, valid_workers=2):
    CIFAR_MEAN = [0.49139968, 0.48215827, 0.44653124]
    CIFAR_STD = [0.24703233, 0.24348505, 0.26158768]

    # Standard augmentations optimized with v2
    augment_list = [
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ]

    if cutout:
        augment_list.append(utils.Cutout(cutout_length))

    augment_list.append(v2.Normalize(CIFAR_MEAN, CIFAR_STD))
    train_transform = v2.Compose(augment_list)

    # Clean transform for validation/testing AND accurate entropy scoring
    valid_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(CIFAR_MEAN, CIFAR_STD)
    ])

    os.makedirs(dataroot, exist_ok=True)
    with FileLock(os.path.join(dataroot, "cifar10_download.lock")):
        cifar_trainset = datasets.CIFAR10(root=dataroot, train=True, download=True, transform=train_transform)
        # Load a clean version of the full trainset solely for entropy scoring
        cifar_trainset_clean = datasets.CIFAR10(root=dataroot, train=True, download=True, transform=valid_transform)
        # Full 10,000 image test set
        cifar_testset = datasets.CIFAR10(root=dataroot, train=False, download=True, transform=valid_transform)

    # ---------------------------------------------------------------------------------
    # Distillation: 10% (5000 images) for full train, 2% (1000 images) for proxy
    # Evaluated across the entire 50,000 image training dataset.
    # ---------------------------------------------------------------------------------
    hf_indices, proxy_indices = _get_multi_proxy_indices(
        train_subset=cifar_trainset,
        base_eval_dataset=cifar_trainset_clean,
        fractions=[0.103, 0.0206],  # to get a full batch
        beta=0.9
    )

    hf_train_part = Subset(cifar_trainset, hf_indices)
    proxy_train_part = Subset(cifar_trainset, proxy_indices)

    # 1. The Proxy Loader: Extremely fast
    proxy_train_dataloader = DataLoader(
        proxy_train_part,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=valid_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # 2. The Full HF Loader: 10x faster than base
    full_train_dataloader = DataLoader(
        hf_train_part,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=train_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # 3. The Valid Loader: Unseen test data (10,000 images)
    test_dataloader = DataLoader(
        cifar_testset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=valid_workers,
        pin_memory=True,
        persistent_workers=True
    )

    return proxy_train_dataloader, full_train_dataloader, test_dataloader


def main():
    proxy, train, test = get_data_loaders(1024)

    print("\n--- Final Loader Sanity Check ---")
    train_features, train_labels = next(iter(train))
    print(f"Full Train feature batch shape: {train_features.shape}")
    print(f"Total batches in full train queue: {len(train)}")

    proxy_features, proxy_labels = next(iter(proxy))
    print(f"Proxy feature batch shape: {proxy_features.shape}")
    print(f"Total batches in proxy train queue: {len(proxy)}")

    test_features, test_labels = next(iter(test))
    print(f"Test feature batch shape: {test_features.shape}")
    print(f"Total batches in test queue: {len(test)}")

    print("Finished main")


if __name__ == "__main__":
    main()
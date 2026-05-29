import os

import torch
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from filelock import FileLock
from torch.utils.data import DataLoader, Subset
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
        fractions = [0.10, 0.02]
    print(f"\n--- Distilling Datasets to {fractions} using Tail-End Selection ---")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Scout Model Initialization
    scout_model = torchvision.models.resnet18(num_classes=10)
    scout_model.load_state_dict(torch.load('search/datasets/scout_resnet18_eurosat.pth'))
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

    # Prepare a dictionary to hold the selected indices for each fraction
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
        absolute_indices = [train_subset.indices[i] for i in results[frac]]
        final_results.append(absolute_indices)
        print(f" -> {frac * 100}% Distillation complete: {len(absolute_indices)} images.")

    print()
    return final_results


def get_data_loaders(batch_size, cutout=False, cutout_length=16, dataroot='./data', train_workers=4, valid_workers=1):
    EUROSAT_MEAN = [0.3444, 0.3803, 0.407]
    EUROSAT_STD = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor()
    ])

    if cutout:
        train_transform.transforms.append(utils.Cutout(cutout_length))

    train_transform.transforms.append(transforms.Normalize(EUROSAT_MEAN, EUROSAT_STD))

    valid_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(EUROSAT_MEAN, EUROSAT_STD),
    ])

    os.makedirs(dataroot, exist_ok=True)  # Ensure the base directory exists
    with FileLock(os.path.join(dataroot, "eurosat_download.lock")):
        eurosat_trainset = datasets.EuroSAT(root=dataroot, download=True, transform=train_transform)
        eurosat_testset = datasets.EuroSAT(root=dataroot, download=True, transform=valid_transform)

    total_len = len(eurosat_trainset)
    len_train = int(0.8 * total_len)
    len_test = total_len - len_train

    fixed_generator = torch.Generator().manual_seed(1)

    train_part = torch.utils.data.random_split(eurosat_trainset, [len_train, len_test], generator=fixed_generator)[0]
    test_part = torch.utils.data.random_split(eurosat_testset, [len_train, len_test], generator=fixed_generator)[1]
    train_part_for_scoring = Subset(eurosat_testset, train_part.indices)

    # ---------------------------------------------------------------------------------
    # THE FIX: Execute dataset distillation ONCE to retrieve both the 10% and 2% subsets
    # ---------------------------------------------------------------------------------
    hf_indices, proxy_indices = _get_multi_proxy_indices(
        train_subset=train_part,
        base_eval_dataset=train_part_for_scoring,
        fractions=[0.10, 0.02],  # HF = 10%, Proxy = 2%
        beta=0.9
    )

    hf_train_part = Subset(eurosat_trainset, hf_indices)
    proxy_train_part = Subset(eurosat_trainset, proxy_indices)

    # 1. The Proxy Loader: Extremely fast (2%), persistent
    proxy_train_dataloader = DataLoader(
        proxy_train_part,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=valid_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # 2. The Full HF Loader: 10x faster than before (10%), non-persistent
    full_train_dataloader = DataLoader(
        hf_train_part,  # <--- Now uses the 10% subset instead of 100%
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=train_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # 3. The Valid Loader: Unseen test data
    valid_dataloader = DataLoader(
        test_part,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=valid_workers,
        pin_memory=True,
        persistent_workers=True
    )

    return proxy_train_dataloader, full_train_dataloader, valid_dataloader


def main():
    proxy, train, test = get_data_loaders(32)
    train_features, train_labels = next(iter(train))
    print(f"Feature batch shape: {train_features.shape}")
    print(f"Labels batch shape: {train_labels.shape}")
    print(f"Total batches in proxy train queue: {len(train)}")
    print("Finished main")


if __name__ == "__main__":
    main()
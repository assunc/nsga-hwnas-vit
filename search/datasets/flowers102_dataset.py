import os
import numpy as np
import torch
import torchvision
import torchvision.datasets as datasets
from torchvision.transforms import v2
import torch.nn.functional as F
from filelock import FileLock
from torch.utils.data import DataLoader, Subset, Dataset
from tqdm import tqdm

# Assuming misc.utils exists in your project
from misc import utils


class CachedFlowersDataset(Dataset):
    """
    Fix 1: In-Memory Cache Wrapper.
    Reads and decodes JPEGs from disk ONCE, applies the base resize (80x80),
    and keeps them in RAM. Applies heavy augmentations dynamically on-the-fly.
    """

    def __init__(self, base_dataset, base_transform, augment_transform):
        self.augment_transform = augment_transform
        self.cached_images = []
        self.labels = []

        print("\nCaching Flowers102 dataset into RAM (eliminating disk I/O)...")
        for i in tqdm(range(len(base_dataset))):
            img, label = base_dataset[i]
            # Apply the base resize once and store it
            if base_transform:
                img = base_transform(img)
            self.cached_images.append(img)
            self.labels.append(label)

    def __len__(self):
        return len(self.cached_images)

    def __getitem__(self, idx):
        img = self.cached_images[idx]
        label = self.labels[idx]

        # Apply the random augmentations on the fly purely in memory
        if self.augment_transform:
            img = self.augment_transform(img)

        return img, label


def _get_flowers_proxy_indices(train_subset, base_eval_dataset):
    """
    Calculates entropy ONCE and extracts a 408-image subset (4 images per class)
    for the LF Proxy. 3 lowest-entropy (easy) and 1 highest-entropy (hard) per class.
    """
    print(f"\n--- Distilling Flowers102 to 4 images per class (3 easy, 1 hard) ---")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Scout Model Initialization
    scout_model = torchvision.models.resnet18(num_classes=102)

    checkpoint_path = 'search/datasets/scout_resnet18_flowers102.pth'
    if os.path.exists(checkpoint_path):
        scout_model.load_state_dict(torch.load(checkpoint_path))
    else:
        print(f"⚠️ WARNING: Scout model {checkpoint_path} not found.")
        print(
            "Using randomly initialized ResNet18 for entropy scoring. For best results, train a quick scout model first.")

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

    num_classes = 102
    proxy_indices = []

    print(f"Extracting subsets...")
    for c in range(num_classes):
        c_idx = np.where(labels == c)[0]
        c_entropies = entropies[c_idx]

        # Sort indices by entropy (ascending: easiest first)
        sorted_c_idx_relative = np.argsort(c_entropies)
        sorted_c_idx = c_idx[sorted_c_idx_relative]

        # Tail-end selection: 3 easiest, 1 hardest
        easy_indices = sorted_c_idx[:3]
        hard_indices = sorted_c_idx[-1:] if len(sorted_c_idx) > 3 else []

        proxy_indices.extend(easy_indices)
        proxy_indices.extend(hard_indices)

    # Shuffle the proxy indices
    np.random.shuffle(proxy_indices)

    # Map back to absolute indices
    absolute_proxy_indices = [
        train_subset.indices[i] if isinstance(train_subset, Subset) else i
        for i in proxy_indices
    ]

    print(f" -> Distillation complete: {len(absolute_proxy_indices)} images extracted.")
    print()
    return absolute_proxy_indices


def get_data_loaders(batch_size, cutout=False, cutout_length=56, dataroot='./data', train_workers=4, valid_workers=1):
    FLOWERS_MEAN = [0.485, 0.456, 0.406]
    FLOWERS_STD = [0.229, 0.224, 0.225]

    # 1. Base Transform: Applied ONCE to Raw JPEGs and cached in RAM
    base_transform = v2.Compose([
        v2.Resize(80, antialias=True)
    ])

    # 2. Augment Transform: Applied in-memory dynamically
    # Mathematically equivalent to your working pipeline, but using optimized V2 calls.
    augment_list = [
        v2.RandomRotation(15),
        v2.CenterCrop(72),
        v2.RandomResizedCrop(64, antialias=True),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),  # V2's ToTensor equivalent
    ]

    if cutout:
        augment_list.append(utils.Cutout(cutout_length))

    # Leaving Normalization on the CPU as requested
    augment_list.append(v2.Normalize(FLOWERS_MEAN, FLOWERS_STD))

    augment_transform = v2.Compose(augment_list)

    # Clean transform for validation/testing AND for accurate entropy scoring
    valid_transform = v2.Compose([
        v2.Resize(64, antialias=True),
        v2.CenterCrop(64),
        v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
        v2.Normalize(FLOWERS_MEAN, FLOWERS_STD)
    ])

    os.makedirs(dataroot, exist_ok=True)
    with FileLock(os.path.join(dataroot, "flowers102_download.lock")):
        # Load Raw dataset (no transforms yet) to feed into the Cache
        raw_trainset = datasets.Flowers102(root=dataroot, split='train', download=True)

        # The 1020-image training split (cached & augmented)
        flowers_trainset = CachedFlowersDataset(raw_trainset, base_transform, augment_transform)

        # The same 1020-image split but without augmentations (for clean entropy scoring)
        flowers_trainset_for_scoring = datasets.Flowers102(root=dataroot, split='train', download=True,
                                                           transform=valid_transform)

        # The 6149-image test split (used as validation here)
        flowers_testset = datasets.Flowers102(root=dataroot, split='test', download=True, transform=valid_transform)

    # ---------------------------------------------------------------------------------
    # Distillation: Extract the 408-image proxy dataset
    # ---------------------------------------------------------------------------------
    proxy_indices = _get_flowers_proxy_indices(
        train_subset=flowers_trainset,
        base_eval_dataset=flowers_trainset_for_scoring
    )

    proxy_train_part = Subset(flowers_trainset, proxy_indices)

    # HF Train Part is the ENTIRE 1020 image dataset. Do not reduce this further.
    hf_train_part = flowers_trainset

    # 1. The Proxy Loader: Extremely fast (408 images)
    proxy_train_dataloader = DataLoader(
        proxy_train_part,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=train_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # 2. The Full HF Loader: 1020 images
    full_train_dataloader = DataLoader(
        hf_train_part,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=train_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # 3. The Valid Loader: Unseen test data (6149 images)
    valid_dataloader = DataLoader(
        flowers_testset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=valid_workers,
        pin_memory=True,
        persistent_workers=True
    )

    return proxy_train_dataloader, full_train_dataloader, valid_dataloader


def unnormalize_and_plot(images, title="Images"):
    import matplotlib.pyplot as plt
    """Helper function to un-normalize and plot a batch of tensors."""
    img_grid = torchvision.utils.make_grid(images[:16], nrow=4)

    np_img = img_grid.numpy()
    np_img = np.transpose(np_img, (1, 2, 0))

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np_img = std * np_img + mean

    np_img = np.clip(np_img, 0, 1)

    plt.figure(figsize=(6, 6))
    plt.imshow(np_img)
    plt.title(title)
    plt.axis('off')
    plt.show()


def main():
    # Adjusted to catch the three returned loaders instead of two
    proxy, train, test = get_data_loaders(32)

    # Grab one batch from the proxy set
    proxy_features, proxy_labels = next(iter(proxy))
    print(f"Proxy feature batch shape: {proxy_features.shape}")
    print(f"Total batches in proxy train queue: {len(proxy)}")

    # Grab one batch from the training set
    train_features, train_labels = next(iter(train))
    print(f"Train feature batch shape: {train_features.shape}")
    print(f"Total batches in full train queue: {len(train)}")
    unnormalize_and_plot(train_features, "Training Set Batch (Augmented)")

    # Grab one batch from the validation/test set
    test_features, test_labels = next(iter(test))
    print(f"Test feature batch shape: {test_features.shape}")
    unnormalize_and_plot(test_features, "Test Set Batch (Clean)")

    print("Finished main")


if __name__ == "__main__":
    main()
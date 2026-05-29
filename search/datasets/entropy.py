import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from torchvision.models import resnet18


def calculate_and_plot_entropy(model_path, batch_size=256):
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load the Dataset (CIFAR-10 Training Set)
    # We use basic transforms here since we just want to evaluate the raw images
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    # shuffle=False is crucial so the entropy scores map back to the correct original images
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # 3. Load the Model
    # Assuming standard ResNet18 modified for 10 classes
    model = resnet18(num_classes=10)

    print(f"Loading weights from {model_path}...")
    # Map location ensures it loads cleanly even if moved between GPU/CPU
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()  # CRITICAL: turn off dropout and batchnorm updates

    # 4. Calculate Entropy
    all_entropies = []

    print("Calculating entropy across the dataset...")
    with torch.no_grad():
        for inputs, _ in tqdm(dataloader):
            inputs = inputs.to(device)

            # Get raw logits
            logits = model(inputs)

            # Convert to probabilities using Softmax
            probs = F.softmax(logits, dim=1)

            # Calculate Entropy: -sum(p * log(p))
            # We add 1e-10 to the probabilities before taking the log to prevent log(0) yielding NaN
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)

            all_entropies.extend(entropy.cpu().numpy())

    all_entropies = np.array(all_entropies)

    # 5. Calculate helpful thresholds (e.g., top 10% hardest, bottom 10% easiest)
    easy_threshold = np.percentile(all_entropies, 10)  # 10th percentile
    hard_threshold = np.percentile(all_entropies, 90)  # 90th percentile

    # 6. Plot the Histogram
    plt.figure(figsize=(10, 6))

    # Plot the main distribution
    plt.hist(all_entropies, bins=100, color='skyblue', edgecolor='black', alpha=0.7)

    # Add vertical lines for our thresholds
    plt.axvline(easy_threshold, color='green', linestyle='dashed', linewidth=2,
                label=f'Easy Threshold (10%): {easy_threshold:.3f}')
    plt.axvline(hard_threshold, color='red', linestyle='dashed', linewidth=2,
                label=f'Hard Threshold (90%): {hard_threshold:.3f}')

    # Formatting
    plt.title('Scout Model Entropy Distribution (CIFAR-10)', fontsize=14, pad=15)
    plt.xlabel('Entropy Score (Higher = Harder / More Uncertain)', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.show()

    # Return the array just in case you want to assign it back to the dataset immediately
    return all_entropies


if __name__ == '__main__':
    # Point this to your saved checkpoint
    model_checkpoint = 'scout_resnet18_cifar10.pth'
    entropies = calculate_and_plot_entropy(model_checkpoint)
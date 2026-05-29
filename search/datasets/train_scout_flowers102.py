import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.datasets as datasets
from torchvision.transforms import v2
from torch.utils.data import DataLoader


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}...")

    # --- 1. Setup Data ---
    FLOWERS_MEAN = [0.485, 0.456, 0.406]
    FLOWERS_STD = [0.229, 0.224, 0.225]
    dataroot = '../data'

    # Aggressive augmentations for the tiny 10-image-per-class training split
    train_transform = v2.Compose([
        v2.Resize(80, antialias=True),
        v2.RandomRotation(15),
        v2.CenterCrop(72),
        v2.RandomResizedCrop(64),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.ToTensor(),
        v2.Normalize(FLOWERS_MEAN, FLOWERS_STD)
    ])

    valid_transform = v2.Compose([
        v2.Resize(64),
        v2.CenterCrop(64),
        v2.ToTensor(),
        v2.Normalize(FLOWERS_MEAN, FLOWERS_STD),
    ])

    # Flowers102 handles splits natively via the 'split' argument
    train_dataset = datasets.Flowers102(root=dataroot, split='train', download=True, transform=train_transform)
    valid_dataset = datasets.Flowers102(root=dataroot, split='test', download=True, transform=valid_transform)

    # Lowered batch size to 64 to ensure enough gradient updates per epoch (1020 / 64 ≈ 16 batches)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    # --- 2. Setup Model ---
    # Flowers102 has 102 classes
    model = torchvision.models.resnet18(num_classes=102).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Increased T_max to match the new epoch count
    epochs = 100
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # --- 3. Training Loop ---
    best_acc = 0.0
    save_path = 'scout_resnet18_flowers102.pth'

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, total = 0.0, 0, 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()

        scheduler.step()

        # Validation phase
        model.eval()
        valid_loss, valid_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in valid_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                valid_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                valid_correct += predicted.eq(targets).sum().item()

        val_acc = 100. * valid_correct / val_total
        print(f"Epoch {epoch + 1:03d}/{epochs} | "
              f"Train Loss: {train_loss / len(train_loader):.3f} | Train Acc: {100. * train_correct / total:.2f}% | "
              f"Val Loss: {valid_loss / len(valid_loader):.3f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            print(f"--> New best validation accuracy ({best_acc:.2f}%). Saving model...")
            torch.save(model.state_dict(), save_path)

    print(f"\nTraining complete. Best model saved to {save_path}")


if __name__ == "__main__":
    main()
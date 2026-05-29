import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}...")

    # --- 1. Setup Data ---
    EUROSAT_MEAN = [0.3444, 0.3803, 0.407]
    EUROSAT_STD = [0.229, 0.224, 0.225]
    dataroot = '../data'

    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(EUROSAT_MEAN, EUROSAT_STD)
    ])

    valid_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(EUROSAT_MEAN, EUROSAT_STD),
    ])

    eurosat_trainset = datasets.EuroSAT(root=dataroot, download=True, transform=train_transform)
    eurosat_testset = datasets.EuroSAT(root=dataroot, download=True, transform=valid_transform)

    total_len = len(eurosat_trainset)
    len_train = int(0.8 * total_len)
    len_test = total_len - len_train

    fixed_generator = torch.Generator().manual_seed(1)
    train_part = torch.utils.data.random_split(eurosat_trainset, [len_train, len_test], generator=fixed_generator)[0]
    test_part = torch.utils.data.random_split(eurosat_testset, [len_train, len_test], generator=fixed_generator)[1]

    train_loader = DataLoader(train_part, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(test_part, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    # --- 2. Setup Model ---
    model = torchvision.models.resnet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    # --- 3. Training Loop ---
    epochs = 50
    best_acc = 0.0
    save_path = 'scout_resnet18_eurosat.pth'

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
        print(f"Epoch {epoch + 1:02d}/{epochs} | "
              f"Train Loss: {train_loss / len(train_loader):.3f} | Train Acc: {100. * train_correct / total:.2f}% | "
              f"Val Loss: {valid_loss / len(valid_loader):.3f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            print(f"--> New best validation accuracy ({best_acc:.2f}%). Saving model...")
            torch.save(model.state_dict(), save_path)

    print(f"\nTraining complete. Best model saved to {save_path}")


if __name__ == "__main__":
    main()
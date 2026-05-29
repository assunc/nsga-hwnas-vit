import torch
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor,Resize
from torch.utils.data import DataLoader
from torchvision.transforms import Compose
import matplotlib.pyplot as plt

def get_data_loaders():
    train_path = r'/apollo/lhe/collision_dataset/train'
    test_path = r'/apollo/lhe/collision_dataset/test'
    #train_path = r"C:\Users\lotte\Documents\collison_correct_format\train"
    #test_path = r"C:\Users\lotte\Documents\collison_correct_format\test"

    transforms = Compose([Resize(size=(32,32)),ToTensor()])
    print("Starting train dataset...")
    train_data = ImageFolder(root = train_path, transform = transforms)
    print("Finished train dataset!")
    print("Starting test dataset...")
    test_data = ImageFolder(root = test_path, transform = transforms)
    print("Finished test dataset!")
    print("Starting train dataloader...")
    train_dataloader = DataLoader(train_data, batch_size=250, shuffle=True,drop_last=True)
    print("Finished train dataloader!")
    print("Starting test dataloader...")
    test_dataloader = DataLoader(test_data, batch_size=250, shuffle=True,drop_last=True)
    print("Finished test dataloader!")
    #train_features, train_labels = next(iter(train_dataloader))
    # print(f"Feature batch shape: {train_features.size()}")
    # print(f"Labels batch shape: {train_labels.size()}")
    # print(train_labels)
    return train_dataloader,test_dataloader

if __name__ == "__main__":
    train_loader, test_loader = get_data_loaders()
    for train_images, train_labels in train_loader:
        sample_image = train_images[0]
        sample_label = train_labels[0]
        print("Sample image: " + str(sample_image))
        print("Sample label: " + sample_label)

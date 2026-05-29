import torch
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor,Resize
from torch.utils.data import DataLoader
from torchvision.transforms import Compose
import matplotlib.pyplot as plt

def get_data_loaders():
    train_path = r'/apollo/lhe/steering_flowers/train'
    test_path = r'/apollo/lhe/steering_flowers/test'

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
# for i in range(25):
#     img = train_features[i]
#     label = train_labels[i]
#     plt.imshow(img.permute(1,2,0))
#     plt.show()
#     print(f"Label: {label}")
# if __name__ == '__main__':
#     train_dataloader,test_dataloader = get_data_loaders()
#     train_features, train_labels = next(iter(train_dataloader))
#     print(train_features,train_labels)
#     print("Finished main")

from voc_data import VOCFormatDetectionDataSet
from torch.utils.data import DataLoader
from torchvision.transforms import Compose,Resize,ToTensor

def get_object_detection_loaders(data_root):
    transforms = Compose([Resize(size=(32,32)),ToTensor()])
    train_set = VOCFormatDetectionDataSet(root=data_root,image_set="trainval",transform=transforms)
    test_set = VOCFormatDetectionDataSet(root=data_root,image_set="test",transform=transforms)
    train_loader = DataLoader(train_set, batch_size=2, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=2, shuffle=True)
    data,labels = next(iter(train_loader))
    print(data,labels)
    print("Finished main")

if __name__ == '__main__':
    data_root = r'C:\Users\lotte\Documents\magics_flowers_voc'
    get_object_detection_loaders(data_root)

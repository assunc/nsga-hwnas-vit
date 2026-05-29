from flower_data_set import get_data_loaders

if __name__ == '__main__':
    train_dataloader,test_dataloader = get_data_loaders()
    train_features, train_labels = next(iter(train_dataloader))
    print("Finished main")

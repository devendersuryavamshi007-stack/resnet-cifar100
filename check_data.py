from dataset import get_cifar100_loaders

def main():
    train_loader, test_loader = get_cifar100_loaders(batch_size=4)

    images, labels = next(iter(train_loader))

    print("Batch shape:", images.shape)
    print("Labels:", labels)

if __name__ == "__main__":
    main()


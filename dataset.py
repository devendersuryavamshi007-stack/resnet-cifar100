import torch
import torchvision
import torchvision.transforms as transforms
# CIFAR-100 normalization stats
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)
def get_train_transforms():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
    ])
def get_test_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
    ])
def get_cifar100_loaders(batch_size=128, num_workers=0):
    
    train_set = torchvision.datasets.CIFAR100(
        root="./data",
        train=True,
        download=True,
        transform=get_train_transforms()
    )

    test_set = torchvision.datasets.CIFAR100(
        root="./data",
        train=False,
        download=True,
        transform=get_test_transforms()
    )

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import get_cifar100_loaders
from model import ResNet18
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

def get_model():
    model = ResNet18()
    return model.to(device)
criterion = nn.CrossEntropyLoss()
def get_optimizer(model, lr=0.1):
    return optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=5e-4
    )
def train_one_epoch(model, loader, criterion, optimizer, scheduler, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(loader, desc=f"Epoch {epoch}")

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        loop.set_postfix(
            loss=running_loss / (total + 1e-8),
            acc=100. * correct / total
        )

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc
def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    val_loss = running_loss / len(loader)
    val_acc = 100. * correct / total

    return val_loss, val_acc
def main():
    # Hyperparameters
    batch_size = 128
    epochs = 100
    max_lr = 0.1

    # Load data
    train_loader, test_loader = get_cifar100_loaders(
        batch_size=batch_size,
        num_workers=2
    )

    # Model, loss, optimizer
    model = get_model()
    optimizer = get_optimizer(model, lr=max_lr)

    # One Cycle Scheduler
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader)
    )

    best_acc = 0.0

    with open("logs.md", "w") as f:
        f.write("# Training Logs (CIFAR-100 ResNet)\n\n")

    for epoch in range(1, epochs + 1):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, epoch
        )

        val_loss, val_acc = validate(model, test_loader, criterion)

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                model.state_dict(),
                "checkpoints/best_resnet_cifar100.pth"
            )

        # Log results to markdown
        with open("logs.md", "a") as f:
            f.write(f"## Epoch {epoch}\n")
            f.write(f"- Train Loss: {train_loss:.4f}\n")
            f.write(f"- Train Acc: {train_acc:.2f}%\n")
            f.write(f"- Val Loss: {val_loss:.4f}\n")
            f.write(f"- Val Acc: {val_acc:.2f}%\n")
            f.write(f"- Best Val Acc: {best_acc:.2f}%\n\n")

        print(
            f"Epoch {epoch}: "
            f"Train Acc {train_acc:.2f}% | Val Acc {val_acc:.2f}% | Best {best_acc:.2f}%"
        )

    print("Training finished!")
if __name__ == "__main__":
    main()

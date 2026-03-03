import torch
from model import ResNet18

model = ResNet18()

x = torch.randn(1, 3, 32, 32)
y = model(x)

print("Output shape:", y.shape)

import torch

print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

x = torch.randn(2,3,32,32)
print("Tensor:", x.shape)

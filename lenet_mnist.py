import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Converts PIL image -> Tensor in range [0,1]
transform = transforms.ToTensor()

# Download MNIST training data (only happens once, then it's cached locally)
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform) 
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")

image, label = train_dataset[0]
print(f"Image shape: {image.shape}")  # [1, 28, 28] -> 1 channel, 28x28 pixels
print(f"Label: {label}")              # the digit this image represents (0-9)

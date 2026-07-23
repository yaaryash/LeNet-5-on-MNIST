# LeNet-5 on MNIST (PyTorch)

## Overview

This project is a practice implementation of the classic LeNet-5 convolutional neural network using PyTorch.

The goal is to understand the complete deep learning workflow from scratch, including:
- Loading datasets
- Building a CNN
- Training the network
- Evaluating performance
- Saving trained models

This project serves as preparation for reproducing more advanced research papers such as ResNet.

## Paper Reference

**Gradient-Based Learning Applied to Document Recognition**
Y. LeCun, L. Bottou, Y. Bengio, P. Haffner — *Proceedings of the IEEE*, 1998
[Paper PDF](https://github.com/tpn/pdfs/blob/master/Gradient-Based%20Learning%20Applied%20to%20Document%20Recognition%20(Lecun98).pdf)

## Features
- Load the MNIST handwritten digit dataset
- Implement LeNet-5 from scratch
- Train using PyTorch
- Evaluate on the test dataset
- Save the trained model

## Project Structure
```
lenet-mnist-practice/
│── data/
│── lenet_mnist.py
│── requirements.txt
│── README.md
│── .gitignore

```

## Installation
```bash
pip install -r requirements.txt
```

## Run
```bash
python lenet_mnist.py
```

## Dataset

MNIST contains:
- 60,000 training images
- 10,000 testing images

Each image is 1 × 28 × 28, representing grayscale handwritten digits from 0–9.

## Technologies Used
- Python
- PyTorch
- Torchvision
- Matplotlib

## Current Progress
- [x] Loaded MNIST dataset
- [x] Explored tensor shapes
- [x] Implement LeNet-5 architecture
- [x] Build training loop
- [x] Evaluate model
- [x] Save trained weights

## Results

- Test Accuracy: 98.90%
- Training Loss: 0.0485 (final epoch)
- Epochs: 5
- Optimizer: Adam (lr=0.001)
- Loss function: CrossEntropyLoss:

## What I Learned
- Working with tensors
- Dataset loading using TorchVision
- Understanding image dimensions (Channels × Height × Width)
- Data preprocessing using transforms
- Preparing datasets for CNN training
- Building a CNN architecture with Conv2D, pooling, and fully connected layers
- Writing a full training loop (forward pass, loss, backpropagation, optimizer step)
- Evaluating a trained model on unseen test data
- Saving trained model weights for reuse

## Future Improvements
- Add GPU training support
- Plot training/validation curves
- Save checkpoints
- Experiment with different optimizers

## Next Project

Reproduce the ResNet paper on CIFAR-10 and deploy the trained model using FastAPI.
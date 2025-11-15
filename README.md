# Neural Network Autoencoder

A simple implementation of a neural network autoencoder using NumPy to compress and reconstruct 8-dimensional one-hot encoded vectors through a 3-neuron bottleneck layer.

## Overview

This project demonstrates how an autoencoder can learn to compress information by reducing 8 dimensions down to 3 neurons in the hidden layer, then reconstructing the original 8-dimensional output.

**Network Topology**: 8 → 3 → 8

## Features

- **Pure NumPy Implementation**: No deep learning frameworks required
- **Backpropagation from Scratch**: Manual implementation of gradient descent
- **Performance Evaluation**: Comprehensive hyperparameter tuning system
- **Visualization Tools**: Heatmaps and loss curves for analysis

## Quick Start

### Train and Test

```python
python neural_network.py
```

This will:
1. Initialize a neural network with topology [8, 3, 8]
2. Train on 8 one-hot encoded vectors
3. Predict the class of a test input

### Evaluate Performance

```python
python evaluation.py
```

This will:
- Test multiple combinations of epochs, learning rates, and weight scales
- Generate accuracy heatmaps for each learning rate
- Plot loss curves for all configurations
- Save visualizations as PNG files

## How It Works

**Input**: One-hot encoded vector (e.g., `[1,0,0,0,0,0,0,0]`)  
**Hidden Layer**: Compresses to 3 neurons (information bottleneck)  
**Output**: Reconstructs the original 8-dimensional vector

The network learns to encode the identity of each input in just 3 neurons, then decode it back to the original representation.

## Configuration

```python
nn = NeuralNetwork(
    topology=[8, 3, 8],      # Network structure
    epochs=400,               # Training iterations
    learning_rate=0.07,       # Learning rate
    weight_scale=1            # Initial weight scale
)
```

## Evaluation Results

The evaluation script tests:
- **Epochs**: 3000, 5000, 7000, 10000
- **Learning Rates**: 0.03, 0.05, 0.07, 0.1
- **Weight Scales**: 0.2, 0.5, 0.7, 1.0

**Output Files**:
- `heatmaps_by_lr.png` - Accuracy heatmaps for each learning rate
- `loss_curves_all.png` - Combined loss curves for all configurations

## Example Usage

```python
from neural_network import NeuralNetwork
import numpy as np

# Create and train network
nn = NeuralNetwork([8, 3, 8], epochs=5000, learning_rate=0.07)
nn.train()

# Test with one-hot vectors
identity_matrix = np.eye(8)
for i in range(8):
    prediction = nn.forward(identity_matrix[i])
    print(f"Input: {identity_matrix[i]}")
    print(f"Output: {prediction}")
    print(f"Predicted class: {np.argmax(prediction)}\n")
```

## Requirements

```bash
pip install numpy matplotlib
```

## Project Structure

```
neural-network-autoencoder/
├── neural_network.py    # Core neural network implementation
├── evaluation.py        # Performance evaluation script
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## Key Concepts

- **Autoencoder**: Neural network that learns to compress and reconstruct data
- **Bottleneck Layer**: Hidden layer with fewer neurons than input/output
- **Sigmoid Activation**: Smooth activation function for non-linearity
- **Mean Squared Error**: Loss function measuring reconstruction accuracy
- **Backpropagation**: Algorithm for computing gradients and updating weights

## Performance Metrics

The evaluation measures:
- **Accuracy**: Percentage of correctly classified inputs
- **MSE (Mean Squared Error)**: Average reconstruction error
- **Training Time**: Computational efficiency

Perfect accuracy (100%) indicates the network successfully learned to compress and reconstruct all 8 one-hot vectors.

## License

This project is for educational purposes.

---

*A simple demonstration of neural network fundamentals using pure NumPy*

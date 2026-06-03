# Multi-Layer Perceptron (MLP)

A Python implementation of a Multi-Layer Perceptron neural network with support for multiple activation functions and optimized training routines.

## Overview

This project provides a flexible implementation of MLPs for classification tasks, with a focus on the MNIST dataset. It includes both a standard implementation and an optimized version for improved performance.

## Features

- Multiple activation functions: Sigmoid, ReLU, and Tanh
- Configurable network architecture
- Adjustable learning rate
- Support for MNIST dataset handling
- Both standard and optimized implementations
- Training validation and testing splits

## Files

- `MLP.py`: Standard implementation of the Multi-Layer Perceptron
- `MLP_optimized.py`: Optimized version with enhanced performance
- `MnistDataset.py`: MNIST dataset loading and preprocessing utilities

## Requirements

- NumPy
- TensorFlow/Keras (for MNIST dataset)
- Matplotlib (for visualization)

## Installation

Install the required dependencies:

```bash
pip install numpy tensorflow matplotlib
```

## Usage

Basic example of creating and training an MLP:

```python
from MLP import MultiLayerPerceptron, ReLU

mlp = MultiLayerPerceptron(
    layer_sizes=[784, 128, 64, 10],
    activation=ReLU(),
    learning_rate=0.1
)

# Train your network with training data
mlp.fit(X_train, y_train, epochs=100)

# Make predictions
predictions = mlp.predict(X_test)
```

## Activation Functions

- **Sigmoid**: Good for binary classification and output layers
- **ReLU**: Recommended for hidden layers, prevents vanishing gradient problem
- **Tanh**: Similar to Sigmoid but with output range [-1, 1]

## Results

The network achieves strong performance on the MNIST dataset. Below is a visualization of the training results:

![MNIST Results](pictures/mnist_val_predictions.png)

![MNIST Results](pictures/mnist_test_predictions.png)

## License

This project is licensed under the MIT License. See the LICENSE file for details.
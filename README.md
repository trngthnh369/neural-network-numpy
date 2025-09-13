# Neural Network from Scratch with NumPy

A professional implementation of a multi-layer neural network built from scratch using only NumPy. This project demonstrates the fundamental concepts of deep learning including forward propagation, backward propagation, and gradient descent optimization.

## Table of Contents

- [Features](#features)
- [Mathematical Foundations](#mathematical-foundations)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [API Reference](#api-reference)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Pure NumPy Implementation**: No deep learning frameworks - educational and transparent
- **Modular Architecture**: Clean, professional code structure with separate modules
- **Configurable Network**: Support for arbitrary number of hidden layers
- **Multiple Activations**: ReLU for hidden layers, Softmax for output layer
- **MNIST Ready**: Built-in MNIST dataset loading and preprocessing
- **Comprehensive Documentation**: Full mathematical derivations and code documentation
- **Training Utilities**: Cost plotting, accuracy calculation, and progress monitoring

## Mathematical Foundations

### Forward Propagation

For each layer $l$, the forward propagation follows:

**Linear Transformation:**
$$\mathbf{Z}^{(l)} = \mathbf{W}^{(l)}\mathbf{A}^{(l-1)} + \mathbf{b}^{(l)}$$

**Activation Functions:**

- **ReLU (Hidden Layers):**
$$\text{ReLU}(z) = \max(0, z)$$

- **Softmax (Output Layer):**
$$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}$$

Where:
- $\mathbf{W}^{(l)} \in \mathbb{R}^{d^{(l)} \times d^{(l-1)}}$: Weight matrix for layer $l$
- $\mathbf{b}^{(l)} \in \mathbb{R}^{d^{(l)} \times 1}$: Bias vector for layer $l$
- $\mathbf{A}^{(l-1)}$: Activations from previous layer
- $C$: Number of classes

### Cost Function

**Categorical Cross-Entropy Loss:**
$$J(\mathbf{W}) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{j=1}^{C} y^{(i)}_j \log(\hat{y}^{(i)}_j)$$

Where:
- $m$: Number of training examples
- $C$: Number of classes
- $y^{(i)}_j$: True label (one-hot encoded)
- $\hat{y}^{(i)}_j$: Predicted probability

### Backward Propagation

**Output Layer (Softmax):**
$$\mathbf{E}^{(L)} = \hat{\mathbf{Y}} - \mathbf{Y}$$

**Hidden Layers (ReLU):**
$$\mathbf{E}^{(l)} = d\mathbf{A}^{(l)} \odot f'(\mathbf{Z}^{(l)})$$

Where $f'(\mathbf{Z}^{(l)})$ is the ReLU derivative:
$$f'(z) = \begin{cases} 
1 & \text{if } z > 0 \\
0 & \text{if } z \leq 0 
\end{cases}$$

**Gradient Calculations:**

$$\frac{\partial J}{\partial \mathbf{W}^{(l)}} = \frac{1}{m} \mathbf{E}^{(l)} \mathbf{A}^{(l-1)T}$$

$$\frac{\partial J}{\partial \mathbf{b}^{(l)}} = \frac{1}{m} \sum_{i=1}^{m} \mathbf{E}^{(l)(i)}$$

$$\frac{\partial J}{\partial \mathbf{A}^{(l-1)}} = \mathbf{W}^{(l)T} \mathbf{E}^{(l)}$$

### Parameter Updates

**Gradient Descent:**
$\mathbf{W}^{(l)} := \mathbf{W}^{(l)} - \alpha \frac{\partial J}{\partial \mathbf{W}^{(l)}}$

$\mathbf{b}^{(l)} := \mathbf{b}^{(l)} - \alpha \frac{\partial J}{\partial \mathbf{b}^{(l)}}$

Where $\alpha$ is the learning rate.

## Project Structure

```
neural-network-numpy/
├── neural_network/
│   ├── __init__.py
│   └── core/
│       ├── __init__.py
│       ├── network.py      # Main NeuralNetwork class
│       ├── layers.py       # Layer operations (forward/backward)
│       └── utils.py        # Utility functions
├── examples/
│   ├── mnist_example.py    # Basic MNIST example
│   └── advanced_example.py # Advanced usage examples
├── tests/
│   ├── __init__.py
│   └── test_network.py     # Comprehensive unit tests
├── requirements.txt        # Dependencies
├── setup.py               # Package installation script
├── MANIFEST.in            # Package manifest
├── LICENSE                # MIT license
├── .gitignore            # Git ignore file
└── README.md             # Comprehensive documentation
```

## Installation

### Prerequisites

- Python 3.7 or higher
- NumPy
- Matplotlib (for plotting)
- TensorFlow (for MNIST dataset loading)

### Clone and Install

```bash
# Clone the repository
git clone https://github.com/trngthnh369/neural-network-numpy.git
cd neural-network-numpy

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

## Quick Start

Here's a simple example to get you started:

```python
from neural_network import NeuralNetwork
from neural_network.core.utils import load_mnist_data

# Load MNIST dataset
X_train, y_train, X_test, y_test = load_mnist_data()

# Create neural network
# Architecture: 784 -> 256 -> 128 -> 10
model = NeuralNetwork(layer_dims=(784, 256, 128, 10))

# Train the model
model.fit(
    X_train=X_train,
    y_train=y_train,
    X_val=X_test,
    y_val=y_test,
    epochs=200,
    learning_rate=0.1
)

# Make predictions
predictions = model.predict(X_test.T)
accuracy = model.calculate_accuracy(X_test.T, y_test)
print(f"Test Accuracy: {accuracy:.4f}")
```

## Usage Examples

### Running the MNIST Example

```bash
# Navigate to the project directory
cd neural-network-numpy

# Run the MNIST example
python examples/mnist_example.py
```

### Custom Dataset Training

```python
import numpy as np
from neural_network import NeuralNetwork
from neural_network.core.utils import one_hot

# Prepare your data
X_train = np.random.randn(1000, 20)  # 1000 samples, 20 features
y_train = np.random.randint(0, 3, 1000)  # 3 classes

# Create and train model
model = NeuralNetwork(layer_dims=(20, 64, 32, 3))
model.fit(X_train, y_train, epochs=100, learning_rate=0.01)

# Evaluate
predictions = model.predict(X_train.T)
accuracy = model.calculate_accuracy(X_train.T, y_train)
print(f"Training Accuracy: {accuracy:.4f}")
```

### Customizing Training Parameters

```python
# Advanced training with validation
model = NeuralNetwork(layer_dims=(784, 512, 256, 128, 10))

model.fit(
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    epochs=500,
    learning_rate=0.05,
    print_cost=True  # Print progress every 50 epochs
)

# Plot training cost
from neural_network.core.utils import plot_cost
plot_cost(model.costs, "Training Loss Over Time")
```

## API Reference

### NeuralNetwork Class

#### Constructor
```python
NeuralNetwork(layer_dims)
```
- `layer_dims`: tuple of integers specifying the dimensions of each layer

#### Methods

**`fit(X_train, y_train, X_val=None, y_val=None, epochs=250, learning_rate=0.1, print_cost=True)`**
- Train the neural network
- Returns: self (trained model)

**`predict(X)`**
- Make predictions on input data
- Returns: numpy array of predicted class labels

**`calculate_accuracy(X, y)`**
- Calculate accuracy on given dataset
- Returns: float accuracy score

**`forward_propagation(X)`**
- Perform forward pass through the network
- Returns: (final_output, caches)

**`backward_propagation(AL, Y, caches)`**
- Perform backward pass and compute gradients
- Returns: dictionary of gradients

### Utility Functions

**`load_mnist_data()`**
- Load and preprocess MNIST dataset
- Returns: (X_train, y_train, X_test, y_test)

**`one_hot(y, num_classes)`**
- Convert labels to one-hot encoding
- Returns: one-hot encoded array

**`flatten_images(images)`**
- Flatten image arrays
- Returns: flattened array

**`normalize_images(images)`**
- Normalize pixel values to [0, 1]
- Returns: normalized array

**`plot_cost(costs, title)`**
- Plot training cost curve
- Displays matplotlib plot

## Mathematical Implementation Details

### Layer Dimensions

For a 3-layer network (2 hidden + 1 output):

- **Layer 1:** $\mathbf{W}^{(1)} \in \mathbb{R}^{d^{(1)} \times n}$, $\mathbf{b}^{(1)} \in \mathbb{R}^{d^{(1)} \times 1}$
- **Layer 2:** $\mathbf{W}^{(2)} \in \mathbb{R}^{d^{(2)} \times d^{(1)}}$, $\mathbf{b}^{(2)} \in \mathbb{R}^{d^{(2)} \times 1}$
- **Layer 3:** $\mathbf{W}^{(3)} \in \mathbb{R}^{c \times d^{(2)}}$, $\mathbf{b}^{(3)} \in \mathbb{R}^{c \times 1}$

Where:
- $n$: Input dimension
- $d^{(1)}, d^{(2)}$: Hidden layer dimensions
- $c$: Number of output classes

### Numerical Stability

The implementation includes several numerical stability improvements:

1. **Softmax Overflow Prevention:**
   ```python
   exp_scores = np.exp(Z - np.max(Z, axis=0, keepdims=True))
   ```

2. **Cross-Entropy Clipping:**
   ```python
   Y_hat = np.clip(Y_hat, 1e-15, 1 - 1e-15)
   ```

3. **Weight Initialization:**
   ```python
   W = np.random.randn(n_out, n_in) * 0.01
   ```

## Performance Benchmarks

On MNIST dataset (60,000 training samples):

| Architecture | Epochs | Learning Rate | Train Acc | Test Acc | Training Time |
|--------------|--------|---------------|-----------|----------|---------------|
| 784-256-128-10 | 300 | 0.1 | 99.8% | 97.2% | ~15 min |
| 784-512-256-10 | 300 | 0.1 | 99.9% | 97.8% | ~25 min |
| 784-128-64-10  | 300 | 0.1 | 99.5% | 96.5% | ~8 min |

*Tested on Intel i7-8750H CPU*

## Contributing

We welcome contributions! Here's how to get started:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and add tests
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/neural-network-numpy.git
cd neural-network-numpy

# Create development environment
python -m venv dev-env
source dev-env/bin/activate

# Install in development mode with test dependencies
pip install -e .[dev]

# Run tests
python -m pytest tests/

# Run linting
flake8 neural_network/
```

## Testing

Run the test suite:

```bash
python -m pytest tests/ -v
```

Run specific test:

```bash
python -m pytest tests/test_network.py::test_forward_propagation -v
```

## Troubleshooting

### Common Issues

1. **Memory Error**: Reduce batch size or network dimensions
2. **Slow Training**: Consider using smaller learning rates or fewer epochs
3. **Poor Accuracy**: Try different architectures or learning rates

### Performance Tips

1. Use appropriate learning rates (0.01 - 0.1 typically work well)
2. Normalize input data
3. Try different network architectures
4. Monitor both training and validation accuracy

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{neural_network_numpy,
  author = {Truong Thinh Nguyen},
  title = {Neural Network from Scratch with NumPy},
  url = {https://github.com/trngthnh369/neural-network-numpy},
  year = {2024}
}
```

## Contact

**Author:** Truong Thinh Nguyen  
**Email:** truongthinhnguyen30303@gmail.com  
**GitHub:** [@trngthnh369](https://github.com/trngthnh369)

## Acknowledgments

- Inspired by Andrew Ng's Deep Learning Specialization
- MNIST dataset provided by Yann LeCun et al.
- Mathematical formulations based on classical neural network theory


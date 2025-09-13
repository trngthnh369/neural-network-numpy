"""
MNIST Classification Example

This script demonstrates how to use the neural network package
to train a model on the MNIST digit classification dataset.
"""

import sys
import os

# Add parent directory to path to import neural_network
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from neural_network import NeuralNetwork
from neural_network.core.utils import load_mnist_data, plot_cost
import numpy as np


def main():
    """
    Main function to train and evaluate the neural network on MNIST.
    """
    print("Loading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_mnist_data()
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")
    
    # Define network architecture
    # Input: 784 (28x28 flattened images)
    # Hidden layers: 256, 128 neurons with ReLU activation
    # Output: 10 classes with Softmax activation
    layer_dims = (784, 512, 256, 10)
    
    print(f"\nInitializing neural network with architecture: {layer_dims}")
    
    # Create and train the model
    model = NeuralNetwork(layer_dims)
    
    print("\nStarting training...")
    model.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_test,
        y_val=y_test,
        epochs=100,
        learning_rate=0.1,
        print_cost=True
    )
    
    # Evaluate the model
    print("\nEvaluating model...")
    train_accuracy = model.calculate_accuracy(X_train.T, y_train)
    test_accuracy = model.calculate_accuracy(X_test.T, y_test)
    
    print(f"Final Training Accuracy: {train_accuracy:.4f}")
    print(f"Final Test Accuracy: {test_accuracy:.4f}")
    
    # Plot training cost
    print("\nPlotting training cost...")
    plot_cost(model.costs, "Neural Network Training Cost")
    
    # Make some predictions
    print("\nMaking predictions on first 10 test samples...")
    predictions = model.predict(X_test[:10].T)
    actual = y_test[:10]
    
    print("Predictions:", predictions)
    print("Actual:     ", actual)
    print("Correct:    ", predictions == actual)


if __name__ == "__main__":
    main()
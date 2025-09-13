"""
Neural Network Core Module

This module contains the main NeuralNetwork class and related functions
for model initialization, training, and evaluation.
"""

import numpy as np
from .layers import linear_activation_forward, linear_activation_backward
from .utils import compute_cost


class NeuralNetwork:
    """
    A multi-layer neural network implementation with configurable architecture.
    """
    
    def __init__(self, layer_dims):
        """
        Initialize neural network with given layer dimensions.
        
        Args:
            layer_dims: list/tuple of integers, dimensions of each layer
                       Example: (784, 256, 128, 10) for MNIST classification
        """
        self.layer_dims = layer_dims
        self.parameters = self._initialize_parameters()
        self.costs = []
        
    def _initialize_parameters(self):
        """
        Initialize parameters for neural network layers.
        
        Returns:
            parameters: dictionary containing initialized weights and biases
        """
        np.random.seed(42)
        parameters = {}
        L = len(self.layer_dims)
        
        for l in range(1, L):
            parameters[f'W{l}'] = np.random.randn(self.layer_dims[l], 
                                                 self.layer_dims[l-1]) * 0.01
            parameters[f'b{l}'] = np.zeros((self.layer_dims[l], 1))
            
        return parameters
    
    def forward_propagation(self, X):
        """
        Implement forward propagation.
        
        Args:
            X: input data of shape (n_features, n_examples)
        
        Returns:
            AL: final layer output (predictions)
            caches: list of caches from each layer
        """
        caches = []
        A = X
        L = len(self.parameters) // 2
        
        # Forward propagation through hidden layers (ReLU)
        for l in range(1, L):
            A_prev = A
            A, cache = linear_activation_forward(
                A_prev, 
                self.parameters[f'W{l}'],
                self.parameters[f'b{l}'],
                activation="relu"
            )
            caches.append(cache)
        
        # Forward propagation through output layer (Softmax)
        AL, cache = linear_activation_forward(
            A,
            self.parameters[f'W{L}'],
            self.parameters[f'b{L}'],
            activation="softmax"
        )
        caches.append(cache)
        
        return AL, caches
    
    def backward_propagation(self, AL, Y, caches):
        """
        Implement backward propagation.
        
        Args:
            AL: probability vector, output of forward propagation
            Y: true labels (one-hot encoded)
            caches: list of caches from forward propagation
        
        Returns:
            grads: dictionary with gradients
        """
        grads = {}
        L = len(caches)
        Y = Y.reshape(AL.shape)
        
        # Initialize backward propagation
        dAL = AL - Y
        
        # Lth layer gradients (Softmax -> Linear)
        current_cache = caches[L-1]
        grads[f"dA{L-1}"], grads[f"dW{L}"], grads[f"db{L}"] = \
            linear_activation_backward(dAL, current_cache, "softmax")
        
        # Loop from l=L-2 to l=0
        for l in reversed(range(L-1)):
            current_cache = caches[l]
            dA_prev_temp, dW_temp, db_temp = \
                linear_activation_backward(grads[f"dA{l+1}"], current_cache, "relu")
            grads[f"dA{l}"] = dA_prev_temp
            grads[f"dW{l+1}"] = dW_temp
            grads[f"db{l+1}"] = db_temp
        
        return grads
    
    def update_parameters(self, grads, learning_rate):
        """
        Update parameters using gradient descent.
        
        Args:
            grads: dictionary containing gradients
            learning_rate: learning rate for gradient descent
        """
        L = len(self.parameters) // 2
        
        for l in range(1, L + 1):
            self.parameters[f"W{l}"] -= learning_rate * grads[f"dW{l}"]
            self.parameters[f"b{l}"] -= learning_rate * grads[f"db{l}"]
    
    def predict(self, X):
        """
        Make predictions using trained model.
        
        Args:
            X: input data of shape (n_features, n_examples)
        
        Returns:
            predictions: predicted class labels
        """
        AL, _ = self.forward_propagation(X)
        predictions = np.argmax(AL, axis=0)
        return predictions
    
    def calculate_accuracy(self, X, y):
        """
        Calculate accuracy of the model.
        
        Args:
            X: input data of shape (n_features, n_examples)
            y: true labels (not one-hot encoded)
        
        Returns:
            accuracy: float, accuracy score
        """
        predictions = self.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, 
            epochs=250, learning_rate=0.1, print_cost=True):
        """
        Train the neural network.
        
        Args:
            X_train: training data of shape (n_examples, n_features)
            y_train: training labels
            X_val: validation data (optional)
            y_val: validation labels (optional)
            epochs: number of training epochs
            learning_rate: learning rate for gradient descent
            print_cost: whether to print cost during training
        
        Returns:
            self: returns the trained model
        """
        from .utils import one_hot
        
        # Transpose X for matrix operations (features, examples)
        X_train = X_train.T
        y_train_onehot = one_hot(y_train, self.layer_dims[-1]).T
        
        if X_val is not None:
            X_val = X_val.T
        
        self.costs = []
        
        for epoch in range(epochs):
            # Forward propagation
            AL, caches = self.forward_propagation(X_train)
            
            # Compute cost
            cost = compute_cost(AL, y_train_onehot)
            
            # Backward propagation
            grads = self.backward_propagation(AL, y_train_onehot, caches)
            
            # Update parameters
            self.update_parameters(grads, learning_rate)
            
            # Record cost
            self.costs.append(cost)
            
            # Print progress
            if print_cost and (epoch + 1) % 50 == 0:
                train_acc = self.calculate_accuracy(X_train, y_train)
                val_acc = None
                if X_val is not None and y_val is not None:
                    val_acc = self.calculate_accuracy(X_val, y_val)
                
                print(f"Epoch {epoch + 1}: Cost: {cost:.4f}, "
                      f"Train Acc: {train_acc:.4f}", end="")
                if val_acc is not None:
                    print(f", Val Acc: {val_acc:.4f}")
                else:
                    print()
        
        return self
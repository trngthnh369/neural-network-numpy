"""
Neural Network Layers Module

This module contains implementations of linear and activation layers
for the neural network.
"""

import numpy as np


def linear_forward(A_prev, W, b):
    """
    Implement linear forward propagation.
    
    Args:
        A_prev: numpy array of shape (size of previous layer, number of examples)
                Output of previous layer
        W: numpy array of shape (size of current layer, size of previous layer)
           Weight matrix of current layer
        b: numpy array of shape (size of current layer, 1)
           Bias vector of current layer
    
    Returns:
        Z: numpy array of shape (size of current layer, number of examples)
           Output of linear transformation (input for activation function)
        cache: python tuple containing (A_prev, W, b)
               Stored for backward propagation
    """
    Z = np.dot(W, A_prev) + b
    cache = (A_prev, W, b)
    return Z, cache


def linear_backward(dZ, cache):
    """
    Implement linear backward propagation.
    
    Args:
        dZ: numpy array of shape (size of current layer, number of examples)
            Gradient of cost with respect to linear output of current layer
        cache: tuple containing (A_prev, W, b) from forward propagation
    
    Returns:
        dA_prev: numpy array of shape (size of previous layer, number of examples)
                 Gradient of cost with respect to activation of previous layer
        dW: numpy array of shape (size of current layer, size of previous layer)
            Gradient of cost with respect to W
        db: numpy array of shape (size of current layer, 1)
            Gradient of cost with respect to b
    """
    A_prev, W, b = cache
    m = A_prev.shape[1]
    
    dW = (1/m) * np.dot(dZ, A_prev.T)
    db = (1/m) * np.sum(dZ, axis=1, keepdims=True)
    dA_prev = np.dot(W.T, dZ)
    
    return dA_prev, dW, db


def linear_activation_forward(A_prev, W, b, activation):
    """
    Implement forward propagation for LINEAR->ACTIVATION layer.
    
    Args:
        A_prev: activations from previous layer
        W: weights matrix
        b: bias vector
        activation: string, activation function ("relu" or "softmax")
    
    Returns:
        A: output of activation function
        cache: tuple (linear_cache, activation_cache)
    """
    if activation == "relu":
        Z, linear_cache = linear_forward(A_prev, W, b)
        A, activation_cache = relu(Z)
    elif activation == "softmax":
        Z, linear_cache = linear_forward(A_prev, W, b)
        A, activation_cache = softmax(Z)
    
    cache = (linear_cache, activation_cache)
    return A, cache


def linear_activation_backward(dA, cache, activation):
    """
    Implement backward propagation for LINEAR->ACTIVATION layer.
    
    Args:
        dA: post-activation gradient for current layer
        cache: tuple (linear_cache, activation_cache)
        activation: string, activation function ("relu")
    
    Returns:
        dA_prev: gradient of cost with respect to activation of previous layer
        dW: gradient of cost with respect to W
        db: gradient of cost with respect to b
    """
    linear_cache, activation_cache = cache
    
    if activation == "relu":
        dZ = relu_backward(dA, activation_cache)
    elif activation == "softmax":
        # For softmax, dZ is computed outside this function
        dZ = dA
    
    dA_prev, dW, db = linear_backward(dZ, linear_cache)
    return dA_prev, dW, db


def relu(Z):
    """
    Implement ReLU activation function.
    
    Args:
        Z: numpy array, output of linear layer
    
    Returns:
        A: output of ReLU
        cache: returns Z for backward propagation
    """
    A = np.maximum(0, Z)
    cache = Z
    return A, cache


def relu_derivative(Z):
    """
    Compute derivative of ReLU.
    
    Args:
        Z: numpy array, input to ReLU
    
    Returns:
        Z_grad: gradient of ReLU with respect to Z
    """
    Z_grad = np.where(Z > 0, 1, 0)
    return Z_grad


def relu_backward(dA, cache):
    """
    Implement backward propagation for ReLU.
    
    Args:
        dA: post-activation gradient
        cache: Z values stored during forward propagation
    
    Returns:
        dZ: gradient of cost with respect to Z
    """
    Z = cache
    dZ = dA * relu_derivative(Z)
    return dZ


def softmax(Z):
    """
    Implement softmax activation function.
    
    Args:
        Z: numpy array of shape (number of classes, number of examples)
    
    Returns:
        A: softmax output
        cache: returns Z for backward propagation
    """
    # Subtract max to prevent overflow
    exp_scores = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    A = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)
    cache = Z
    return A, cache
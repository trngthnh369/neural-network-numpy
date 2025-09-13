"""
Utility Functions Module

This module contains helper functions for data preprocessing,
cost computation, and other utilities.
"""

import numpy as np


def one_hot(y, num_classes):
    """
    Convert labels to one-hot encoded format.
    
    Args:
        y: numpy array of shape (batch_size,)
           Label values
        num_classes: int, number of classes
    
    Returns:
        y_one_hot: numpy array of shape (batch_size, num_classes)
                   One-hot encoded labels
    """
    y_one_hot = np.squeeze(np.eye(num_classes)[y.reshape(-1)])
    return y_one_hot


def flatten_images(images):
    """
    Flatten images from (batch_size, width, height) to (batch_size, width*height).
    
    Args:
        images: numpy array of shape (batch_size, width, height)
    
    Returns:
        flattened_images: numpy array of shape (batch_size, width*height)
    """
    flattened_images = np.reshape(images, (images.shape[0], -1))
    return flattened_images


def normalize_images(images):
    """
    Normalize image pixel values to range [0, 1].
    
    Args:
        images: numpy array, image data with pixel values in range [0, 255]
    
    Returns:
        normalized_images: numpy array, normalized image data in range [0, 1]
    """
    normalized_images = images / 255.0
    return normalized_images


def compute_cost(Y_hat, Y):
    """
    Compute categorical cross-entropy cost.
    
    Args:
        Y_hat: numpy array of shape (num_classes, num_examples)
               Predicted probabilities from softmax
        Y: numpy array of shape (num_classes, num_examples)
           True labels (one-hot encoded)
    
    Returns:
        cost: float, cross-entropy cost
    """
    m = Y.shape[1]
    
    # Clip predictions to prevent log(0)
    Y_hat = np.clip(Y_hat, 1e-15, 1 - 1e-15)
    
    # Compute cross-entropy cost
    cost = -np.sum(Y * np.log(Y_hat), axis=0)
    
    # Average over all examples
    cost = np.mean(cost)
    
    return cost


def shuffle_data(X, y, seed=None):
    """
    Shuffle training data.
    
    Args:
        X: numpy array, features
        y: numpy array, labels
        seed: int, random seed for reproducibility
    
    Returns:
        X_shuffled: shuffled features
        y_shuffled: shuffled labels
    """
    if seed is not None:
        np.random.seed(seed)
    
    indices = np.random.permutation(X.shape[0])
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    return X_shuffled, y_shuffled


def create_mini_batches(X, y, batch_size, seed=None):
    """
    Create mini-batches from training data.
    
    Args:
        X: numpy array of shape (m, n_features), training examples
        y: numpy array of shape (m,), training labels
        batch_size: int, size of mini-batches
        seed: int, random seed for reproducibility
    
    Returns:
        mini_batches: list of tuples (mini_batch_X, mini_batch_y)
    """
    m = X.shape[0]
    mini_batches = []
    
    # Shuffle the data
    X_shuffled, y_shuffled = shuffle_data(X, y, seed)
    
    # Partition into complete mini-batches
    num_complete_batches = m // batch_size
    
    for k in range(num_complete_batches):
        mini_batch_X = X_shuffled[k * batch_size : (k + 1) * batch_size]
        mini_batch_y = y_shuffled[k * batch_size : (k + 1) * batch_size]
        mini_batch = (mini_batch_X, mini_batch_y)
        mini_batches.append(mini_batch)
    
    # Handle remaining examples if they don't form a complete mini-batch
    if m % batch_size != 0:
        mini_batch_X = X_shuffled[num_complete_batches * batch_size : m]
        mini_batch_y = y_shuffled[num_complete_batches * batch_size : m]
        mini_batch = (mini_batch_X, mini_batch_y)
        mini_batches.append(mini_batch)
    
    return mini_batches


def plot_cost(costs, title="Training Cost"):
    """
    Plot the training cost curve.
    
    Args:
        costs: list of cost values during training
        title: string, title for the plot
    """
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.plot(costs)
        plt.title(title)
        plt.xlabel('Epochs')
        plt.ylabel('Cost')
        plt.grid(True)
        plt.show()
    except ImportError:
        print("matplotlib not installed. Cannot plot cost curve.")
        print(f"Final cost: {costs[-1]:.4f}")


def load_mnist_data():
    """
    Load and preprocess MNIST dataset.
    
    Returns:
        tuple: (X_train, y_train, X_test, y_test)
               All data is preprocessed (flattened and normalized)
    """
    try:
        import tensorflow as tf
        
        # Load MNIST data
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
        
        # Preprocess the data
        X_train = flatten_images(X_train)
        X_test = flatten_images(X_test)
        X_train = normalize_images(X_train)
        X_test = normalize_images(X_test)
        
        return X_train, y_train, X_test, y_test
        
    except ImportError:
        raise ImportError("TensorFlow is required to load MNIST dataset. "
                         "Please install it with: pip install tensorflow")
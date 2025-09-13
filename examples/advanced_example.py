"""
Advanced Neural Network Usage Example

This script demonstrates advanced features like:
- Custom data preparation
- Different network architectures
- Training monitoring
- Model evaluation
"""

import sys
import os
import numpy as np

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from neural_network import NeuralNetwork
from neural_network.core.utils import (
    load_mnist_data, 
    plot_cost, 
    create_mini_batches,
    shuffle_data
)


def compare_architectures():
    """
    Compare different neural network architectures on MNIST.
    """
    print("Loading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_mnist_data()
    
    # Reduce dataset size for faster training in this example
    X_train = X_train[:10000]
    y_train = y_train[:10000]
    
    architectures = [
        (784, 128, 10),           # Simple 1 hidden layer
        (784, 256, 10),           # Larger 1 hidden layer
        (784, 256, 128, 10),      # 2 hidden layers
        (784, 512, 256, 128, 10), # 3 hidden layers
    ]
    
    results = {}
    
    for arch in architectures:
        print(f"\nTraining architecture: {arch}")
        
        model = NeuralNetwork(arch)
        
        model.fit(
            X_train=X_train,
            y_train=y_train,
            X_val=X_test,
            y_val=y_test,
            epochs=100,
            learning_rate=0.1,
            print_cost=False
        )
        
        train_acc = model.calculate_accuracy(X_train.T, y_train)
        test_acc = model.calculate_accuracy(X_test.T, y_test)
        final_cost = model.costs[-1]
        
        results[arch] = {
            'train_acc': train_acc,
            'test_acc': test_acc,
            'final_cost': final_cost,
            'costs': model.costs
        }
        
        print(f"Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}, Final Cost: {final_cost:.4f}")
    
    # Find best architecture
    best_arch = max(results.keys(), key=lambda x: results[x]['test_acc'])
    print(f"\nBest architecture: {best_arch}")
    print(f"Best test accuracy: {results[best_arch]['test_acc']:.4f}")
    
    return results


def learning_rate_experiment():
    """
    Experiment with different learning rates.
    """
    print("\n" + "="*50)
    print("LEARNING RATE EXPERIMENT")
    print("="*50)
    
    X_train, y_train, X_test, y_test = load_mnist_data()
    
    # Use smaller dataset for faster experimentation
    X_train = X_train[:5000]
    y_train = y_train[:5000]
    
    learning_rates = [0.01, 0.05, 0.1, 0.2, 0.5]
    results = {}
    
    for lr in learning_rates:
        print(f"\nTesting learning rate: {lr}")
        
        model = NeuralNetwork((784, 256, 128, 10))
        
        model.fit(
            X_train=X_train,
            y_train=y_train,
            epochs=50,
            learning_rate=lr,
            print_cost=False
        )
        
        final_acc = model.calculate_accuracy(X_train.T, y_train)
        final_cost = model.costs[-1]
        
        results[lr] = {
            'accuracy': final_acc,
            'final_cost': final_cost,
            'costs': model.costs
        }
        
        print(f"Final accuracy: {final_acc:.4f}, Final cost: {final_cost:.4f}")
    
    # Find best learning rate
    best_lr = max(results.keys(), key=lambda x: results[x]['accuracy'])
    print(f"\nBest learning rate: {best_lr}")
    print(f"Best accuracy: {results[best_lr]['accuracy']:.4f}")
    
    return results


def custom_dataset_example():
    """
    Example with custom synthetic dataset.
    """
    print("\n" + "="*50)
    print("CUSTOM DATASET EXAMPLE")
    print("="*50)
    
    # Generate synthetic dataset
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    n_classes = 4
    
    # Generate random features
    X = np.random.randn(n_samples, n_features)
    
    # Create non-linear decision boundaries
    y = np.zeros(n_samples)
    for i in range(n_samples):
        if X[i, 0] > 0 and X[i, 1] > 0:
            y[i] = 0
        elif X[i, 0] > 0 and X[i, 1] <= 0:
            y[i] = 1
        elif X[i, 0] <= 0 and X[i, 1] > 0:
            y[i] = 2
        else:
            y[i] = 3
    
    # Add some noise
    noise_indices = np.random.choice(n_samples, size=int(0.1 * n_samples), replace=False)
    y[noise_indices] = np.random.randint(0, n_classes, size=len(noise_indices))
    
    print(f"Generated dataset: {X.shape[0]} samples, {X.shape[1]} features, {n_classes} classes")
    
    # Split data
    split_idx = int(0.8 * n_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Train model
    model = NeuralNetwork((n_features, 64, 32, n_classes))
    
    print("Training on custom dataset...")
    model.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_test,
        y_val=y_test,
        epochs=200,
        learning_rate=0.1,
        print_cost=True
    )
    
    # Evaluate
    train_acc = model.calculate_accuracy(X_train.T, y_train)
    test_acc = model.calculate_accuracy(X_test.T, y_test)
    
    print(f"\nFinal Results:")
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    return model


def batch_training_simulation():
    """
    Simulate mini-batch training (for educational purposes).
    """
    print("\n" + "="*50)
    print("BATCH TRAINING SIMULATION")
    print("="*50)
    
    X_train, y_train, _, _ = load_mnist_data()
    
    # Use smaller dataset
    X_train = X_train[:5000]
    y_train = y_train[:5000]
    
    # Create model
    model = NeuralNetwork((784, 256, 128, 10))
    
    batch_size = 128
    epochs = 10
    learning_rate = 0.1
    
    print(f"Training with batch size: {batch_size}")
    print(f"Total batches per epoch: {len(X_train) // batch_size}")
    
    for epoch in range(epochs):
        # Shuffle data
        X_shuffled, y_shuffled = shuffle_data(X_train, y_train, seed=epoch)
        
        epoch_costs = []
        
        # Process mini-batches
        for i in range(0, len(X_shuffled), batch_size):
            batch_X = X_shuffled[i:i+batch_size]
            batch_y = y_shuffled[i:i+batch_size]
            
            if len(batch_X) == 0:
                continue
            
            # Train on batch
            model.fit(
                X_train=batch_X,
                y_train=batch_y,
                epochs=1,
                learning_rate=learning_rate,
                print_cost=False
            )
            
            if model.costs:
                epoch_costs.append(model.costs[-1])
        
        if epoch_costs:
            avg_cost = np.mean(epoch_costs)
            accuracy = model.calculate_accuracy(X_train.T, y_train)
            print(f"Epoch {epoch+1}: Avg Cost: {avg_cost:.4f}, Accuracy: {accuracy:.4f}")


def model_analysis():
    """
    Analyze a trained model's behavior.
    """
    print("\n" + "="*50)
    print("MODEL ANALYSIS")
    print("="*50)
    
    # Load data and train a model
    X_train, y_train, X_test, y_test = load_mnist_data()
    
    # Use smaller dataset for faster training
    X_train = X_train[:10000]
    y_train = y_train[:10000]
    
    model = NeuralNetwork((784, 256, 128, 10))
    
    print("Training model for analysis...")
    model.fit(
        X_train=X_train,
        y_train=y_train,
        epochs=100,
        learning_rate=0.1,
        print_cost=False
    )
    
    # Analyze model parameters
    print("\nModel Parameter Analysis:")
    for param_name, param_value in model.parameters.items():
        print(f"{param_name}: shape={param_value.shape}, "
              f"mean={np.mean(param_value):.4f}, "
              f"std={np.std(param_value):.4f}")
    
    # Analyze predictions
    predictions = model.predict(X_test.T)
    actual = y_test
    
    # Confusion-like analysis
    print(f"\nPrediction Analysis:")
    print(f"Total test samples: {len(actual)}")
    print(f"Correct predictions: {np.sum(predictions == actual)}")
    print(f"Test accuracy: {np.mean(predictions == actual):.4f}")
    
    # Class-wise accuracy
    print(f"\nClass-wise Analysis:")
    for class_id in range(10):
        class_mask = actual == class_id
        if np.sum(class_mask) > 0:
            class_accuracy = np.mean(predictions[class_mask] == actual[class_mask])
            print(f"Class {class_id}: {np.sum(class_mask)} samples, "
                  f"accuracy: {class_accuracy:.4f}")


def main():
    """
    Run all advanced examples.
    """
    print("NEURAL NETWORK ADVANCED EXAMPLES")
    print("="*50)
    
    try:
        # Run architecture comparison
        print("1. Comparing different architectures...")
        arch_results = compare_architectures()
        
        # Run learning rate experiment
        print("\n2. Learning rate experiment...")
        lr_results = learning_rate_experiment()
        
        # Run custom dataset example
        print("\n3. Custom dataset example...")
        custom_model = custom_dataset_example()
        
        # Run batch training simulation
        print("\n4. Batch training simulation...")
        batch_training_simulation()
        
        # Run model analysis
        print("\n5. Model analysis...")
        model_analysis()
        
        print("\n" + "="*50)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*50)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
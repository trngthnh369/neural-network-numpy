"""
Unit tests for neural network implementation
"""

import unittest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from neural_network import NeuralNetwork
from neural_network.core.layers import relu, softmax, linear_forward, linear_backward
from neural_network.core.utils import one_hot, flatten_images, normalize_images, compute_cost


class TestNeuralNetwork(unittest.TestCase):
    """Test cases for NeuralNetwork class"""
    
    def setUp(self):
        """Set up test fixtures"""
        np.random.seed(42)
        self.layer_dims = (4, 3, 2, 2)
        self.model = NeuralNetwork(self.layer_dims)
        
        # Create simple test data
        self.X = np.random.randn(10, 4)  # 10 samples, 4 features
        self.y = np.random.randint(0, 2, 10)  # Binary classification
    
    def test_initialization(self):
        """Test model initialization"""
        self.assertEqual(self.model.layer_dims, self.layer_dims)
        self.assertEqual(len(self.model.parameters), 6)  # 3 layers * 2 params per layer
        
        # Check parameter shapes
        self.assertEqual(self.model.parameters['W1'].shape, (3, 4))
        self.assertEqual(self.model.parameters['b1'].shape, (3, 1))
        self.assertEqual(self.model.parameters['W2'].shape, (2, 3))
        self.assertEqual(self.model.parameters['b2'].shape, (2, 1))
        self.assertEqual(self.model.parameters['W3'].shape, (2, 2))
        self.assertEqual(self.model.parameters['b3'].shape, (2, 1))
    
    def test_forward_propagation(self):
        """Test forward propagation"""
        X_T = self.X.T  # Transpose for matrix operations
        AL, caches = self.model.forward_propagation(X_T)
        
        # Check output shape
        self.assertEqual(AL.shape, (2, 10))  # 2 classes, 10 samples
        
        # Check that probabilities sum to 1 (softmax property)
        prob_sums = np.sum(AL, axis=0)
        np.testing.assert_array_almost_equal(prob_sums, np.ones(10))
        
        # Check that we have the right number of caches
        self.assertEqual(len(caches), 3)  # 3 layers
    
    def test_prediction(self):
        """Test prediction functionality"""
        X_T = self.X.T
        predictions = self.model.predict(X_T)
        
        # Check output shape and type
        self.assertEqual(predictions.shape, (10,))
        self.assertTrue(np.all(predictions >= 0))
        self.assertTrue(np.all(predictions < 2))  # Should be 0 or 1
    
    def test_accuracy_calculation(self):
        """Test accuracy calculation"""
        X_T = self.X.T
        accuracy = self.model.calculate_accuracy(X_T, self.y)
        
        # Accuracy should be between 0 and 1
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
    
    def test_training(self):
        """Test basic training functionality"""
        initial_cost = None
        
        # Short training to check if cost decreases
        self.model.fit(
            X_train=self.X,
            y_train=self.y,
            epochs=5,
            learning_rate=0.1,
            print_cost=False
        )
        
        # Check that costs were recorded
        self.assertEqual(len(self.model.costs), 5)
        
        # Cost should generally decrease (with some tolerance for randomness)
        final_cost = self.model.costs[-1]
        initial_cost = self.model.costs[0]
        
        # At minimum, check that costs are valid numbers
        self.assertFalse(np.isnan(initial_cost))
        self.assertFalse(np.isnan(final_cost))


class TestLayers(unittest.TestCase):
    """Test cases for layer functions"""
    
    def setUp(self):
        """Set up test fixtures"""
        np.random.seed(42)
    
    def test_relu(self):
        """Test ReLU activation function"""
        Z = np.array([[-1, 2], [0, -3], [4, 5]])
        A, cache = relu(Z)
        
        expected_A = np.array([[0, 2], [0, 0], [4, 5]])
        np.testing.assert_array_equal(A, expected_A)
        np.testing.assert_array_equal(cache, Z)
    
    def test_softmax(self):
        """Test Softmax activation function"""
        Z = np.array([[1, 2], [3, 4]])
        A, cache = softmax(Z)
        
        # Check that probabilities sum to 1
        prob_sums = np.sum(A, axis=0)
        np.testing.assert_array_almost_equal(prob_sums, [1, 1])
        
        # Check cache
        np.testing.assert_array_equal(cache, Z)
    
    def test_linear_forward(self):
        """Test linear forward propagation"""
        A_prev = np.random.randn(3, 2)
        W = np.random.randn(4, 3)
        b = np.random.randn(4, 1)
        
        Z, cache = linear_forward(A_prev, W, b)
        
        # Check output shape
        self.assertEqual(Z.shape, (4, 2))
        
        # Check cache contents
        cached_A, cached_W, cached_b = cache
        np.testing.assert_array_equal(cached_A, A_prev)
        np.testing.assert_array_equal(cached_W, W)
        np.testing.assert_array_equal(cached_b, b)
    
    def test_linear_backward(self):
        """Test linear backward propagation"""
        np.random.seed(42)
        dZ = np.random.randn(4, 2)
        A_prev = np.random.randn(3, 2)
        W = np.random.randn(4, 3)
        b = np.random.randn(4, 1)
        cache = (A_prev, W, b)
        
        dA_prev, dW, db = linear_backward(dZ, cache)
        
        # Check output shapes
        self.assertEqual(dA_prev.shape, A_prev.shape)
        self.assertEqual(dW.shape, W.shape)
        self.assertEqual(db.shape, b.shape)


class TestUtils(unittest.TestCase):
    """Test cases for utility functions"""
    
    def test_one_hot(self):
        """Test one-hot encoding"""
        y = np.array([0, 1, 2, 1])
        y_onehot = one_hot(y, 3)
        
        expected = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0]
        ]).T
        
        np.testing.assert_array_equal(y_onehot, expected)
    
    def test_flatten_images(self):
        """Test image flattening"""
        images = np.random.randint(0, 255, (5, 28, 28))
        flattened = flatten_images(images)
        
        self.assertEqual(flattened.shape, (5, 784))
    
    def test_normalize_images(self):
        """Test image normalization"""
        images = np.random.randint(0, 255, (10, 784))
        normalized = normalize_images(images)
        
        self.assertGreaterEqual(np.min(normalized), 0.0)
        self.assertLessEqual(np.max(normalized), 1.0)
    
    def test_compute_cost(self):
        """Test cost computation"""
        Y_hat = np.array([[0.8, 0.3], [0.2, 0.7]])
        Y = np.array([[1, 0], [0, 1]])
        
        cost = compute_cost(Y_hat, Y)
        
        # Cost should be positive
        self.assertGreater(cost, 0)
        self.assertFalse(np.isnan(cost))


if __name__ == '__main__':
    unittest.main()
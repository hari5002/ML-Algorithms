import numpy as np
from sklearn.metrics import accuracy_score
import wandb

class MLP:
    def __init__(self, learning_rate, epochs, activation_function, input_layer_size, num_hidden_layers, neurons_per_layer, output_layer_size, optimizer, early_stopping, log_scores, problem, batch_size=None):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.activation_function = activation_function
        self.input_layer_size = input_layer_size
        self.num_hidden_layers = num_hidden_layers
        self.neurons_per_layer = neurons_per_layer
        if len(neurons_per_layer) != num_hidden_layers:
            raise ValueError(f"Expected {num_hidden_layers} hidden layers, but got {len(neurons_per_layer)} elements in neurons_per_layer.")
        self.output_layer_size = output_layer_size
        self.optimizer = optimizer
        self.early_stopping = early_stopping
        if self.optimizer == 'mini_batch_gd':
            if batch_size is None:
                raise ValueError("Batch size must be specified for Mini-Batch Gradient Descent.")
            self.batch_size = batch_size
        else:
            self.batch_size = None
        self.weights = self.initalize_weights()
        self.biases = self.initalize_biases()
        self.log_scores = log_scores
        self.problem = problem

    def initalize_weights(self):
        weights = []
        layer_sizes = [self.input_layer_size] + self.neurons_per_layer + [self.output_layer_size]
        if self.activation_function == 'relu':
            for i in range(len(layer_sizes) - 1):
                weights.append(np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2 / layer_sizes[i]))
        else:
            for i in range(len(layer_sizes) - 1):
                weights.append(np.random.randn(layer_sizes[i], layer_sizes[i + 1]))
        return weights
    
    def initalize_biases(self):
        biases = [np.zeros((1, size)) for size in self.neurons_per_layer + [self.output_layer_size]]
        return biases
    
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def tanh(self, z):
        return np.tanh(z)
    
    def relu(self, z):
        return np.maximum(0, z)
    
    def linear(self, z):
        return z
    
    def sigmoid_prime(self, z):
        sig = self.sigmoid(z)
        return sig * (1 - sig)
    
    def tanh_prime(self, z):
        return 1 - (np.tanh(z) ** 2)
    
    def relu_prime(self, z):
        return np.where(z > 0, 1, 0)
    
    def linear_prime(self, z):
        return np.ones_like(z)
    
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def activation(self, z):
        if self.activation_function == 'sigmoid':
            return self.sigmoid(z)
        elif self.activation_function == 'tanh':
            return self.tanh(z)
        elif self.activation_function == 'relu':
            return self.relu(z)
        elif self.activation_function == 'linear':
            return self.linear(z)
        else:
            raise ValueError("Invalid Activation function.")
        
    def activation_derivative(self, z):
        if self.activation_function == 'sigmoid':
            return self.sigmoid_prime(z)
        elif self.activation_function == 'tanh':
            return self.tanh_prime(z)
        elif self.activation_function == 'relu':
            return self.relu_prime(z)
        elif self.activation_function == 'linear':
            return self.linear_prime(z)
        else:
            raise ValueError("Invalid Activation function.")
        
    def forward_propagation(self, X):
        A = [X]
        Z = []

        for i in range(self.num_hidden_layers):
            z = np.dot(A[i], self.weights[i]) + self.biases[i]
            Z.append(z)
            a = self.activation(z)
            A.append(a)

        z_output = np.dot(A[-1], self.weights[-1]) + self.biases[-1]
        Z.append(z_output)

        if self.problem == 'classification':
            yHat = self.softmax(z_output)
        elif self.problem == 'regression':
            yHat = self.linear(z_output)

        A.append(yHat)

        return yHat, A, Z
    
    def backward_propagation(self, X, y, A, Z):
        num_samples, num_features = X.shape
        delta = A[-1] - y

        d_weights = [0] * len(self.weights)
        d_biases = [0] * len(self.biases)

        for i in reversed(range(len(self.weights))):
            d_weights[i] = np.dot(A[i].T, delta) / num_samples
            d_biases[i] = np.sum(delta, axis=0) / num_samples

            if i > 0:
                error = delta.dot(self.weights[i].T)
                delta = error * self.activation_derivative(Z[i - 1])

        return d_weights, d_biases
    
    def update_weights(self, d_weights, d_biases):
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * d_weights[i]
            self.biases[i] -= self.learning_rate * d_biases[i]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.train_loss_history = []
        self.val_loss_history = []

        patience = 100
        tol = 1e-4
        no_epoch_no_change = 0
        best_loss = float('inf')
        num_samples, num_features = X_train.shape

        for epoch in range(self.epochs):
            if self.optimizer == 'sgd':
                indices = np.random.permutation(num_samples)
                X_train_shuffled = X_train[indices]
                y_train_shuffled = y_train[indices]
                for i in range(num_samples):
                    X_sample = X_train_shuffled[i:i + 1]
                    y_sample = y_train_shuffled[i:i + 1]

                    _ , A, Z = self.forward_propagation(X_sample)
                    d_weights, d_biases = self.backward_propagation(X_sample, y_sample, A, Z)

                    self.update_weights(d_weights, d_biases)

            elif self.optimizer == 'mini_batch_gd':
                indices = np.random.permutation(num_samples)
                X_train_shuffled = X_train[indices]
                y_train_shuffled = y_train[indices]
                for i in range(0, num_samples, self.batch_size):
                    X_batch = X_train_shuffled[i:i + self.batch_size]
                    y_batch = y_train_shuffled[i:i + self.batch_size]

                    _ , A, Z = self.forward_propagation(X_batch)
                    d_weights, d_biases = self.backward_propagation(X_batch, y_batch, A, Z)

                    self.update_weights(d_weights, d_biases)

            elif self.optimizer == 'batch_gd':
                _ , A, Z = self.forward_propagation(X_train)
                d_weights, d_biases = self.backward_propagation(X_train, y_train, A, Z)

                self.update_weights(d_weights, d_biases)
                
            else:
                raise ValueError("Invalid Optimizer.")

            train_loss = self.getLoss(X_train, y_train)
            self.train_loss_history.append(train_loss)

            if X_val is not None and y_val is not None:
                val_loss = self.getLoss(X_val, y_val)
                self.val_loss_history.append(val_loss)

                if self.problem == 'classification':
                    y_train_pred = self.predict(X_train)
                    y_val_pred = self.predict(X_val)

                    y_train_true = np.argmax(y_train, axis=1)
                    y_val_true = np.argmax(y_val, axis=1)

                    train_acc = accuracy_score(y_train_true, y_train_pred)
                    val_acc = accuracy_score(y_val_true, y_val_pred)

                    if self.log_scores:
                        wandb.log({
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "train_accuracy": train_acc,
                            "val_accuracy": val_acc
                        })

                elif self.problem == 'regression':
                    if self.log_scores:
                        wandb.log({
                            "epoch": epoch,
                            "train_MSE": train_loss,
                            "val_MSE": val_loss,
                        })

                if (epoch + 1) % 100 == 0 or epoch == 0:
                    print(f"Epoch {epoch + 1}/{self.epochs}, Train Loss: {train_loss}, Val Loss: {val_loss}")

                if self.early_stopping:
                    if val_loss < best_loss - tol:
                        best_loss = val_loss
                        no_epoch_no_change = 0
                    else:
                        no_epoch_no_change += 1
                        if no_epoch_no_change >= patience:
                            print(f"Early stopping at epoch {epoch + 1}... No improvement in Validation loss")
                            break
        
    def predict(self, X):
        yHat, _ , _ = self.forward_propagation(X)
        if self.problem == 'classification':
            return np.argmax(yHat, axis=1)
        elif self.problem == 'regression':
            return yHat
    
    def CCE(self, X, y):
        yHat, _ , _ = self.forward_propagation(X)
        return -np.mean(np.sum(y * np.log(yHat + 1e-12), axis=1))
    
    def BCE(self, X, y):
        yHat, _ , _ = self.forward_propagation(X)
        return -np.mean(np.sum(y * np.log(yHat + 1e-12) + (1 - y) * np.log(1 - yHat + 1e-12), axis=1))
    
    def MSE(self, X, y):
        yHat, _ , _ = self.forward_propagation(X)
        return 0.5 * (np.mean((yHat - y) ** 2))
    
    def getLoss(self, X, y):
        if self.problem == 'classification':
            return self.CCE(X, y)
        elif self.problem == 'regression':
            return self.MSE(X, y)
    
    def compute_numerical_gradient(self, X, y, epsilon = 1e-5):
        numerical_d_weights = []
        numerical_d_biases = []

        for i in range(len(self.weights)):
            num_w = np.zeros_like(self.weights[i])

            for j in range(num_w.size):

                original_weight = self.weights[i].flat[j]

                self.weights[i].flat[j] = original_weight + epsilon
                plus_cost = self.getLoss(X, y)

                self.weights[i].flat[j] = original_weight - epsilon
                minus_cost = self.getLoss(X, y)

                num_w.flat[j] = (plus_cost - minus_cost) / (2 * epsilon)

                self.weights[i].flat[j] = original_weight

            numerical_d_weights.append(num_w)


        for i in range(len(self.biases)):
            num_b = np.zeros_like(self.biases[i])

            for j in range(num_b.size):
                original_bias = self.biases[i].flat[j]

                self.biases[i].flat[j] = original_bias + epsilon
                plus_cost = self.getLoss(X, y)

                self.biases[i].flat[j] = original_bias - epsilon
                minus_cost = self.getLoss(X, y)

                num_b.flat[j] = (plus_cost - minus_cost) / (2 * epsilon)

                self.biases[i].flat[j] = original_bias

            numerical_d_biases.append(num_b)

        return numerical_d_weights, numerical_d_biases

    def gradient_checking(self, X, y):
        _ , A, Z = self.forward_propagation(X)
        d_weights, d_biases = self.backward_propagation(X, y, A, Z)

        num_d_weights, num_d_biases = self.compute_numerical_gradient(X, y)

        for i in range(len(self.weights)):
            relative_diff_weights = np.linalg.norm(d_weights[i] - num_d_weights[i]) / (np.linalg.norm(d_weights[i]) + np.linalg.norm(num_d_weights[i]))
            if relative_diff_weights > 1e-7:
                print(f"Gradient Check passed for weights at layer {i + 1}, Difference - {relative_diff_weights}")
            else:
                print(f"Gradient Check passed for weights at layer {i + 1}, Difference - {relative_diff_weights}")

            relative_diff_biases = np.linalg.norm(d_biases[i] - num_d_biases[i]) / (np.linalg.norm(d_biases[i]) + np.linalg.norm(num_d_biases[i]))
            if relative_diff_biases > 1e-7:
                print(f"Gradient Check failed for biases at layer {i + 1}, Difference - {relative_diff_biases}")
            else:
                print(f"Gradient Check passed for biases at layer {i + 1}, Difference - {relative_diff_biases}")



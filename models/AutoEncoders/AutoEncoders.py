import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np

from models.MLP.MLP import MLP

class AutoEncoder:
    def __init__(self, learning_rate, epochs, activation_function, input_layer_size, num_hidden_layers, neurons_per_layer, latent_layer_size, optimizer, early_stopping, batch_size=None):
        full_neurons_per_layer = neurons_per_layer + [latent_layer_size] + neurons_per_layer[::-1]
        self.autoencoder = MLP(
            learning_rate=learning_rate,
            epochs=epochs,
            activation_function=activation_function,
            input_layer_size=input_layer_size,
            num_hidden_layers=num_hidden_layers * 2 + 1,
            neurons_per_layer=full_neurons_per_layer,
            output_layer_size=input_layer_size,
            optimizer=optimizer,
            early_stopping=early_stopping,
            batch_size=batch_size,
            problem='regression',
            log_scores=False
        )

    def fit(self, X_train, X_val=None):
        self.autoencoder.fit(X_train=X_train, y_train=X_train, X_val=X_val, y_val=X_val)

    def get_latent(self, X):
        _, A, _= self.autoencoder.forward_propagation(X)
        latent_representation = A[len(self.autoencoder.neurons_per_layer) // 2 + 1] 
        return latent_representation
    
    def reconstruct(self, X):
        reconstructed_input = self.autoencoder.predict(X)
        return reconstructed_input

    def reconstruction_error(self, X):
        reconstructed_input = self.reconstruct(X)
        error = np.mean((X - reconstructed_input) ** 2)
        return error
    
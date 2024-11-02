import numpy as np

class PCAAutoEncoder:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_mean_centered = X - self.mean

        cov_matrix = np.cov(X_mean_centered.T) 
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        sorted_indices = np.argsort(eigenvalues)[::-1]
        sorted_eigenvalues = eigenvalues[sorted_indices]
        sorted_eigenvectors = eigenvectors[:, sorted_indices]

        self.principal_components = sorted_eigenvectors[:, :self.n_components]

    def encode(self, X):
        X_mean_centered = X - self.mean
        return np.dot(X_mean_centered, self.principal_components)
    
    def forward(self, X):
        transformed_X = self.encode(X)
        reconstructed_X = np.dot(transformed_X, self.principal_components.T) + self.mean
        return reconstructed_X
    
    def reconstruction_error(self, X):
        reconstructed_X = self.forward(X)
        mse = np.mean((X - reconstructed_X) ** 2)
        return mse
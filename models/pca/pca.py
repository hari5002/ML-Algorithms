import numpy as np
import matplotlib.pyplot as plt

class PCA:
    def __init__(self, n_components, reconstruction_error=5e-2):
        self.n_components = n_components
        self.principal_components = None
        self.mean = None
        self.reconstruction_error = reconstruction_error
        
    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_mean_centered = X - self.mean

        cov_matrix = np.cov(X_mean_centered.T) 
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)`

        sorted_indices = np.argsort(eigenvalues)[::-1]
        sorted_eigenvalues = eigenvalues[sorted_indices]
        sorted_eigenvectors = eigenvectors[:, sorted_indices]

        self.principal_components = sorted_eigenvectors[:, :self.n_components]

        total_variance = np.sum(sorted_eigenvalues)
        self.explained_variance_ratio = sorted_eigenvalues / total_variance
  

    def transform(self, X):
        X_mean_centered = X - self.mean

        return np.dot(X_mean_centered, self.principal_components)
    
    def checkPCA(self, X):
        transformed_X = self.transform(X)
        reconstructed_X = np.dot(transformed_X, self.principal_components.T) + self.mean

        reconstruction_error = np.mean((X - reconstructed_X) ** 2)

        if reconstruction_error < self.reconstruction_error:
            return True
        else:
            return False
    
    def scree_plot(self, filename):
        plt.figure(figsize=(8, 6))
        plt.plot(range(1, self.n_components + 1), self.explained_variance_ratio[:self.n_components], marker='o', linestyle='--')
        plt.title('Scree Plot')
        plt.xlabel('No.of Principal Components')
        plt.ylabel('Explained Variance Ratio')
        plt.grid(True)
        plt.savefig(filename)

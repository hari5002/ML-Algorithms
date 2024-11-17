import numpy as np
import matplotlib.pyplot as plt

class KDE():
    def __init__(self, kernel_type, bandwidth):
        self.kernel_type = kernel_type
        self.bandwidth = bandwidth

    def kernel_function(self, distance):
        if self.kernel_type == 'box':
            return 0.5 * (np.abs(distance) <= 1).astype(float)
        elif self.kernel_type == 'gaussian':
            return (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * (distance ** 2))
        elif self.kernel_type == 'triangular':
            return (1 - np.abs(distance)) * (np.abs(distance) <= 1).astype(float)
        else:
            raise ValueError("Invalid Kernel Function")
        
    def fit(self, X):
        self.data = np.array(X)

    def predict(self, x):
        distances = np.linalg.norm(x - self.data, axis=1) / self.bandwidth
        kernel_values = self.kernel_function(distances)
        density = np.mean(kernel_values) / (self.bandwidth ** self.data.shape[1])
        return density
    
    def visualize(self, filename):
        if self.data.shape[1] != 2:
            raise ValueError("Visualization is only supported for 2-Dimensional Data.")
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        x_min, x_max = self.data[:, 0].min() - 1, self.data[:, 0].max() + 1
        y_min, y_max = self.data[:, 1].min() - 1, self.data[:, 1].max() + 1

        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                             np.linspace(y_min, y_max, 100))
        
        grid_points = np.vstack([xx.ravel(), yy.ravel()]).T
        densities = np.array([self.predict(point) for point in grid_points])
        Z = densities.reshape(xx.shape)
        surf = ax.plot_surface(xx, yy, Z, cmap='Blues', alpha=0.5)
        fig.colorbar(surf, ax=ax)
        ax.scatter(self.data[:, 0], self.data[:, 1], np.zeros_like(self.data[:, 0]), color='red', s=5)
        ax.set_title(f"KDE Plot of 2D Data with {self.kernel_type} Kernel and Bandwidth {self.bandwidth}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("Density")
        
        plt.savefig(filename, bbox_inches='tight') 
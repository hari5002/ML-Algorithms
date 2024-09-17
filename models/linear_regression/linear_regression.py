import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from performance_measures.reg import reg_metrics

class Regression:
    def __init__(self, k, learning_rate, epochs, regularization=None, regularization_lambda = 0):
        self.k = k
        self.m = None
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.regularization_lambda = regularization_lambda
        self.regularization = regularization

    def polynomial_features(self, X):
        poly_features = np.hstack([X**i for i in range(self.k + 1)])
        return poly_features
    
    def fit(self, X, y):
        X_poly = self.polynomial_features(X)
        num_samples, num_features = X_poly.shape
        self.m = np.zeros(num_features)

        for epoch in range(self.epochs):
            y_pred = np.dot(X_poly, self.m) 

            dm = (2 / num_samples) * np.dot(X_poly.T, (y_pred - y))

            if self.regularization == 'L2':
                dm += (2 * self.regularization_lambda) * self.m
            elif self.regularization == 'L1':
                dm += self.regularization_lambda * np.sign(self.m)

            self.m -= self.learning_rate * dm

            # if (epoch + 1) % 50 == 0 or epoch == 0:
            #     self.plot_iteration(X, y, y_pred, epoch)
        # y_final = np.dot(X_poly, self.m)
        # self.plot_iteration(X, y, y_final, epoch)

    def predict(self, X):
        X_poly = self.polynomial_features(X) 
        return np.dot(X_poly, self.m) 
    
    def evaluate(self, y_true, y_pred):
        metrics = reg_metrics.Metrics(y_true, y_pred)
        results = {
            'Metric': ['MSE', 'MAE', 'Standard Deviation', 'Variance'],
            'Value': [
                metrics.MSE(),
                metrics.MAE(),
                metrics.Std_Dev(),
                metrics.Variance()
            ]
        }
        
        return results
    
    def plot_iteration(self, X, y, y_pred, epoch):
        m = reg_metrics.Metrics(y, y_pred)
        mse = m.MSE()
        std_dev = m.Std_Dev()
        variance = m.Variance()

        fig, axs = plt.subplots(2, 2, figsize=(12, 12))
        axs[0, 0].scatter(X, y, color='blue', label='Training Set')
        sorted_indices = np.argsort(X.flatten())
        X_sorted = X.flatten()[sorted_indices]
        y_pred_sorted = self.predict(X_sorted.reshape(-1, 1))
        axs[0, 0].plot(X_sorted, y_pred_sorted, color='black', label=f'k={self.k} Fit')
        axs[0, 0].set_title(f'Iteration {epoch + 1}')
        axs[0, 0].legend()

        axs[0, 1].text(0.5, 0.5, f'MSE: {mse}', fontsize=14, ha='center', va='center')
        axs[0, 1].axis('off') 

        axs[1, 1].text(0.5, 0.5, f'Variance: {variance}', fontsize=14, ha='center', va='center')
        axs[1, 1].axis('off')

        axs[1, 0].text(0.5, 0.5, f'Std Dev: {std_dev}', fontsize=14, ha='center', va='center')
        axs[1, 0].axis('off') 


        dir_path = f'assignments/1/figures/degree_{self.k}'
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        
        plt.savefig(f'{dir_path}/iteration_{epoch}.png', dpi=300)
        plt.close(fig)
    
    def save_parameters(self, filename):
        with open(filename, 'w') as f:
            f.write(f'k: {self.k}\n')
            np.savetxt(f, self.m, fmt='%.6f')
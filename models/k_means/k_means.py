import numpy as np

class KMeans:
    def __init__(self, k, max_iterations=1000, random_state=42):
        self.k = k
        self.centroids = None
        self.max_iterations = max_iterations
        self.random_state = random_state
        
    def fit(self, X):
        np.random.seed(self.random_state)
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroids = X[random_indices]

        previous_labels = None
        for _ in range(self.max_iterations):
            labels = self.assign_clusters(X)
            if np.array_equal(labels, previous_labels):
                break
            self.centroids = self.compute_centroids(X, labels)
            previous_labels = labels

    def predict(self, X):
        return self.assign_clusters(X)
    
    def getCost(self, X, labels):
        return np.sum((X - self.centroids[labels]) ** 2)
    
    def assign_clusters(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)
    
    def compute_centroids(self, X, labels):
        return np.array([X[labels == i].mean(axis=0) for i in range(self.k)])
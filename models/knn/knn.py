import sys
import os
import numpy as np
from collections import Counter
from numpy.linalg import norm
from tabulate import tabulate

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from performance_measures.knn import knn_metrics

class Initial_KNN:
    def __init__(self, k, distance_metric):
        self.k = k
        self.distance_metric = distance_metric
    
    def get_k(self):
        return self.k
    def set_k(self, k):
        self.k = k

    def get_distance_metric(self):
        return self.distance_metric
    def set_distance_metric(self, distance_metric):
        self.distance_metric = distance_metric

    def calculate_distance(self, X_train, sample):
        if self.distance_metric == 'euclidean':
            return np.sqrt(np.sum((X_train - sample) ** 2, axis=1))
        elif self.distance_metric == 'manhattan':
            return np.sum(np.abs(X_train - sample), axis=1)
        elif self.distance_metric == 'cosine':
            cosine_similarity = np.dot(X_train, sample) / (norm(X_train, axis=1) * norm(sample))
            return 1 - cosine_similarity
        else:
            raise ValueError("Invalid Distance Metric.")
        
    def fit(self, X_train, y_train, X_val, y_val):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val

    def predict_sample(self, sample):
        distances = self.calculate_distance(self.X_train, sample)
        k_indices = np.argpartition(distances, self.k)[:self.k]
        k_nearest_labels = self.y_train[k_indices]
        most_common_label = Counter(k_nearest_labels).most_common(1)[0][0]

        return most_common_label
    
    def predict(self):
        predictions = [self.predict_sample(sample) for sample in self.X_val]
        return np.array(predictions)

    def evaluate(self, X, y):
        predictions = self.predict(X)
        metrics = knn_metrics.Metrics(y, predictions)
        results = {
            'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1 Score', 
                       'Micro Precision', 'Micro Recall', 'Micro F1 Score'],
            'Value': [
                metrics.accuracy(),
                metrics.macro_average()[0],
                metrics.macro_average()[1],
                metrics.macro_average()[2],
                metrics.micro_average()[0],
                metrics.micro_average()[1],
                metrics.micro_average()[2]
            ]
        }
        print(tabulate(results, headers='keys', tablefmt='pretty'))
    
class Best_KNN:
    def _init_(self, k, distance_metric):
        self.k = k
        self.distance_metric = distance_metric
    
    def get_k(self):
        return self.k
    def set_k(self, k):
        self.k = k

    def get_distance_metric(self):
        return self.distance_metric
    def set_distance_metric(self, distance_metric):
        self.distance_metric = distance_metric

    def calculate_distances(self, X_train, sample):
        if self.distance_metric == 'euclidean':
            return np.linalg.norm(X_train - sample, axis=1)
        elif self.distance_metric == 'manhattan':
            return np.sum(np.abs(X_train - sample), axis=1)
        elif self.distance_metric == 'cosine':
            cosine_similarity = np.dot(X_train, sample) / (np.linalg.norm(X_train, axis=1) * np.linalg.norm(sample))
            return 1 - cosine_similarity
        else:
            raise ValueError("Invalid Distance Metric.")
        
    def fit(self, X_train, y_train, X_val, y_val):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val

    def predict_sample(self, sample):
        distances = self.calculate_distances(self.X_train, sample)
        k_indices = np.argpartition(distances, self.k)[:self.k]
        k_nearest_labels = self.y_train[k_indices]
        most_common_label = Counter(k_nearest_labels).most_common(1)[0][0]

        return most_common_label
    
    def predict(self):
        predictions = [self.predict_sample(sample) for sample in self.X_val]
        return np.array(predictions)
    
    def evaluate(self, X, y):
        predictions = self.predict(X)
        metrics = knn_metrics.Metrics(y, predictions)
        results = {
            'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1 Score', 
                       'Micro Precision', 'Micro Recall', 'Micro F1 Score'],
            'Score': [
                metrics.accuracy(),
                metrics.macro_average()[0],
                metrics.macro_average()[1],
                metrics.macro_average()[2],
                metrics.micro_average()[0],
                metrics.micro_average()[1],
                metrics.micro_average()[2]
            ]
        }
        print(tabulate(results, headers='keys', tablefmt='pretty'))


    



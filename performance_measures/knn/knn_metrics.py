import numpy as np

class Metrics:
    def __init__(self, y_true, y_pred):
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.labels = np.unique(y_true)

    def accuracy(self):
        return np.sum(self.y_true == self.y_pred) / len(self.y_true)

    def precision(self):
        precision_scores = {}
        for label in self.labels:
            tp = np.sum((self.y_true == label) & (self.y_pred == label))
            fp = np.sum((self.y_true != label) & (self.y_pred == label))
            precision_scores[label] = tp / (tp + fp) if (tp + fp) > 0 else 0
        return precision_scores

    def recall(self):
        recall_scores = {}
        for label in self.labels:
            tp = np.sum((self.y_true == label) & (self.y_pred == label))
            fn = np.sum((self.y_true == label) & (self.y_pred != label))
            recall_scores[label] = tp / (tp + fn) if (tp + fn) > 0 else 0
        return recall_scores

    def f1_score(self):
        precision_scores = self.precision()
        recall_scores = self.recall()
        f1_scores = {}
        for label in self.labels:
            p = precision_scores[label]
            r = recall_scores[label]
            f1_scores[label] = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        return f1_scores

    def macro_average(self):
        precision_scores = self.precision()
        recall_scores = self.recall()
        f1_scores = self.f1_score()

        macro_precision = np.mean(list(precision_scores.values()))
        macro_recall = np.mean(list(recall_scores.values()))
        macro_f1 = np.mean(list(f1_scores.values()))

        return macro_precision, macro_recall, macro_f1

    def micro_average(self):
        tp = np.sum(self.y_true == self.y_pred)
        fp = np.sum((self.y_pred != self.y_true) & (self.y_pred == self.y_true))
        fn = np.sum((self.y_pred != self.y_true) & (self.y_true == self.y_true))
        
        micro_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        micro_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
# reference from LLM
        micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0

        return micro_precision, micro_recall, micro_f1

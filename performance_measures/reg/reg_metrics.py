import numpy as np

class Metrics:
    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred

    def MSE(self):
        return np.mean((self.y_true - self.y_pred) ** 2)

    def MAE(self):
        return np.mean(np.abs(self.y_true - self.y_pred))

    def Std_Dev(self):
        return np.std(self.y_true - self.y_pred)

    def Variance(self):
        return np.var(self.y_true - self.y_pred)

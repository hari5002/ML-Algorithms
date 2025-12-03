import numpy as np

class Metrics:
    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred

    def MSE(self):
        return np.mean((self.y_true - self.y_pred) ** 2)

    def RMSE(self):
        return np.sqrt(self.MSE())

    def MAE(self):
        return np.mean(np.abs(self.y_true - self.y_pred))

    def std_dev(self):
        return np.std(self.y_true - self.y_pred)

    def variance(self):
        return np.var(self.y_true - self.y_pred)

    def r2_score(self):
        ss_res = np.sum((self.y_true - self.y_pred) ** 2)
        ss_tot = np.sum((self.y_true - np.mean(self.y_true)) ** 2)
        return 1 - (ss_res / ss_tot)

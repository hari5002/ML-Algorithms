import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from models.linear_regression import linear_regression
from performance_measures.reg import reg_metrics


def find_best_model(degree, X_train, y_train, X_val, y_val):

    best_mse = float('inf')
    best_lr = 0
    best_model = None

    learning_rates = [0.001, 0.01, 0.05, 0.1]
    for lr in learning_rates:
        model = linear_regression.Regression(k=degree, learning_rate=lr, epochs=1000)
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        metrics = reg_metrics.Metrics(y_val, y_val_pred)
        mse = metrics.MSE()

        if mse < best_mse:
            best_mse = mse
            best_lr = lr
            best_model = model

    return best_model, best_lr


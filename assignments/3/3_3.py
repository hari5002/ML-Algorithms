import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pandas as pd
import numpy as np
import wandb
from a3 import split_data, normalize_data, standardize_data, evaluate_regression_metrics

from models.MLP.MLP import MLP

hd_df = pd.read_csv('data/external/HousingData.csv').dropna()

X_train_hd, y_train_hd, X_val_hd, y_val_hd, X_test_hd, y_test_hd = split_data(df=hd_df, target_col_prefix='MEDV')
X_train_scaled_hd, X_val_scaled_hd, X_test_scaled_hd = normalize_data(X_train_hd, X_val_hd, X_test_hd)
X_train_std_hd, X_val_std_hd, X_test_std_hd = standardize_data(X_train_hd, X_val_hd, X_test_hd)

results = []
sweep_config = {
    'name': 'mlp_hyperparameter_sweep',
    'method': 'grid', 
    'metric': {
        'name': 'val_accuracy',
        'goal': 'maximize'  
    },
    'parameters': {
        'learning_rate': {
            'values': [0.001, 0.01, 0.1]
        },
        'activation': {
            'values': ['sigmoid', 'tanh', 'relu']
        },
        'optimizer': {
            'values': ['sgd', 'batch_gd', 'mini_batch_gd']
        },
        'neurons_per_layer': {
            'values': [
                [64, 32], 
                [128, 64],  
                [256, 128, 64]  
            ]
        },
        'batch_size': {
            'values': [32, 64, 128]
        }
    }
}

sweep_id = wandb.sweep(sweep=sweep_config, project="3.3-Hyperparameter Tuning")

def train(config=None):
    with wandb.init(config=config):
        config = wandb.config

        model = MLP(
            learning_rate=config.learning_rate,
            epochs=1000,
            activation_function=config.activation,
            input_layer_size=X_train_std_hd.shape[1],
            num_hidden_layers=len(config.neurons_per_layer), 
            neurons_per_layer=config.neurons_per_layer,
            output_layer_size=1,
            optimizer=config.optimizer,
            batch_size=config.batch_size,
            problem='regression',
            early_stopping=False,
            log_scores=True
        )
        print(f"Started Training... Learning rate: {model.learning_rate}, Epochs: {model.epochs}, Activation function: {model.activation_function}, Neurons per layer: {model.neurons_per_layer}, Optimizer: {model.optimizer}, Batch Size: {model.batch_size}")

        model.fit(X_train_std_hd, y_train_hd, X_val_std_hd, y_val_hd)

        y_train_pred = model.predict(X_train_std_hd)
        y_val_pred = model.predict(X_val_std_hd)

        train_loss = model.getLoss(X_train_std_hd, y_train_hd)
        val_loss = model.getLoss(X_val_std_hd, y_val_hd)

        train_metrics = evaluate_regression_metrics(y_train_hd, y_train_pred)
        val_metrics = evaluate_regression_metrics(y_val_hd, y_val_pred)

        wandb.log({
                    "train_MSE": train_loss,
                    "val_MSE": val_loss,
                })
        
        results.append({
            "Learning Rate": model.learning_rate,
            "Epochs": model.epochs,
            "Activation function": model.activation_function,
            "Number of hidden layers": model.num_hidden_layers,
            "Neurons per layer": model.neurons_per_layer,
            "Optimizer": model.optimizer,
            "Batch Size": model.batch_size,
            "Train Loss": train_loss,
            "Val Loss": val_loss,
            "Train MSE": train_metrics['MSE'],
            "Val MSE": val_metrics['MSE'],
            "Train MAE": train_metrics['MAE'],
            "Val MAE": val_metrics['MAE'],
            "Train RMSE": train_metrics['RMSE'],
            "Val RMSE": val_metrics['RMSE'],
            "Train R-squared": train_metrics['R-squared'],
            "Val R-squared": val_metrics['R-squared']
        })

wandb.agent(sweep_id, function=train)
wandb.finish()

results_df = pd.DataFrame(results)
results_val_acc_sorted = results_df.sort_values(by='Val MSE', ascending=True)
results_val_acc_sorted.to_csv('assignments/3/results/3.3.2_hyperparameters_table.csv', index=False)
best_model = results_val_acc_sorted.iloc[0]

hyperparameters_report = f"""Best Model Hyperparameters:
Learning Rate - {best_model['Learning Rate']}
Epochs - {best_model['Epochs']}
Activation Function - {best_model['Activation function']}
Number of Hidden Layers - {best_model['Number of hidden layers']}
Neurons per Layer - {best_model['Neurons per layer']}
Optimizer - {best_model['Optimizer']}
Batch Size - {best_model['Batch Size']}
"""
with open('assignments/3/results/3.3.3_best_model_hyperparameters.txt', 'w') as file:
    file.write(hyperparameters_report)

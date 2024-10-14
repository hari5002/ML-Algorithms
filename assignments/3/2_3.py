import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pandas as pd
import numpy as np
import wandb
from a3 import split_data, normalize_data, standardize_data, evaluate_classification_metrics

from models.MLP.MLP import MLP

wineqt_df = pd.read_csv('data/external/WineQT.csv').drop(columns=['Id']).dropna()
quality_ohe_df = pd.get_dummies(wineqt_df['quality'], prefix='quality').astype(int)
wineqt_quality_ohe_df = pd.concat([wineqt_df.drop(columns=['quality']), quality_ohe_df], axis=1)

X_train_wqt, y_train_wqt, X_val_wqt, y_val_wqt, X_test_wqt, y_test_wqt = split_data(df=wineqt_quality_ohe_df, target_col_prefix='quality_')

X_train_scaled_wqt, X_val_scaled_wqt, X_test_scaled_wqt = normalize_data(X_train_wqt, X_val_wqt, X_test_wqt)
X_train_std_wqt, X_val_std_wqt, X_test_std_wqt = standardize_data(X_train_wqt, X_val_wqt, X_test_wqt)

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

sweep_id = wandb.sweep(sweep=sweep_config, project="2.3-Hyperparameter Tuning")

def train(config=None):
    with wandb.init(config=config):
        config = wandb.config

        model = MLP(
            learning_rate=config.learning_rate,
            epochs=1000,
            activation_function=config.activation,
            input_layer_size=X_train_std_wqt.shape[1],
            num_hidden_layers=len(config.neurons_per_layer), 
            neurons_per_layer=config.neurons_per_layer,
            output_layer_size=6,
            optimizer=config.optimizer,
            batch_size=config.batch_size,
            problem='classification',
            early_stopping=False,
            log_scores=True
        )
        print(f"Started Training... Learning rate: {model.learning_rate}, Epochs: {model.epochs}, Activation function: {model.activation_function}, Neurons per layer: {model.neurons_per_layer}, Optimizer: {model.optimizer}, Batch Size: {model.batch_size}")

        model.fit(X_train_std_wqt, y_train_wqt, X_val_std_wqt, y_val_wqt)

        y_train_pred = model.predict(X_train_std_wqt)
        y_val_pred = model.predict(X_val_std_wqt)

        train_loss = model.getLoss(X_train_std_wqt, y_train_wqt)
        val_loss = model.getLoss(X_val_std_wqt, y_val_wqt)

        y_train_true = np.argmax(y_train_wqt, axis=1)
        y_val_true = np.argmax(y_val_wqt, axis=1)

        train_metrics = evaluate_classification_metrics(y_train_true, y_train_pred)
        val_metrics = evaluate_classification_metrics(y_val_true, y_val_pred)

        wandb.log({
                    "train_loss": train_loss,
                    "train_accuracy": train_metrics['Accuracy'],
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics['Accuracy']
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
            "Train Accuracy": train_metrics['Accuracy'],
            "Val Accuracy": val_metrics['Accuracy'],
            "Train F1 Score": train_metrics['F1 Score'],
            "Val F1 Score": val_metrics['F1 Score'],
            "Train Precision": train_metrics['Precision'],
            "Val Precision": val_metrics['Precision'],
            "Train Recall": train_metrics['Recall'],
            "Val Recall": val_metrics['Recall']
        })

wandb.agent(sweep_id, function=train)
wandb.finish()

results_df = pd.DataFrame(results)
results_val_acc_sorted = results_df.sort_values(by='Val Accuracy', ascending=False)
results_val_acc_sorted.to_csv('assignments/3/results/2.3.2_hyperparameters_table.csv', index=False)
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
with open('assignments/3/results/2.3.3_best_model_hyperparameters.txt', 'w') as file:
    file.write(hyperparameters_report)
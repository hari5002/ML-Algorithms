import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from tabulate import tabulate
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, hamming_loss, classification_report, multilabel_confusion_matrix

from models.MLP.MLP import MLP
from models.MLP.MLP_multilabel import MLPMultiLabel
from models.AutoEncoders.AutoEncoders import AutoEncoder
from models.knn.knn import Optimized_KNN
from performance_measures.knn import knn_metrics

def plot_effect_of_non_linearity(X_train, y_train, best_params, activation_functions, filename):
    losses_per_activation = {}

    for activation in activation_functions:
        model = MLP(
            learning_rate=best_params['Learning Rate'],
            epochs=best_params['Epochs'],
            activation_function=activation,
            input_layer_size=X_train.shape[1],
            num_hidden_layers=best_params['Number of hidden layers'],
            neurons_per_layer=ast.literal_eval(best_params['Neurons per layer']),
            output_layer_size=6,
            optimizer=best_params['Optimizer'],
            batch_size=best_params['Batch Size'],
            early_stopping=False,
            log_scores=False,
            problem='classification'
        )
        
        model.fit(X_train, y_train)
        losses_per_activation[activation] = model.train_loss_history

    plt.figure(figsize=(10, 6))
    for activation, losses in losses_per_activation.items():
        plt.plot(losses, label=activation)
        
    plt.title('Effect of Non-linearity')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(filename)

def plot_effect_of_learning_rate(X_train, y_train, best_params, learning_rates, filename):
    losses_per_lr = {}

    for lr in learning_rates:
        model = MLP(
            learning_rate=lr,
            epochs=best_params['Epochs'],
            activation_function=best_params['Activation function'],
            input_layer_size=X_train.shape[1],
            num_hidden_layers=best_params['Number of hidden layers'],
            neurons_per_layer=ast.literal_eval(best_params['Neurons per layer']),
            output_layer_size=6,
            optimizer=best_params['Optimizer'],
            batch_size=best_params['Batch Size'],
            early_stopping=False,
            log_scores=False,
            problem='classification'
        )
        
        model.fit(X_train, y_train)
        losses_per_lr[lr] = model.train_loss_history

    plt.figure(figsize=(10, 6))
    for lr, losses in losses_per_lr.items():
        plt.plot(losses, label=f'LR: {lr}')
        
    plt.title('Effect of Learning Rate')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(filename)

def plot_effect_of_batch_size(X_train, y_train, best_params, batch_sizes, filename):
    losses_per_batch_size = {}

    for batch_size in batch_sizes:
        model = MLP(
            learning_rate=best_params['Learning Rate'],
            epochs=best_params['Epochs'],
            activation_function=best_params['Activation function'],
            input_layer_size=X_train.shape[1],
            num_hidden_layers=best_params['Number of hidden layers'],
            neurons_per_layer=ast.literal_eval(best_params['Neurons per layer']),
            output_layer_size=6,
            optimizer='mini_batch_gd',
            batch_size=batch_size,
            early_stopping=False,
            log_scores=False,
            problem='classification'
        )
        
        model.fit(X_train, y_train)
        losses_per_batch_size[batch_size] = model.train_loss_history

    plt.figure(figsize=(10, 6))
    for batch_size, losses in losses_per_batch_size.items():
        plt.plot(losses, label=f'Batch Size: {batch_size}')
        
    plt.title('Effect of Batch Size')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(filename)

def plot_loss_vs_epochs(model, X_train, y_train, filename):
    model.fit(X_train, y_train)
    plt.figure(figsize=(8, 5))
    plt.plot(model.train_loss_history, label='Training Loss')

    plt.title(f"Loss vs. Epochs ({model.loss} loss)")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(filename)

def plot_multilabel_confusion_matrices(y_true, y_pred, labels_list):
    mcm = multilabel_confusion_matrix(y_true, y_pred)

    for idx, label in enumerate(labels_list):
        cm = mcm[idx]  
        
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=[f'Not {label}', label], 
                    yticklabels=[f'Not {label}', label])
        
        plt.title(f'Confusion Matrix for Label: {label}')
        plt.ylabel('True label')
        plt.xlabel('Predicted label')

        filename = f'assignments/3/figures/confusion_matrix_{label}.png'
        plt.savefig(filename)
        plt.close()

import numpy as np

def analyze_mse_loss(model, X_test, y_test):
    predictions, _, _ = model.forward_propagation(X_test)
    
    mse_per_datapoint = (predictions - y_test) ** 2
    
    return mse_per_datapoint




def split_data(df, target_col_prefix, train_ratio=0.8, val_ratio=0.1):
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

    train_size = int(train_ratio * len(df_shuffled))
    val_size = int(val_ratio * len(df_shuffled))

    train_df = df_shuffled[:train_size]
    val_df = df_shuffled[train_size:train_size + val_size]
    test_df = df_shuffled[train_size + val_size:]

    y_train = train_df.filter(like=target_col_prefix)
    X_train = train_df.drop(columns=y_train.columns)

    y_val = val_df.filter(like=target_col_prefix)
    X_val = val_df.drop(columns=y_val.columns)

    y_test = test_df.filter(like=target_col_prefix)
    X_test = test_df.drop(columns=y_test.columns)

    return X_train.to_numpy(), y_train.to_numpy(), X_val.to_numpy(), y_val.to_numpy(), X_test.to_numpy(), y_test.to_numpy()

def normalize_data(X_train, X_val, X_test):
    min_max_scaler = MinMaxScaler()
    X_train_scaled = min_max_scaler.fit_transform(X_train)
    X_val_scaled = min_max_scaler.transform(X_val)
    X_test_scaled = min_max_scaler.transform(X_test)
    
    return X_train_scaled, X_val_scaled, X_test_scaled

def standardize_data(X_train, X_val, X_test):
    standardizer = StandardScaler()
    X_train_std = standardizer.fit_transform(X_train) 
    X_val_std = standardizer.transform(X_val)
    X_test_std = standardizer.transform(X_test)
    
    return X_train_std, X_val_std, X_test_std

def evaluate_classification_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    metrics_data = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1
    }

    return metrics_data

def evaluate_multi_label_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    hamming = hamming_loss(y_true, y_pred)

    metrics_data = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Hamming Loss': hamming
    }

    return metrics_data

def evaluate_regression_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)  
    ss_residual = np.sum((y_true - y_pred) ** 2)       
    r2 = 1 - (ss_residual / ss_total)
    
    metrics_data = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R-squared': r2
    }
    
    return metrics_data

def print_metrics(metrics):
    metrics_table = [[key, value] for key, value in metrics.items()]
    print(tabulate(metrics_table, headers=['Metric', 'Score'], tablefmt='grid'))

def print_performance_measures(results):
    result_tuples = list(zip(results['Metric'], results['Score']))
    print(tabulate(result_tuples, headers=["Metric", "Score"], tablefmt="grid"))


wineqt_df = pd.read_csv('data/external/WineQT.csv').drop(columns=['Id']).dropna()
# # 2.1.1
# stats_wqt = wineqt_df.drop(columns=['quality']).describe().T[['mean', 'std', 'min', 'max']]
# stats_wqt.columns = ['Mean', 'Standard Deviation', 'Minimum Value', 'Maximum Value']
# stats_wqt.reset_index(inplace=True)
# stats_wqt.rename(columns={'index': 'Attribute'}, inplace=True)
# with open('assignments/3/results/2.1.1_summary.txt', 'w') as f:
#     f.write(tabulate(stats_wqt, headers='keys', tablefmt='fancy_grid', showindex='False'))

# # 2.1.2
# plt.figure(figsize=(15, 12))
# for i, column in enumerate(wineqt_df.drop(columns=['quality']).columns, 1):
#     plt.subplot(4, 3, i)
#     plt.hist(wineqt_df[column], bins=20, color='skyblue', edgecolor='black')
#     plt.title(column)
#     plt.xlabel('Value')
#     plt.ylabel('Frequency')
# plt.tight_layout()
# plt.savefig('assignments/3/figures/2.1.2_1.png')

# quality_counts = wineqt_df['quality'].value_counts()
# plt.figure(figsize=(9, 9))
# plt.pie(quality_counts, startangle=140, colors=plt.cm.plasma(np.linspace(0, 1, len(quality_counts))))
# plt.title('Distribution of Wine Quality')
# labels = [f'{idx}: {count}' for idx, count in zip(quality_counts.index, quality_counts)]
# plt.legend(labels=labels, title="Quality", loc='upper right')
# plt.axis('equal')
# plt.savefig('assignments/3/figures/2.1.2_2.png')

# plt.figure(figsize=(8, 6))
# quality_counts.sort_index().plot(kind='bar')
# plt.title('Distribution of Wine Quality')
# plt.xlabel('Quality')
# plt.ylabel('Count')
# plt.xticks(rotation=0)
# plt.savefig('assignments/3/figures/2.1.2_3.png')

quality_ohe_df = pd.get_dummies(wineqt_df['quality'], prefix='quality').astype(int)
wineqt_quality_ohe_df = pd.concat([wineqt_df.drop(columns=['quality']), quality_ohe_df], axis=1)

X_train_wqt, y_train_wqt, X_val_wqt, y_val_wqt, X_test_wqt, y_test_wqt = split_data(df=wineqt_quality_ohe_df, target_col_prefix='quality_')

X_train_scaled_wqt, X_val_scaled_wqt, X_test_scaled_wqt = normalize_data(X_train_wqt, X_val_wqt, X_test_wqt)
X_train_std_wqt, X_val_std_wqt, X_test_std_wqt = standardize_data(X_train_wqt, X_val_wqt, X_test_wqt)

# Example usage
# mlp_c = MLP(learning_rate=0.01, epochs=1000, activation_function='sigmoid', input_layer_size=X_train_std_wqt.shape[1], num_hidden_layers=2, neurons_per_layer=[64, 32], output_layer_size=6, optimizer='sgd', problem='classification', early_stopping=True, log_scores=False)
# mlp_c.fit(X_train_std_wqt, y_train_wqt, X_val_std_wqt, y_val_wqt)

# y_train_pred = mlp_c.predict(X_train_std_wqt)
# y_val_pred = mlp_c.predict(X_val_std_wqt)

# train_loss = mlp_c.getLoss(X_train_std_wqt, y_train_wqt)
# val_loss = mlp_c.getLoss(X_val_std_wqt, y_val_wqt)

# train_metrics = evaluate_classification_metrics(np.argmax(y_train_wqt, axis=1), y_train_pred)
# val_metrics = evaluate_classification_metrics(np.argmax(y_val_wqt, axis=1), y_val_pred)

# print(f"Train Loss: {train_loss}")
# print("Train Set Metrics:")
# print_metrics(train_metrics)
# print(f"Validation Loss: {val_loss}")
# print("Val Set Metrics:")
# print_metrics(val_metrics)

# mlp_c.gradient_checking(X_train_std_wqt, y_train_wqt)

best_classifier_model = pd.read_csv('assignments/3/results/2.3.2_hyperparameters_table.csv').iloc[1]
# mlp_c_best = MLP(
#     learning_rate=best_classifier_model['Learning Rate'],
#     epochs=best_classifier_model['Epochs'],
#     activation_function=best_classifier_model['Activation function'],
#     input_layer_size=X_train_std_wqt.shape[1],
#     num_hidden_layers=best_classifier_model['Number of hidden layers'], 
#     neurons_per_layer=ast.literal_eval(best_classifier_model['Neurons per layer']),
#     output_layer_size=6,
#     optimizer=best_classifier_model['Optimizer'],
#     batch_size=best_classifier_model['Batch Size'],
#     problem='classification',
#     early_stopping=False,
#     log_scores=False
# )

# mlp_c_best.fit(X_train_std_wqt, y_train_wqt, X_val_std_wqt, y_val_wqt)

# y_test_pred = mlp_c_best.predict(X_test_std_wqt)
# test_loss = mlp_c_best.getLoss(X_test_std_wqt, y_test_wqt)
# test_metrics = evaluate_classification_metrics(np.argmax(y_test_wqt, axis=1), y_test_pred)
# print(f"Test Loss: {test_loss}")
# print("Test Set Metrics:")
# print_metrics(test_metrics)

activation_functions = ['sigmoid', 'tanh', 'relu', 'linear']
learning_rates = [0.001, 0.01, 0.1, 0.5, 1]
# batch_sizes = [32, 64, 128, 256]

plot_effect_of_non_linearity(X_train_std_wqt, y_train_wqt, best_classifier_model, activation_functions, 'assignments/3/figures/2.5.1.png')
# plot_effect_of_learning_rate(X_train_std_wqt, y_train_wqt, best_classifier_model, learning_rates, 'assignments/3/figures/2.5.2.png')
# plot_effect_of_batch_size(X_train_std_wqt, y_train_wqt, best_classifier_model, batch_sizes, 'assignments/3/figures/2.5.3.png')

# adv_df = pd.read_csv('data/external/advertisement.csv').drop(columns=['city'])
# adv_df['married'] = adv_df['married'].astype(int)
# numerical_features = ['age', 'income', 'married', 'children', 'purchase_amount']
# categorical_features = ['gender', 'education', 'occupation', 'most bought item']
# labels_ohe_df = adv_df['labels'].str.get_dummies(sep=' ').add_prefix('labels_')
# categorical_ohe_df = pd.get_dummies(adv_df[categorical_features])

# final_adv_df = pd.concat([adv_df[numerical_features], categorical_ohe_df, labels_ohe_df], axis=1)

# X_train_adv, y_train_adv, X_val_adv, y_val_adv, X_test_adv, y_test_adv = split_data(df=final_adv_df, target_col_prefix='labels_')

# X_train_scaled_adv, X_val_scaled_adv, X_test_scaled_adv = normalize_data(X_train_adv, X_val_adv, X_test_adv)
# X_train_std_adv, X_val_std_adv, X_test_std_adv = standardize_data(X_train_adv, X_val_adv, X_test_adv)

# mlp_mc_best = MLPMultiLabel(
#     learning_rate=best_classifier_model['Learning Rate'],
#     epochs=best_classifier_model['Epochs'],
#     activation_function=best_classifier_model['Activation function'],
#     input_layer_size=X_train_scaled_adv.shape[1],
#     num_hidden_layers=best_classifier_model['Number of hidden layers'], 
#     neurons_per_layer=ast.literal_eval(best_classifier_model['Neurons per layer']),
#     output_layer_size=8,
#     optimizer=best_classifier_model['Optimizer'],
#     batch_size=best_classifier_model['Batch Size'],
#     early_stopping=False,
#     loss='BCE'
# )
# mlp_mc_best.fit(X_train_scaled_adv, y_train_adv, X_val_scaled_adv, y_val_adv)

# y_train_pred_adv = mlp_mc_best.predict(X_train_scaled_adv)
# y_val_pred_adv = mlp_mc_best.predict(X_val_scaled_adv)
# y_test_pred_adv = mlp_mc_best.predict(X_test_scaled_adv)

# train_loss = mlp_mc_best.getLoss(X_train_scaled_adv, y_train_adv)
# val_loss = mlp_mc_best.getLoss(X_val_scaled_adv, y_val_adv)
# test_loss = mlp_mc_best.getLoss(X_test_scaled_adv, y_test_adv)

# train_metrics = evaluate_multi_label_metrics(y_train_adv, y_train_pred_adv)
# val_metrics = evaluate_multi_label_metrics(y_val_adv, y_val_pred_adv)
# test_metrics = evaluate_multi_label_metrics(y_test_adv, y_test_pred_adv)

# print(f"Train Loss: {train_loss}")
# print("Train Set Metrics:")
# print_metrics(train_metrics)

# print(f"Val Loss: {val_loss}")
# print("Val Set Metrics:")
# print_metrics(val_metrics)

# print(f"Test Loss: {test_loss}")
# print("Test Set Metrics:")
# print_metrics(test_metrics)

# labels_list = labels_ohe_df.columns.tolist()
# labels_list = [label.replace('labels_', '') for label in labels_list]
# print(f"On Train Set:")
# print(classification_report(y_train_adv, y_train_pred_adv, target_names=labels_list))
# print(f"On Validation Set:")
# print(classification_report(y_val_adv, y_val_pred_adv, target_names=labels_list))
# print(f"On Test Set:")
# print(classification_report(y_test_adv, y_test_pred_adv, target_names=labels_list))

# plot_multilabel_confusion_matrices(y_test_adv, y_test_pred_adv, labels_list)

# hd_df = pd.read_csv('data/external/HousingData.csv').dropna()

# stats_hd = hd_df.describe().T[['mean', 'std', 'min', 'max']]
# stats_hd.columns = ['Mean', 'Standard Deviation', 'Minimum Value', 'Maximum Value']
# stats_hd.reset_index(inplace=True)
# stats_hd.rename(columns={'index': 'Attribute'}, inplace=True)
# with open('assignments/3/results/3.1.1_summary.txt', 'w') as f:
#     f.write(tabulate(stats_hd, headers='keys', tablefmt='fancy_grid', showindex='False'))

# plt.figure(figsize=(15, 15))
# for i, column in enumerate(hd_df.columns, 1):
#     plt.subplot(5, 3, i)
#     plt.hist(hd_df[column], bins=20, color='skyblue', edgecolor='black')
#     plt.title(column)
#     plt.xlabel('Value')
#     plt.ylabel('Frequency')
# plt.tight_layout()
# plt.savefig('assignments/3/figures/3.1.2_1.png')

# plt.figure(figsize=(12, 10))
# corr_matrix = hd_df.corr()
# sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
# plt.title('Heatmap of Correlation Matrix')
# plt.savefig('assignments/3/figures/3.1.2_2.png')

# X_train_hd, y_train_hd, X_val_hd, y_val_hd, X_test_hd, y_test_hd = split_data(df=hd_df, target_col_prefix='MEDV')

# X_train_scaled_hd, X_val_scaled_hd, X_test_scaled_hd = normalize_data(X_train_hd, X_val_hd, X_test_hd)
# X_train_std_hd, X_val_std_hd, X_test_std_hd = standardize_data(X_train_hd, X_val_hd, X_test_hd)

# Example usage
# mlp_r = MLP(learning_rate=0.01, epochs=1000, activation_function='sigmoid', input_layer_size=X_train_scaled_hd.shape[1], num_hidden_layers=2, neurons_per_layer=[64, 32], output_layer_size=1, optimizer='sgd', problem='regression', early_stopping=False, log_scores=False)
# mlp_r.fit(X_train_scaled_hd, y_train_hd, X_val_scaled_hd, y_val_hd)

# train_loss = mlp_r.MSE(X_train_scaled_hd, y_train_hd)
# val_loss = mlp_r.MSE(X_val_scaled_hd, y_val_hd)

# print(f"Train MSE Loss: {train_loss}")
# print(f"Validation MSE Loss: {val_loss}")

# mlp_r.gradient_checking(X_train_scaled_hd, y_train_hd)

# best_reg_model = pd.read_csv('assignments/3/results/3.3.2_hyperparameters_table.csv').iloc[0]
# mlp_r_best = MLP(
#     learning_rate=best_reg_model['Learning Rate'],
#     epochs=best_reg_model['Epochs'],
#     activation_function=best_reg_model['Activation function'],
#     input_layer_size=X_train_std_hd.shape[1],
#     num_hidden_layers=best_reg_model['Number of hidden layers'], 
#     neurons_per_layer=ast.literal_eval(best_reg_model['Neurons per layer']),
#     output_layer_size=1,
#     optimizer=best_reg_model['Optimizer'],
#     batch_size=best_reg_model['Batch Size'],
#     problem='regression',
#     early_stopping=False,
#     log_scores=False
# )

# mlp_r_best.fit(X_train_std_hd, y_train_hd)
# y_train_pred = mlp_r_best.predict(X_train_std_hd)
# y_test_pred = mlp_r_best.predict(X_test_std_hd)
# train_metrics = evaluate_regression_metrics(y_train_hd, y_train_pred)
# test_metrics = evaluate_regression_metrics(y_test_hd, y_test_pred)
# print("Train Set Metrics:")
# print_metrics(train_metrics)
# print("Test Set Metrics:")
# print_metrics(test_metrics)

# diabetes_df = pd.read_csv('data/external/diabetes.csv').dropna()

# X_train_d, y_train_d, X_val_d, y_val_d, X_test_d, y_test_d = split_data(df=diabetes_df, target_col_prefix='Outcome')

# X_train_scaled_d, X_val_scaled_d, X_test_scaled_d = normalize_data(X_train_d, X_val_d, X_test_d)
# X_train_std_d, X_val_std_d, X_test_std_d = standardize_data(X_train_d, X_val_d, X_test_d)

# mlp_bce = MLPMultiLabel(learning_rate=0.01, epochs=1000, activation_function='sigmoid', input_layer_size=X_train_std_d.shape[1], num_hidden_layers=0, neurons_per_layer=[], output_layer_size=1, optimizer='batch_gd', early_stopping=False, loss='BCE2')
# mlp_mse = MLPMultiLabel(learning_rate=0.01, epochs=1000, activation_function='sigmoid', input_layer_size=X_train_std_d.shape[1], num_hidden_layers=0, neurons_per_layer=[], output_layer_size=1, optimizer='batch_gd', early_stopping=False, loss='MSE')

# plot_loss_vs_epochs(mlp_bce, X_train_std_d, y_train_d, 'assignments/3/figures/3.5_BCE.png')
# plot_loss_vs_epochs(mlp_mse, X_train_std_d, y_train_d, 'assignments/3/figures/3.5_MSE.png')

# mse_per_datapoint = analyze_mse_loss(mlp_mse, X_test_d, y_test_d)
# print(f"MSE for each test datapoint:")
# print(mse_per_datapoint)

# spotify_df = pd.read_csv('data/interim/cleaned_spotify.csv')

# X_df_s = spotify_df.drop(columns=['track_genre']).to_numpy()
# y_df_s = spotify_df['track_genre'].to_numpy()

# autoencoder = AutoEncoder(
#     learning_rate=0.01,
#     epochs=1000,
#     activation_function='sigmoid',  
#     input_layer_size=X_df_s.shape[1],          
#     num_hidden_layers=1,          
#     neurons_per_layer=[60],   
#     latent_layer_size=3,          
#     optimizer='batch_gd',          
#     early_stopping=False,
#     batch_size=32
# )

# autoencoder.fit(X_df_s)
# X_spotify_latent = autoencoder.get_latent(X_df_s)
# print(X_spotify_latent.shape)
# error = autoencoder.reconstruction_error(X_df_s)
# print(f"Reconstruction Error of Spotify dataset after Encoding: {error}")

# latent_spotify_df = pd.DataFrame(X_spotify_latent, columns=['L1', 'L2', 'L3'])
# latent_spotify_df['track_genre'] = y_df_s

# latent_spotify_df.to_csv('data/interim/latent_spotify_data.csv', index=False)

# spotify_l_df_read = pd.read_csv('data/interim/latent_spotify_data.csv')

# X_train_s, y_train_s, X_val_s, y_val_s, X_test_s, y_test_s = split_data(df=spotify_l_df_read, target_col_prefix='track_genre')

# best_k = 23                          # From Assignment 1
# best_distance_metric = 'manhattan'   # From Assignment 1

# knn = Optimized_KNN(k=best_k, distance_metric=best_distance_metric)
# knn.fit(X_train_s, y_train_s)
# val_measures = knn.evaluate(X_val_s, y_val_s)

# print("Performance Measures of Reduced Val Dataset:")
# print_performance_measures(val_measures)

# genre_ohe_df = pd.get_dummies(spotify_l_df_read['track_genre'], prefix='track_genre').astype(int)

# spotify_ohe_df = pd.concat([spotify_l_df_read.drop(columns=['track_genre']), genre_ohe_df], axis=1)

# X_train_sl, y_train_sl, X_val_sl, y_val_sl, X_test_sl, y_test_sl = split_data(df=spotify_ohe_df, target_col_prefix='track_genre')

# mlp_s = MLP(learning_rate=0.01, epochs=1000, activation_function='sigmoid', input_layer_size=X_train_sl.shape[1], num_hidden_layers=2, neurons_per_layer=[64, 32], output_layer_size=113, optimizer='batch_gd', problem='classification', early_stopping=False, log_scores=False)
# mlp_s.fit(X_train_sl, y_train_sl, X_val_sl, y_val_sl)

# y_train_pred = mlp_s.predict(X_train_sl)
# y_val_pred = mlp_s.predict(X_val_sl)

# train_metrics = evaluate_classification_metrics(np.argmax(y_train_sl, axis=1), y_train_pred)
# val_metrics = evaluate_classification_metrics(np.argmax(y_val_sl, axis=1), y_val_pred)

# train_metrics_h = knn_metrics.Metrics(np.argmax(y_train_sl, axis=1), y_train_pred)
# val_metrics_h = knn_metrics.Metrics(np.argmax(y_val_sl, axis=1), y_val_pred)

# print_metrics(train_metrics)
# print_metrics(val_metrics)

# train_results = {
#     'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1 Score', 
#                 'Micro Precision', 'Micro Recall', 'Micro F1 Score'],
#     'Score': [
#         train_metrics_h.accuracy(),
#         train_metrics_h.macro_average()[0],
#         train_metrics_h.macro_average()[1],
#         train_metrics_h.macro_average()[2],
#         train_metrics_h.micro_average()[0],
#         train_metrics_h.micro_average()[1],
#         train_metrics_h.micro_average()[2]
#     ]
# }

# val_results = {
#     'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1 Score', 
#                 'Micro Precision', 'Micro Recall', 'Micro F1 Score'],
#     'Score': [
#         val_metrics_h.accuracy(),
#         val_metrics_h.macro_average()[0],
#         val_metrics_h.macro_average()[1],
#         val_metrics_h.macro_average()[2],
#         val_metrics_h.micro_average()[0],
#         val_metrics_h.micro_average()[1],
#         val_metrics_h.micro_average()[2]
#     ]
# }

# print_performance_measures(train_results)
# print_performance_measures(val_results)
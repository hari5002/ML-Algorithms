import sys
import os
import numpy as np
import pandas as pd
from tabulate import tabulate
import imageio.v2 as imageio
pd.set_option('display.max_columns', None)

import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from models.knn import knn
from models.linear_regression.linear_regression import Regression
from performance_measures.knn import knn_metrics
from performance_measures.reg import reg_metrics

df = pd.read_csv('data/external/spotify.csv', index_col=0)
df = df.drop_duplicates()
df = df.drop_duplicates(subset=['track_id'])
df = df.drop_duplicates(subset=['artists', 'track_name'])
df = df[df['duration_ms'] != 0]
df['explicit'] = df['explicit'].astype(int)

features = df.drop(columns=['track_id']).columns
numerical_features = [
    'popularity', 'duration_ms', 'danceability', 'energy', 'loudness', 
    'speechiness', 'acousticness', 'instrumentalness', 'liveness', 
    'valence', 'tempo'
]

genre_frequency = df['track_genre'].value_counts()

plt.figure(figsize=(16, 8))
genre_frequency.plot(kind='bar', color='skyblue')
plt.title('Frequency of Genres')
plt.xlabel('Genre')
plt.ylabel('Frequency')
plt.xticks(rotation=90)  
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()  

plt.savefig('assignments/1/figures/2.2.1_1.png', dpi=300)

plt.figure(figsize=(20, 15))
for i, feature in enumerate(numerical_features):
    plt.subplot(4, 3, i + 1)
    plt.hist(df[feature], bins=30, color='skyblue', edgecolor='black')
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('assignments/1/figures/2.2.1_2.png', dpi=300)

plt.figure(figsize=(20, 15))
for i, feature in enumerate(numerical_features):
    plt.subplot(4, 3, i + 1)
    sns.boxplot(x=df[feature], color='lightgreen')
    plt.title(f'Box Plot of {feature}')
    plt.xlabel(feature)

plt.tight_layout()
plt.savefig('assignments/1/figures/2.2.1_3.png', dpi=300)

plt.figure(figsize=(10, 8))
corr_matrix = df[numerical_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap')
plt.savefig('assignments/1/figures/2.2.1_4.png', dpi=300)

plt.figure(figsize=(10, 6))
plt.scatter(df['loudness'], df['energy'], alpha=0.5, color='blue')
plt.title('Loudness vs. Energy')
plt.xlabel('Loudness')
plt.ylabel('Energy')
plt.grid(True)
plt.savefig('assignments/1/figures/2.2.1_5.png', dpi=300)


categorical_features = [
    'artists', 'album_name', 'track_name'
]

features_to_normalize = [
    'popularity', 'duration_ms', 'loudness', 'tempo', 'time_signature'
]

def min_max_scaling(column):
    return (column - column.min()) / (column.max() - column.min())

df_normalized = df.copy()
for col in features_to_normalize:
    df_normalized[col] = min_max_scaling(df[col])

df_one_hot_encoded = pd.get_dummies(df_normalized, columns=['key'], drop_first=True)
one_hot_columns = [col for col in df_one_hot_encoded.columns if col.startswith('key_')]
df_one_hot_encoded[one_hot_columns] = df_one_hot_encoded[one_hot_columns].astype(int)

df_shuffled = df_one_hot_encoded.sample(frac=1, random_state=42).reset_index(drop=True)

train_size_knn = int(0.8 * len(df_shuffled))
test_size_knn = int(0.1 * len(df_shuffled))
val_size1_knn = 100 - train_size_knn - test_size_knn

train_df = df_shuffled[:train_size_knn]
test_df = df_shuffled[train_size_knn:train_size_knn + test_size_knn]
val_df = df_shuffled[train_size_knn + test_size_knn:]

train_X = train_df.drop(columns=['track_genre', 'track_id', 'artists', 'album_name', 'track_name', 'explicit'])
train_y = train_df['track_genre']

test_X = test_df.drop(columns=['track_genre', 'track_id', 'artists', 'album_name', 'track_name', 'explicit'])
test_y = test_df['track_genre']

val_X = val_df.drop(columns=['track_genre', 'track_id', 'artists', 'album_name', 'track_name', 'explicit'])
val_y = val_df['track_genre']


r = []
k_values = range(1, 21, 2)
distance_metrics = ['euclidean', 'manhattan', 'cosine']
for k in k_values:
    for metric in distance_metrics:
        kn = knn.Best_KNN(k=k, distance_metric=metric)
        kn.fit(train_X, train_y, val_X, val_y)
        val_y_pred = kn.predict(val_X)
        h = knn_metrics.Metrics(val_y, val_y_pred)
        acc = h.accuracy()
        r.append((k, metric, acc))

sorted_results = sorted(r, key=lambda x: x[2], reverse=True)

top_result = sorted_results[0]
top_k, top_metric, top_accuracy = top_result
print(f"Top K: {top_k}, Top Metric: {top_metric}, Top Accuracy: {top_accuracy:.4f}")

print("Top 10 {k, distance_metric} pairs:")
for i in range(10):
    print(f"Rank {i+1}: k={sorted_results[i][0]}, metric={sorted_results[i][1]}, accuracy={sorted_results[i][2]:.4f}")


chosen_metric = 'euclidean'
k_values = [result[0] for result in sorted_results if result[1] == chosen_metric]
accuracies = [result[2] for result in sorted_results if result[1] == chosen_metric]

plt.plot(k_values, accuracies, marker='o')
plt.title(f'k vs Accuracy for {chosen_metric} metric')
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.grid(True)
plt.savefig('assignments/1/figures/2.2.1_6.png', dpi=300)
        
data = pd.read_csv('data/external/linreg.csv')

data_shuffled = data.sample(frac=1, random_state=42).reset_index(drop=True)

train_size = int(0.8 * len(data_shuffled))
val_size = int(0.1 * len(data_shuffled))
test_size = int(0.1 * len(data_shuffled))

train_data = data_shuffled[:train_size]
val_data = data_shuffled[train_size:train_size + val_size]
test_data = data_shuffled[train_size + val_size:]

data_reg = pd.read_csv('data/external/regularisation.csv')

data_shuffled_reg = data_reg.sample(frac=1, random_state=42).reset_index(drop=True)

train_size_reg = int(0.8 * len(data_shuffled_reg))
val_size_reg = int(0.1 * len(data_shuffled_reg))
test_size_reg = int(0.1 * len(data_shuffled_reg))

train_data_reg = data_shuffled_reg[:train_size_reg]
val_data_reg = data_shuffled_reg[train_size_reg:train_size_reg + val_size_reg]
test_data_reg = data_shuffled_reg[train_size_reg + val_size_reg:]

X = data_shuffled.iloc[:, :-1].values
y = data_shuffled.iloc[:, -1].values

X_train = train_data.iloc[:, :-1].values
y_train = train_data.iloc[:, -1].values

X_val = val_data.iloc[:, :-1].values
y_val = val_data.iloc[:, -1].values

X_test = test_data.iloc[:, :-1].values 
y_test = test_data.iloc[:, -1].values 

X_reg = data_shuffled_reg.iloc[:, :-1].values
y_reg = data_shuffled_reg.iloc[:, -1].values

X_train_reg = train_data_reg.iloc[:, :-1].values
y_train_reg = train_data_reg.iloc[:, -1].values

X_val_reg = val_data_reg.iloc[:, :-1].values
y_val_reg = val_data_reg.iloc[:, -1].values

X_test_reg = test_data_reg.iloc[:, :-1].values 
y_test_reg = test_data_reg.iloc[:, -1].values


# Task 3.1

learning_rates = [0.001, 0.01, 0.05, 0.1, 0.5]
best_mse = float('inf')
best_lr = 0
best_model = None
for lr in learning_rates:
    model = Regression(k=1, learning_rate=lr, epochs=1000)
    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)
    m = reg_metrics.Metrics(y_val, y_val_pred)
    mse = m.MSE()

    if mse < best_mse:
        best_mse = mse
        best_lr = lr
        best_model = model
    
y_train_pred = best_model.predict(X_train)
y_val_pred = best_model.predict(X_val)
y_test_pred = best_model.predict(X_test)

train_metrics = reg_metrics.Metrics(y_train, y_train_pred)
val_metrics = reg_metrics.Metrics(y_val, y_val_pred)
test_metrics = reg_metrics.Metrics(y_test, y_test_pred)

results = {
    'Metric': ['MSE', 'Standard Deviation', 'Variance'],
    'Train Set': [
        train_metrics.MSE(),
        train_metrics.Std_Dev(),
        train_metrics.Variance()
    ],
    'Validation Set': [
        val_metrics.MSE(),
        val_metrics.Std_Dev(),
        val_metrics.Variance()
    ],
    'Test Set': [
        test_metrics.MSE(),
        test_metrics.Std_Dev(),
        test_metrics.Variance()
    ]
}
print(f"Best Learning rate : {best_lr}")
print(tabulate(results, headers='keys', tablefmt='pretty'))

plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, color='blue', label='Training Set')
plt.scatter(X_val, y_val, color='green', label='Validation Set')
plt.scatter(X_test, y_test, color='red', label='Test Set')

X_sorted = np.sort(X, axis=0)
y_line = best_model.predict(X_sorted)

plt.plot(X_sorted, y_line, color='black', label='Best Fit Line')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression')
plt.legend()
plt.savefig('assignments/1/figures/Task_3.1.png', dpi=300)

# Task 3.1.1

plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, color='blue', label='Training Set')

X_train_sorted = np.sort(X_train, axis=0)
y_line = model.predict(X_train_sorted)

plt.plot(X_train_sorted, y_line, color='black', label='Fitted Line')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression')
plt.legend()
plt.savefig('assignments/1/figures/Task_3.1.1.png', dpi=300)

# Task 3.1.2
res = []
resc = []
for degree in range(1, 22):
    best_mse = float('inf')
    best_lr = 0
    best_model = None
    for l in learning_rates:
        model = Regression(k=degree, learning_rate=l, epochs=1000)
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        m = reg_metrics.Metrics(y_val, y_val_pred)
        mse = m.MSE()

        if mse < best_mse:
            best_mse = mse
            best_lr = l
            best_model = model

    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    train_metrics = reg_metrics.Metrics(y_train, y_train_pred)
    test_metrics = reg_metrics.Metrics(y_test, y_test_pred)
    resc.append({
        'Degree': degree,
        'Best Learning Rate': best_lr,
        'Model': best_model,
        'Train MSE': train_metrics.MSE(),
        'Test MSE': test_metrics.MSE(),
        'Train Std Dev': train_metrics.Std_Dev(),
        'Test Std Dev': test_metrics.Std_Dev(),
        'Train Variance': train_metrics.Variance(),
        'Test Variance': test_metrics.Variance()
    })
    res.append({
        'Degree': degree,
        'Best Learning Rate': best_lr,
        'Train MSE': train_metrics.MSE(),
        'Test MSE': test_metrics.MSE(),
        'Train Std Dev': train_metrics.Std_Dev(),
        'Test Std Dev': test_metrics.Std_Dev(),
        'Train Variance': train_metrics.Variance(),
        'Test Variance': test_metrics.Variance()
    })


print(tabulate(res, headers='keys', tablefmt='pretty'))
best_result = min(resc, key=lambda x: x['Test MSE'])
best_deg = best_result['Degree']
best_test_mse = best_result['Test MSE']

print(f"Best Degree (k) based on Test MSE: {best_deg} - Test MSE: {best_test_mse}")
best_result['Model'].save_parameters('assignments/1/best_model.txt')

# Task 3.1.3
for r in res:
    de =r['Degree']
    if(de % 4 == 0):
        mo = Regression(k=de, learning_rate=r['Best Learning Rate'], epochs=1000)
        mo.fit(X_train, y_train)
        images = []
        for e in range(1000):
            
            filename = f'assignments/1/figures/iteration_{de}_{e + 1}.png'
            if os.path.exists(filename):
                images.append(imageio.imread(filename)) 

        if images:
            imageio.mimsave('assignments/1/figures/degree_{de}.gif', images, fps=3)

# Task 3.2.1
for deg in range(1, 21):
    model = Regression(k=deg, learning_rate=0.01, epochs=1000)
    model.fit(X_train_reg, y_train_reg)


    plt.figure(figsize=(10, 6))
    plt.scatter(X_train_reg, y_train_reg, color='blue', label='Training Set')
    plt.scatter(X_val_reg, y_val_reg, color='green', label='Validation Set')
    plt.scatter(X_test_reg, y_test_reg, color='red', label='Test Set')

    X_sorted_reg = np.sort(X_reg, axis=0)
    y_line_reg = model.predict(X_sorted_reg)
    plt.plot(X_sorted_reg, y_line_reg, color='black', label=f'Degree {deg} Fit')

    plt.title(f'Polynomial Degree : {deg}')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    name = f'assignments/1/figures/Task_3.2.1_{deg}.png'
    plt.savefig(name, dpi=300)

    plt.close()

best_degree_l1 = None
best_mse_l1 = float('inf')
best_degree_l2 = None
best_mse_l2 = float('inf')

for deg in range(1, 21):
    # Initialize models with L1 and L2 regularization
    mo1 = Regression(k=deg, learning_rate=0.01, epochs=1000, regularization='L1', regularization_lambda=0.1)
    mo2 = Regression(k=deg, learning_rate=0.01, epochs=1000, regularization='L2', regularization_lambda=0.1)

    # Fit both models on the training data
    mo1.fit(X_train_reg, y_train_reg)
    mo2.fit(X_train_reg, y_train_reg)

    y_val_pred_l1 = mo1.predict(X_val_reg)
    y_val_pred_l2 = mo2.predict(X_val_reg)

    mse_val_l1 = reg_metrics.Metrics(y_val_reg, y_val_pred_l1).MSE()
    mse_val_l2 = reg_metrics.Metrics(y_val_reg, y_val_pred_l2).MSE()

    if mse_val_l1 < best_mse_l1:
        best_mse_l1 = mse_val_l1
        best_degree_l1 = deg

    if mse_val_l2 < best_mse_l2:
        best_mse_l2 = mse_val_l2
        best_degree_l2 = deg

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))


    axs[0].scatter(X_train_reg, y_train_reg, color='blue', label='Training Set')
    axs[0].scatter(X_val_reg, y_val_reg, color='green', label='Validation Set')
    axs[0].scatter(X_test_reg, y_test_reg, color='red', label='Test Set')
    X_sorted_reg = np.sort(X_reg, axis=0)
    y_line_reg = mo1.predict(X_sorted_reg)
    axs[0].plot(X_sorted_reg, y_line_reg, color='black', label=f'L1 Degree {deg} Fit')
    axs[0].set_title(f'L1 Regularization (Degree {deg})')
    axs[0].set_xlabel('X')
    axs[0].set_ylabel('y')
    axs[0].legend()

    axs[1].scatter(X_train_reg, y_train_reg, color='blue', label='Training Set')
    axs[1].scatter(X_val_reg, y_val_reg, color='green', label='Validation Set')
    axs[1].scatter(X_test_reg, y_test_reg, color='red', label='Test Set')
    y_line_reg = mo2.predict(X_sorted_reg)
    axs[1].plot(X_sorted_reg, y_line_reg, color='black', label=f'L2 Degree {deg} Fit')
    axs[1].set_title(f'L2 Regularization (Degree {deg})')
    axs[1].set_xlabel('X')
    axs[1].set_ylabel('y')
    axs[1].legend()

    name = f'assignments/1/figures/Task_3.2.1_L1_L2_Degree_{deg}.png'
    plt.savefig(name, dpi=300)


    plt.close(fig)

print(f'The degree with the lowest validation set MSE for L1 regularization is {best_degree_l1} with an MSE of {best_mse_l1}.')
print(f'The degree with the lowest validation set MSE for L2 regularization is {best_degree_l2} with an MSE of {best_mse_l2}.')






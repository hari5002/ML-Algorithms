# Assignment 3 Report

## 2 Multi Layer Perceptron Classification
### 2.1 Dataset Analysis and Preprocessing 

- Data Summary: In ./results/2.1.1_summary.txt
    
- Distribution of Attributes:
![img](./figures/2.1.2_1.png)

- Distribution of Labels in the data

 ![img](./figures/2.1.2_2.png)
 ![img](./figures/2.1.2_3.png)

### 2.2 Model Building
- Implemented methods for forward propagation, backpropagation, training,
early stopping, as well as methods for fitting and predicting data. 

- Unit tests for gradient checking is also done.

![img](./figures/2.2.png)

### 2.3 Model Training & Hyperparameter Tuning using W & B
Hyperparameter Tuning was done on these parameters:
```python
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
```
- [W&B link for MLP Classification](https://wandb.ai/hari-chandana-international-institute-of-information-tec/2.3-Hyperparameter%20Tuning?nw=nwuserharichandana)

- Best Hyperparameters obtained are:

![Best](./figures/best_params_c.png)

### 2.4 Evaluating Single-label Classification Model
![Best](./figures/best_test_c.png)

### 2.5 Analyzing Hyperparameter Effects

![Best](./figures/2.5.1.png)

![Best](./figures/2.5.2.png)

![Best](./figures/2.5.3.png)

Observations:
1. Non-linearity: The choice of activation function significantly affects the convergence speed and final loss. ReLU typically leads to faster convergence compared to sigmoid or tanh.
2. Learning Rate: Learning rates between 0.01 and 0.05 provided stable convergence, while too high learning rates can cause instability and early stopping.
3. Batch Size: Smaller batch sizes provide more frequent parameter updates and faster convergence, but may be noisier. Larger batch sizes, although slower, offer more stable learning.

### 2.6 - MultiLabel classification

![Best](./figures/2.6_train.png)

![Best](./figures/2.6_val.png)

![Best](./figures/2.6_test.png)

### 2.7 Analysis

![Best](./figures/2.7_train.png)

![Best](./figures/2.7_val.png)

![Best](./figures/2.7_test.png)

![Best](./figures/confusion_matrix_beauty.png)

![Best](./figures/confusion_matrix_books.png)

![Best](./figures/confusion_matrix_clothing.png)

![Best](./figures/confusion_matrix_electronics.png)

![Best](./figures/confusion_matrix_food.png)

![Best](./figures/confusion_matrix_furniture.png)

![Best](./figures/confusion_matrix_home.png)

![Best](./figures/confusion_matrix_sports.png)

## 3 Multilayer Perceptron Regression
### 3.1 Data Preprocessing

- Data Summary: In ./results/3.1.1_summary.txt

- Distribution of Attributes:
![img](./figures/3.1.2_1.png)

- Correlation between Attributes
![img](./figures/3.1.2_2.png)

### 3.2 MLP Regression Implementation from Scratch
- Implemented methods for forward propagation, backpropagation, training,
early stopping, as well as methods for fitting and predicting data. 

- Unit tests for gradient checking is also done.

### 3.3 Model Training & Hyperparameter Tuning using W & B
Hyperparameter Tuning was done on these parameters:
```python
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
```
- [W&B link for MLP Regression](https://wandb.ai/hari-chandana-international-institute-of-information-tec/3.3-Hyperparameter%20Tuning?nw=nwuserharichandana7)

- Best Hyperparameters obtained are:

![Best](./figures/best_params_r.png)

### 3.4 Evaluating Model
![Best](./figures/best_test_r.png)

### 3.5 MSE vs BCE

![mse vs bce](./figures/3.5_BCE.png)
![mse vs bce](./figures/3.5_MSE.png)

- BCE Loss: Typically converges more quickly in binary classification tasks because it directly optimizes for probabilities. The loss values may show a sharper decline initially, leading to better performance early on.
- MSE Loss: Exhibit slower convergence in classification tasks as it is more sensitive to outliers and does not penalize predictions as effectively as BCE in the context of probabilities.

### 3.6
- High MSE Data Points:
The data points with high MSE indicate cases where the model's predictions deviate significantly from the true target values.

- Low MSE Data Points:
Model seems to perform better on these points compared to those with high MSE.
For certain regions in the feature space, the model, generalizes well, while for others, it struggles.


## 4 Auto Encoders

### 4.1 AutoEncoder implementation from scratch

Implemented autoencoder implementation from scratch and it has 
3 methods
- The initialisation method which initialises the model
- The fit method which trains the model
- The get latent method which will return the reduced dataset. 

### 4.3 AutoEncoder + KNN

![fig](./figures/9.2_A1_Measures.png)
![fig](./figures/9.2_A2_Measures.png)
![fig](./figures/A3_measures.png)

### 4.4 MLP Classification
![fig](./figures/4.4.png)








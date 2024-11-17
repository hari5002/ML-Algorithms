import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
np.random.seed(42)
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
from mpl_toolkits.mplot3d import Axes3D
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from hmmlearn import hmm

from models.kde.kde import KDE
from models.gmm.gmm import GMM

def generate_synthetic_data(noise_level_large, noise_level_small):

    def generate_points_in_circle(center, radius, num_points, noise_level):
        angles = np.random.uniform(0, 2 * np.pi, num_points)
        radii = radius * np.sqrt(np.random.uniform(0, 1, num_points))
        
        x = center[0] + radii * np.cos(angles)
        y = center[1] + radii * np.sin(angles)
        
        x += np.random.normal(0, noise_level, num_points)
        y += np.random.normal(0, noise_level, num_points)
        
        return np.column_stack((x, y))

    points_large = generate_points_in_circle(center=(0, 0), radius=2, num_points=3000, noise_level=noise_level_large)
    points_small = generate_points_in_circle(center=(1, 1), radius=0.3, num_points=500, noise_level=noise_level_small)

    points = np.vstack([points_large, points_small])

    return points

def visualize_data(data, filename):
    x = data[:, 0]
    y = data[:, 1]
    plt.figure(figsize=(8, 8))
    plt.scatter(x, y, color='black', s=1)
    plt.title("Synthetic Dataset")
    plt.xlim((-4, 4))
    plt.ylim((-4, 4))
    plt.savefig(filename, bbox_inches='tight') 

def visualize_mfcc(mfcc, digit, filename):
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfcc, x_axis='time', cmap='viridis')
    plt.colorbar(format='%+2.0f dB')
    plt.xlabel('Time (s)')
    plt.ylabel('MFCC Coefficients')
    n_coeffs = mfcc.shape[0]
    plt.yticks(ticks=range(n_coeffs), labels=[f'{i+1}' for i in range(n_coeffs)])
    plt.title(f'MFCC (Mel-Frequency Cepstral Coefficients) for Digit {digit}')
    plt.tight_layout() 
    plt.savefig(filename, bbox_inches='tight') 

def extract_mfcc_from_wav(file_path):
    y, sr = librosa.load(file_path)  
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)  
    return mfcc

def extract_mfcc_from_folder(folder_path):
    audio_files = [f for f in os.listdir(folder_path) if f.endswith('.wav')]
    data = {}

    for file in audio_files:
        file_path = os.path.join(folder_path, file)
        mfcc = extract_mfcc_from_wav(file_path)
        digit = int(file.split('_')[0]) 
        if digit not in data:
            data[digit] = []
        data[digit].append(mfcc)
    
    return data

audio_data_path = 'data/external/speech digits/recordings'
personal_audio_path = 'data/external/speech digits/acquire_data/personal_recordings'
data = generate_synthetic_data(noise_level_large=0.15, noise_level_small=0.01)
visualize_data(data, 'assignments/5/figures/Task 2_2.png')

kde = KDE(kernel_type='gaussian', bandwidth=0.3)
kde.fit(data)
kde.visualize('assignments/5/figures/KDE.png')

hyperparameter_bandwidths = [0.05, 0.1, 0.3, 0.5, 1, 2]

fig = plt.figure(figsize=(20, 12))
for i, bandwidth in enumerate(hyperparameter_bandwidths):
    ax = fig.add_subplot(2, 3, i + 1, projection='3d')
    kde = KDE(kernel_type='gaussian', bandwidth=bandwidth)
    kde.fit(data)
    x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
    y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                             np.linspace(y_min, y_max, 100))
    grid_points = np.vstack([xx.ravel(), yy.ravel()]).T
    densities = np.array([kde.predict(point) for point in grid_points])
    Z = densities.reshape(xx.shape)
    ax.plot_surface(xx, yy, Z, cmap='Blues', alpha=0.5)
    ax.scatter(data[:, 0], data[:, 1], np.zeros_like(data[:, 0]), color='red', s=5)
    ax.set_title(f"KDE with Bandwidth {bandwidth}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Density")

fig.suptitle("Kernel Density Estimation with Different Bandwidths")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('assignments/5/figures/KDE_bandwidths.png')

hyperparameter_kernels = ['box', 'triangular', 'gaussian']

fig = plt.figure(figsize=(20, 6))
for i, kernel in enumerate(hyperparameter_kernels):
    ax = fig.add_subplot(1, 3, i + 1, projection='3d')
    kde = KDE(kernel_type=kernel, bandwidth=0.3)
    kde.fit(data)
    x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
    y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    grid_points = np.vstack([xx.ravel(), yy.ravel()]).T
    densities = np.array([kde.predict(point) for point in grid_points])
    Z = densities.reshape(xx.shape)
    ax.plot_surface(xx, yy, Z, cmap='Blues', alpha=0.5)
    ax.scatter(data[:, 0], data[:, 1], np.zeros_like(data[:, 0]), color='red', s=5)
    ax.set_title(f"KDE with Kernel Type: {kernel}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Density")

fig.suptitle("Kernel Density Estimation with Different Kernel Types")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('assignments/5/figures/KDE_kernels.png')

gmm = GMM(k=2)
gmm.fit(data)
cluster_assignments = gmm.predict(data)
cluster_centers = gmm.means
plt.figure(figsize=(8, 8))
plt.scatter(data[:, 0], data[:, 1], c=cluster_assignments, cmap='viridis', s=6)
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], c='red', marker='x', s=50)
plt.title('GMM Clusters with k=2')
plt.xlim((-4, 4))
plt.ylim((-4, 4))
plt.xlabel('x')
plt.ylabel('y')
plt.savefig('assignments/5/figures/GMM_2.png')

k_values = [3, 4, 5]
plt.figure(figsize=(18, 6))

for idx, k in enumerate(k_values):
    gmm_k = GMM(k=k)
    gmm_k.fit(data)
    cluster_assignments = gmm_k.predict(data)
    cluster_centers = gmm_k.means
    
    plt.subplot(1, len(k_values), idx + 1)
    plt.scatter(data[:, 0], data[:, 1], c=cluster_assignments, cmap='viridis', s=6)
    plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], marker='x', s=50, c='red')
    plt.title(f'GMM Clusters with k={k}')
    plt.xlabel('x')
    plt.ylabel('y')

plt.tight_layout()
plt.savefig('assignments/5/figures/GMM_k.png')

gmm = GMM(k=2)
gmm.fit(data)
cluster_centers = gmm.means
covariances = gmm.covariances
mixing_weights = gmm.mixing_weights
x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
grid_points = np.vstack([xx.ravel(), yy.ravel()]).T

densities = np.zeros((len(grid_points), gmm.k))
for j in range(gmm.k):
    densities[:, j] = multivariate_normal.pdf(grid_points, mean=cluster_centers[j], cov=covariances[j])

weighted_densities = np.dot(densities, mixing_weights)
weighted_densities = weighted_densities.reshape(xx.shape)
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(xx, yy, weighted_densities, cmap='viridis')
fig.colorbar(surf, ax=ax)
ax.scatter(data[:, 0], data[:, 1], np.zeros_like(data[:, 0]))
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("Density")
plt.tight_layout()
plt.savefig('assignments/5/figures/GMM_2_Density.png')

k_values = [3, 4, 5]

for k in k_values:
    gmm_k = GMM(k=k)
    gmm_k.fit(data)
    cluster_assignments = gmm_k.predict(data)
    cluster_centers = gmm_k.means
    covariances = gmm_k.covariances
    mixing_weights = gmm_k.mixing_weights

    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.scatter(data[:, 0], data[:, 1], c=cluster_assignments, cmap='viridis', s=6)
    ax1.scatter(cluster_centers[:, 0], cluster_centers[:, 1], marker='x', s=50, c='red')
    ax1.set_title(f'GMM Clusters with k={k}')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')

    x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
    y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
    grid_points = np.vstack([xx.ravel(), yy.ravel()]).T

    densities = np.zeros((len(grid_points), gmm_k.k))
    for j in range(gmm_k.k):
        densities[:, j] = multivariate_normal.pdf(grid_points, mean=cluster_centers[j], cov=covariances[j])

    weighted_densities = np.dot(densities, mixing_weights)
    weighted_densities = weighted_densities.reshape(xx.shape)

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf = ax2.plot_surface(xx, yy, weighted_densities, cmap='viridis')
    fig.colorbar(surf, ax=ax2)
    ax2.set_title(f'Density with k={k}')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('Density')

    plt.tight_layout()
    plt.savefig(f'assignments/5/figures/GMM_{k}_Density.png')

audio_data = extract_mfcc_from_folder(audio_data_path)
personal_data = extract_mfcc_from_folder(personal_audio_path)
visualize_mfcc(audio_data[4][9], 4, 'assignments/5/figures/MFCC_HeatMap_4.png')
visualize_mfcc(audio_data[7][100], 7, 'assignments/5/figures/MFCC_HeatMap_7.png')
visualize_mfcc(audio_data[1][50], 1, 'assignments/5/figures/MFCC_HeatMap_1.png')

def split_data(data, test_size=0.2, random_state=42):
    train_data = {}
    test_data = {}
    
    for digit, mfcc_list in data.items():
        train_mfccs, test_mfccs = train_test_split(
            mfcc_list, test_size=test_size, random_state=random_state
        )
        train_data[digit] = train_mfccs
        test_data[digit] = test_mfccs
    
    return train_data, test_data

def train_hmm_models(train_data):
    models = {}
    for digit, mfcc_list in train_data.items():
        flattened_data = np.concatenate([mfcc.T for mfcc in mfcc_list])  
        lengths = [mfcc.shape[1] for mfcc in mfcc_list]
        model = hmm.GaussianHMM(n_components=10, covariance_type="diag", n_iter=1000)
        model.fit(flattened_data, lengths)  
        
        models[digit] = model
    
    return models

def predict_digit(test_sample, models):
    log_likelihoods = {}
    for digit, model in models.items():
        log_likelihoods[digit] = model.score(test_sample)
        
    predicted_digit = max(log_likelihoods, key=log_likelihoods.get)
    return predicted_digit

def evaluate(models, test_data):
    correct_predictions = 0
    total = 0
    for true_digit, mfcc_list in test_data.items():
        for mfcc in mfcc_list:
            predicted_digit = predict_digit(mfcc.T, models)
            if predicted_digit == true_digit:
                correct_predictions += 1
            total += 1
    accuracy = correct_predictions / total
    return accuracy

train_data, test_data = split_data(audio_data, test_size=0.2)
hmm_models = train_hmm_models(train_data)
train_acc = evaluate(hmm_models, train_data)
print(f"\n\nRecognition Accuracy(Train Set): {train_acc * 100:.2f}%\n")
test_acc = evaluate(hmm_models, test_data)
print(f"\n\nRecognition Accuracy(Test Set): {test_acc * 100:.2f}%\n")
personal_acc = evaluate(hmm_models, personal_data)
print(f"\n\nRecognition Accuracy(Personal Dataset): {personal_acc * 100:.2f}%")


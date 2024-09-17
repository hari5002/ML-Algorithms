import sys
import os
import time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import scipy.cluster.hierarchy as hc

from models.k_means.k_means import KMeans
from models.gmm.gmm import GMM
from models.pca.pca import PCA
from models.knn.knn import Optimized_KNN

def print_performance_measures(results):
    result_tuples = list(zip(results['Metric'], results['Score']))
    print(tabulate(result_tuples, headers=["Metric", "Score"], tablefmt="grid"))

def print_clusters(labels_df):
    pivot_df = labels_df.pivot(columns='Cluster', values='Word')
    pivot_df = pivot_df.fillna('')
    pivot_df = pivot_df.reset_index(drop=True)
    table_str = tabulate(pivot_df, headers='keys', tablefmt='grid', showindex=False)
    print(table_str)

df = pd.read_feather('data/external/word-embeddings.feather')
df_words = df['words'].to_numpy()
df_vit = df['vit'].to_numpy()
X = np.stack(df_vit)

def elbow_method_plot(X, K, filename):
    wcss = []
    for k in range(1, K + 1):
        kmeans = KMeans(k=k)
        kmeans.fit(X)
        labels = kmeans.predict(X)
        cost = kmeans.getCost(X, labels)
        wcss.append(cost)
        print(f"WCSS for k={k}: {cost}")

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, K + 1), wcss, marker='o')
    plt.title('Elbow Method for Optimal k')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('WCSS')
    plt.xticks(range(1, K + 1))
    plt.grid(True)
    plt.savefig(filename)
    plt.close()

def bic_aic_plot(X, K, filename):
    bic_scores = []
    aic_scores = []

    k_range = range(1, K + 1)

    for k in k_range:
        gmm = GMM(k=k)
        gmm.fit(X)
        bic = gmm.getBIC(X)
        aic = gmm.getAIC(X)
        bic_scores.append(bic)
        aic_scores.append(aic)

    optimal_k_bic = k_range[np.argmin(bic_scores)]
    optimal_k_aic = k_range[np.argmin(aic_scores)]

    plt.figure(figsize=(10, 6))
    plt.plot(k_range, bic_scores, label='BIC', marker='o')
    plt.plot(k_range, aic_scores, label='AIC', marker='o')
    plt.plot(optimal_k_bic, bic_scores[np.argmin(bic_scores)], 'ro', label = 'Optimal BIC') 
    plt.plot(optimal_k_aic, aic_scores[np.argmin(aic_scores)], 'go', label='Optimal AIC')  
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Score')
    plt.title('BIC and AIC Scores vs Number of Clusters using own GMM')
    plt.legend()
    plt.savefig(filename)
    plt.close()

    return optimal_k_bic, optimal_k_aic

def bic_aic_plot_sklearn(X, K, filename):
    bic_scores = []
    aic_scores = []

    k_range = range(1, K + 1)

    for k in k_range:
        gmm = GaussianMixture(n_components=k)
        gmm.fit(X)
        bic_scores.append(gmm.bic(X))
        aic_scores.append(gmm.aic(X))

    optimal_k_bic = k_range[np.argmin(bic_scores)]
    optimal_k_aic = k_range[np.argmin(aic_scores)]

    plt.figure(figsize=(10, 6))
    plt.plot(k_range, bic_scores, label='BIC', marker='o')
    plt.plot(k_range, aic_scores, label='AIC', marker='o')
    plt.plot(optimal_k_bic, bic_scores[np.argmin(bic_scores)], 'ro', label = 'Optimal BIC') 
    plt.plot(optimal_k_aic, aic_scores[np.argmin(aic_scores)], 'go', label='Optimal AIC') 
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Score')
    plt.title('BIC and AIC Scores vs Number of Clusters using sklearn GMM')
    plt.legend()
    plt.savefig(filename)
    plt.close()

    return optimal_k_bic, optimal_k_aic

# 3.2
elbow_method_plot(X, 10, 'assignments/2/figures/3.2_Elbow_Method.png')

kmeans1 = 2   # From Elbow plot

kmeans1_model = KMeans(k=kmeans1)
kmeans1_model.fit(X)
kmeans1_labels = kmeans1_model.predict(X)
kmeans1_wcss = kmeans1_model.getCost(X, kmeans1_labels)

print(f"WCSS for kmeans1({kmeans1}): {kmeans1_wcss}")

kmeans1_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': kmeans1_labels
})
print_clusters(kmeans1_df)

# 4.2
optimal_k_bic, optimal_k_aic = bic_aic_plot(X, 10, 'assignments/2/figures/4.2_BIC_AIC.png')
print(f"Optimal number of clusters based on BIC using own GMM: {optimal_k_bic}")
print(f"Optimal number of clusters based on AIC using own GMM: {optimal_k_aic}")

optimal_k_bic_sklearn, optimal_k_aic_sklearn = bic_aic_plot_sklearn(X, 10, 'assignments/2/figures/4.2_BIC_AIC_sklearn_gmm.png')
print(f"Optimal number of clusters based on BIC using sklearn GMM: {optimal_k_bic_sklearn}")
print(f"Optimal number of clusters based on AIC using sklearn GMM: {optimal_k_aic_sklearn}")

gmm1 = optimal_k_bic   # Optimal number of clusters using BIC
gmm1_model = GMM(k=gmm1)
gmm1_model.fit(X)
gmm1_labels = gmm1_model.predict(X)
gmm1_weights, gmm1_means, gmm1_covariances = gmm1_model.getParams()
gmm1_likelihood = gmm1_model.getLikelihood(X)

print(f"Weights for gmm1({gmm1}) using own GMM: {gmm1_weights}")
print(f"Likelihood for gmm1({gmm1}) using own GMM: {gmm1_likelihood}")

gmm1_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': gmm1_labels
})
print_clusters(gmm1_df)

gmm1_model_sklearn = GaussianMixture(n_components=gmm1)
gmm1_model_sklearn.fit(X)
gmm1_labels_sklearn = gmm1_model_sklearn.predict(X)
gmm1_weights_sklearn = gmm1_model_sklearn.weights_
gmm1_means_sklearn = gmm1_model_sklearn.means_
gmm1_covariances_sklearn = gmm1_model_sklearn.covariances_
gmm1_likelihood_sklearn = gmm1_model_sklearn.score(X) * X.shape[0]

print(f"Weights for gmm1({gmm1}) using sklearn GMM: {gmm1_weights_sklearn}")
print(f"Likelihood for gmm1({gmm1}) using sklearn GMM: {gmm1_likelihood_sklearn}")

gmm1_df_sklearn = pd.DataFrame({
    'Word': df_words,
    'Cluster': gmm1_labels_sklearn
})
print_clusters(gmm1_df_sklearn)

# 5.2
pca_2d = PCA(n_components=2)
pca_2d.fit(X)
X_reduced_2d = pca_2d.transform(X)

print("PCA 2D check:", pca_2d.checkPCA(X))  

plt.figure(figsize=(8, 6))
plt.scatter(X_reduced_2d[:, 0], X_reduced_2d[:, 1], c='green', s=5)
plt.title("2D PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")      
plt.savefig('assignments/2/figures/5.2_2D_PCA.png')
plt.close()

pca_3d = PCA(n_components=3)
pca_3d.fit(X)
X_reduced_3d = pca_3d.transform(X)

print("PCA 3D check:", pca_3d.checkPCA(X))

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_reduced_3d[:, 0], X_reduced_3d[:, 1], X_reduced_3d[:, 2], c='blue', s=5)
ax.set_title("3D PCA")
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.set_zlabel("Principal Component 3")
plt.savefig('assignments/2/figures/5.2_3D_PCA.png')
plt.close()

# 5.3
k2 = 3   # Number of clusters estimated from the 2D visualization of the dataset

# 6.1
k2_kmeans_model = KMeans(k=k2)
k2_kmeans_model.fit(X)
k2_kmeans_labels = k2_kmeans_model.predict(X)
k2_kmeans_wcss = k2_kmeans_model.getCost(X, k2_kmeans_labels)

print(f"WCSS for k2 KMeans({k2}): {k2_kmeans_wcss}")

k2_kmeans_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': k2_kmeans_labels
})
print_clusters(k2_kmeans_df)

# 6.2
pca_scree = PCA(n_components=20)  
pca_scree.fit(X)
pca_scree.scree_plot('assignments/2/figures/6.2_Scree_Plot.png')

optimal_num_dimensions = 5  # Optimal number of dimensions for reduction obtained from Scree plot

pca_optimal = PCA(n_components=optimal_num_dimensions)
pca_optimal.fit(X)
reduced_dataset = pca_optimal.transform(X)

elbow_method_plot(reduced_dataset, 10, 'assignments/2/figures/6.2_Elbow_Method.png')

kmeans3 = 6   # From Elbow plot

kmeans3_model = KMeans(k=kmeans3)
kmeans3_model.fit(reduced_dataset)
kmeans3_labels = kmeans3_model.predict(reduced_dataset)
kmeans3_wcss = kmeans3_model.getCost(reduced_dataset, kmeans3_labels)

print(f"WCSS for kmeans3({kmeans3}): {kmeans3_wcss}")

kmeans3_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': kmeans3_labels
})
print_clusters(kmeans3_df)

# 6.3
k2_gmm_model = GMM(k=k2)
k2_gmm_model.fit(X)
k2_gmm_labels = k2_gmm_model.predict(X)
k2_gmm_weights, k2_gmm_means, k2_gmm_covariances = k2_gmm_model.getParams()
k2_gmm_likelihood = k2_gmm_model.getLikelihood(X)

print(f"Weights for k2 GMM({k2}): {k2_gmm_weights}")
print(f"Likelihood for k2 GMM({k2}): {k2_gmm_likelihood}")

k2_gmm_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': k2_gmm_labels
})
print_clusters(k2_gmm_df)

# 6.4
optimal_k_bic_reduced, optimal_k_aic_reduced = bic_aic_plot(reduced_dataset, 10, 'assignments/2/figures/6.4_BIC_AIC.png')
print(f"Optimal number of clusters based on BIC using own GMM: {optimal_k_bic_reduced}")
print(f"Optimal number of clusters based on AIC using own GMM: {optimal_k_aic_reduced}")

optimal_k_bic_reduced_sklearn, optimal_k_aic_reduced_sklearn = bic_aic_plot_sklearn(reduced_dataset, 10, 'assignments/2/figures/6.4_BIC_AIC_sklearn_gmm.png')
print(f"Optimal number of clusters based on BIC using sklearn GMM: {optimal_k_bic_reduced_sklearn}")
print(f"Optimal number of clusters based on AIC using sklearn GMM: {optimal_k_aic_reduced_sklearn}")

gmm3 = optimal_k_bic_reduced   # Optimal no.of clusters using BIC on reduced dataset

gmm3_model = GMM(k=gmm3)
gmm3_model.fit(reduced_dataset)  
gmm3_labels = gmm3_model.predict(reduced_dataset)
gmm3_weights, gmm3_means, gmm3_covariances = gmm3_model.getParams()
gmm3_likelihood = gmm3_model.getLikelihood(reduced_dataset)

print(f"Weights for gmm3({gmm3}) using own GMM: {gmm3_weights}")
print(f"Likelihood for gmm3({gmm3}) using own GMM: {gmm3_likelihood}")

gmm3_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': gmm3_labels
})
print_clusters(gmm3_df)

# 7.1
silhouette_kmeans1 = silhouette_score(X, kmeans1_labels)
silhouette_k2_kmeans = silhouette_score(X, k2_kmeans_labels)
silhouette_kmeans3 = silhouette_score(reduced_dataset, kmeans3_labels)

silhouette_scores = [silhouette_kmeans1, silhouette_k2_kmeans, silhouette_kmeans3]
inertia_values = [kmeans1_wcss, k2_kmeans_wcss, kmeans3_wcss]
kmeans_methods = [f"kmeans1({kmeans1})", f"k2({k2})", f"kmeans3({kmeans3})"]

plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
plt.bar(kmeans_methods, silhouette_scores, color='skyblue')
plt.title('Silhouette Scores')
plt.xlabel('KMeans Models')
plt.ylabel('Score')

plt.subplot(1, 2, 2)
plt.bar(kmeans_methods, inertia_values, color='lightcoral')
plt.title('WCSS')
plt.xlabel('KMeans Models')
plt.ylabel('Inertia')

plt.tight_layout()
plt.savefig('assignments/2/figures/7.1_KMeans.png')
plt.close()

k_kmeans = kmeans3   # From analysis
k_kmeans_model = kmeans3_model
k_kmeans_labels = kmeans3_labels
k_kmeans_wcss = kmeans3_wcss

# 7.2
likelihood_values = [gmm1_likelihood, k2_gmm_likelihood, gmm3_likelihood]
gmm_methods = [f"gmm1({gmm1})", f"k2({k2})", f"gmm3({gmm3})"]
plt.figure(figsize=(10, 6))
plt.bar(gmm_methods, likelihood_values, color=['blue', 'green', 'orange'])
plt.xlabel('GMM Models')
plt.ylabel('Log-Likelihood')
plt.title('Log-Likelihood of Different GMM Models')

plt.tight_layout()
plt.savefig('assignments/2/figures/7.2_GMM.png')
plt.close()

k_gmm = k2    # From analysis
k_gmm_model = k2_gmm_model
k_gmm_labels = k2_gmm_labels
k_gmm_likelihood = k2_gmm_likelihood

# 7.3
silhouette_kmeans = silhouette_score(reduced_dataset, k_kmeans_labels)
silhouette_gmm = silhouette_score(X, k_gmm_labels)
k_values = [f"k_kmeans({k_kmeans})", f"k_gmm({k_gmm})"]
plt.figure(figsize=(10, 6))
plt.bar(k_values, [silhouette_kmeans, silhouette_gmm], color=['aquamarine', 'pink'])
plt.title('Silhouette Scores')
plt.xlabel('Models')
plt.ylabel('Score')
plt.tight_layout()
plt.savefig('assignments/2/figures/7.3_KMeans_GMM.png')
plt.close()

# 8
linkage_methods = ['single', 'complete', 'average', 'ward']
distance_metrics = ['euclidean', 'cityblock', 'cosine']  

for method in linkage_methods:
    for metric in distance_metrics:
        Z = hc.linkage(X, method=method, metric=metric)
        plt.figure(figsize=(20, 8))
        hc.dendrogram(Z, labels=df_words)
        plt.title(f'Dendrogram ({method} linkage, {metric} distance)')
        plt.xlabel('Words')
        plt.ylabel('Cluster Distance')
        plt.xticks(rotation=90)
        filename = f'assignments/2/figures/8_{method}_{metric}.png'
        plt.savefig(filename)
        plt.close()
        if(method == 'ward' and metric == 'euclidean'):
            break

best_linkage_method = 'ward' # From analysis

k_best1 = k_kmeans
k_best2 = k_gmm

kmeans_linkage = hc.linkage(reduced_dataset, method=best_linkage_method, metric='euclidean')
gmm_linkage = hc.linkage(X, method=best_linkage_method, metric='euclidean')

kmeans_clusters = hc.fcluster(kmeans_linkage, t=k_best1, criterion='maxclust')
gmm_clusters = hc.fcluster(gmm_linkage, t=k_best2, criterion='maxclust')

kmeans_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': kmeans_clusters
})

gmm_df = pd.DataFrame({
    'Word': df_words,
    'Cluster': gmm_clusters
})

print(f"Clusters obtained from dendrogram by cutting at kbest1({k_best1}):")
print_clusters(kmeans_df)
print(f"Clusters obtained from dendrogram by cutting at kbest2({k_best2}):")
print_clusters(gmm_df)

# 9.1

spotify_df = pd.read_csv('data/interim/cleaned_spotify.csv')

X_df = spotify_df.drop(columns=['track_genre'])
y_df = spotify_df['track_genre']

spotify_X = X_df.values
pca_spotify = PCA(n_components=X_df.shape[1])
pca_spotify.fit(spotify_X)
pca_spotify.scree_plot('assignments/2/figures/9.1_Scree_Plot.png')

optimal_num_dimensions_spotify = 3   # Optimal number of dimensions for reduction obtained from Scree plot

pca_optimal_spotify = PCA(n_components=optimal_num_dimensions_spotify)
pca_optimal_spotify.fit(spotify_X)
reduced_spotify_X = pca_optimal_spotify.transform(spotify_X)

reduced_spotify_df = pd.DataFrame(reduced_spotify_X, columns=['PC1', 'PC2','PC3'])
reduced_spotify_df['track_genre'] = y_df

reduced_spotify_df_shuffled = reduced_spotify_df.sample(frac=1, random_state=42).reset_index(drop=True)

train_size = int(0.8 * len(reduced_spotify_df_shuffled))
test_size = int(0.1 * len(reduced_spotify_df_shuffled))
val_size = 100 - train_size - test_size

train_df = reduced_spotify_df_shuffled[:train_size]
test_df = reduced_spotify_df_shuffled[train_size:train_size + test_size]
val_df = reduced_spotify_df_shuffled[train_size + test_size:]

train_X = train_df.drop(columns=['track_genre'])
train_y = train_df['track_genre']

test_X = test_df.drop(columns=['track_genre'])
test_y = test_df['track_genre']

val_X = val_df.drop(columns=['track_genre'])
val_y = val_df['track_genre']

# 9.2
best_k = 23                          # From Assignment 1
best_distance_metric = 'manhattan'   # From Assignment 1

start_time_complete = time.time()
knn = Optimized_KNN(k=best_k, distance_metric=best_distance_metric)
knn.fit(train_X.to_numpy(), train_y.to_numpy())
perform_measures = knn.evaluate(val_X.to_numpy(), val_y.to_numpy())
end_time_complete = time.time()

inference_time_A2 = end_time_complete - start_time_complete
inference_time_A1 = 58.81946539878845
print("Performance Measures of Reduced Dataset:")
print_performance_measures(perform_measures)

datasets = ['Complete Dataset', 'Reduced Dataset']
times = [inference_time_A1, inference_time_A2]

plt.figure(figsize=(10, 6))
plt.bar(datasets, times, color=['blue', 'orange'])
plt.ylabel('Inference Time (seconds)')
plt.title('KNN Inference Time Comparison')
plt.tight_layout()
plt.savefig('assignments/2/figures/9.2_Inference_time_plot.png')
plt.close()

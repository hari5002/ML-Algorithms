 # Assignment 2 Report

## 3 K-Means Clustering
### 3.1 

- Implemented the K-means Clustering Class that replicates the core 
   functionalities of the built-in K-means library, including methods such as `fit()`
   and `predict()` and `getCost()`

- The `fit()` function trains the K-means model by finding the k optimal
   cluster centroids based on the input data.

- The `predict()` method assigns a cluster number to each data point based
   on the optimal centroids determined by the fit() function.

- The `getCost()` method returns the cost of K-Means which is the Within-
   Cluster Sum of Squares (WCSS)

$$
WCSS = \sum_{i=1}^{k} \sum_{x \in C_i} ||x - \mu_i||^2
$$


### 3.2
Elbow method
 ![k_means_elbow_method](./figures/3.2_Elbow_Method.png)

   From the elbow plot, we can say *kmeans1 = 2*
   and then I performed K-Means clustering on the dataset using the
   number of clusters as kmeans1 and printed WCSS value.


## 4 Guassian Mixture Models
### 4.1 

-  Implemented GMM class which includes methods `fit()`, `getParams()`, `getMembership()` and `getLikelihood()`
-  I got underflow error and I got `nan` values when Covariance matrix of each Gaussian component is initialized as $$ A \cdot A^T $$ where A is a random matrix of dimensions num_features * num_features and responsibilities in `expectation step` are calculated without using log.

### 4.2

-  My GMM() class worked after using logarithms for calculating responsibilities in `expectation step` and used logarithms for calculating Likelihood.
   Because logarithms have ability to handle small probabilities especially 
   in high dimensional data.

-  AIC and BIC were computed for each value of k using the log-likelihood of 
   the model and the number of parameters. Both criteria penalize more complex models 

   AIC = 2 * num params - 2 * log likelihood

   BIC = log(number of samples) * num params -  2 * log likelihood

![gmm_aic_bic](./figures/4.2_BIC_AIC.png)
![gmm_aic_bic](./figures/4.2_BIC_AIC_sklearn_gmm.png)

-  Optimal Clusters: Red point indicates optimal number of clusters using BIC and Green point indicates optimal number of clusters using AIC.

-  For my GMM class and sklearn GMM using BIC, optimal number of clusters obtained, *gmm = 1*

## 5 PCA
### 5.1 

-  Implemented PCA class to perform dimensionality reduction and evaluate 
   reconstruction errors and includes methods like `fit()`, `transform()` and `checkPCA()`

### 5.2 

-  2D PCA: Reduced data to 2 dimensions, transformed, and reconstructed it. 
-  3D PCA: Reduced data to 3 dimensions, transformed, and reconstructed it. 
-  Verified the functionality of the class using the checkPCA method and printed in terminal.

![2D scatter plot](./figures/5.2_2D_PCA.png)
![3D scatter plot](./figures/5.2_3D_PCA.png)


### 5.3
Data Analysis 
   PCA Axes: Principal components (PCs) represent directions of maximum variance in the data. 
   PC1 captures the most variance, followed by PC2 and PC3.

   Plots:
   2D Plot: Looking for visible clusters or groups of datapoints from 2D visualization of data,
   3D Plot provides additional perspective for identifying clusters or patterns.

   Estimating *k2 = 3*


## 6 PCA + Clustering
### 6.1 

   Performed K-means clustering on the dataset using the number of clusters
   estimated from the 2D visualization of the dataset (k2)

### 6.2
![ScreePlot](./figures/6.2_Scree_Plot.png)
-  Optimal Number of dimensions obtained from Scree plot is 5.

![Elbowmethod](./figures/6.2_Elbow_Method.png)
-  Optimal Number of clusters obtained for reduced dataset from Elbow method is 6. 
   *kmeans3 = 6*
- Performed K-means clustering on the reduced dataset using number of clus-
ters as `kmeans3`

### 6.3 
-  Performed GMM on the dataset using the number of clusters estimated from the 2D visualization (k2)

### 6.4
-  Evaluation Metrics: BIC (Bayesian Information Criterion) and AIC (Akaike Information Criterion) are computed for each k using both own GMM class and sklearn GMM class.
![aic_bic](./figures/6.4_BIC_AIC.png)
![aic_bic](./figures/6.4_BIC_AIC_sklearn_gmm.png)

-   BIC and AIC vs Number of Clusters: Plots showing the variation of BIC and AIC with different numbers of clusters.
   Optimal Clusters: Red point indicates optimal number of clusters using BIC and Green point indicates optimal number of clusters using AIC
   *gmm3 = 2 or 3* using BIC.

-  Performed GMM clustering on the reduced dataset using number of clus-
ters as `gmm3`

## 7 Clustering Analysis 
### 7.1 

   K-Means Cluster Analysis
   Clusters Tested:

   *kmeans1 : 2*
   *k2 : 3*
   *kmeans3 : 6*

![Kmeans comparision](./figures/7.1_KMeans.png)

   WCSS is less and Silhoutte score is more for *kmeans3 = 6* indicating more similarity in the clusters and more separation between clusters. The best k for which the clustering results are most coherent and interpretable is *kmeans3 = 6*.

### 7.2

   GMM Cluster Analysis
   Clusters Tested:

   *gmm1 : 1*
   *k2 : 3*
   *gmm3 : 2 or 3*

![GMM comparision](./figures/7.2_GMM.png)

   Log-Likelihood vs Number of Clusters: Plots the log-likelihood against the number of clusters to visualize how model fit changes with different cluster numbers.

   Log-likelihood is more for *k2 = 3* indicating that the model with current parameters are more likely to generate the data.

### 7.3

![kmeans Vs Gmm](./figures/7.3_KMeans_GMM.png)

-  From the plot, since Silhoutte score is more for *kmeans = 6* which represent that the clusters are more separated and this k value has less WCSS value indicating more similarity within the clusters from the above plots.

## 8 Hirearchial Clustering

### 8.1
   Linkage Methods Tested:

-  Single, Complete, Average with Cityblock distance, Cosine distance, Euclidean distance and Ward (with Euclidean distance only)

-  Plotted Dendrograms for each combination of linkage method and distance metric.

![Dendrograms](./figures/8_average_cityblock.png)

![Dendrograms](./figures/8_average_cosine.png)

![Dendrograms](./figures/8_average_euclidean.png)

![Dendrograms](./figures/8_complete_cityblock.png)

![Dendrograms](./figures/8_complete_cosine.png)

![Dendrograms](./figures//8_complete_euclidean.png)

![Dendrograms](./figures/8_single_cityblock.png)

![Dendrograms](./figures/8_single_cosine.png)

![Dendrograms](./figures/8_single_euclidean.png)

![Dendrograms](./figures/8_ward_euclidean.png)
### 8.2
   I found the Best Linkage Method is Ward from the graphs plotted.

   Ward Linkage with Euclidean Distance was chosen based on visualization and suitability.

### 8.3
-  Created clusters by cutting the dendrogram at the points corresponding to kbest1 (the best k from K-means clustering) and kbest2 (the best k from GMM clustering). 
*kbest1 = 6* and *kbest2 = 3*

-  Performed K-Means clustering using kbest1(6) and GMM using kbest2(3) and 
   printing the resulting clusters in terminal and found that almost all points are grouped similarly as obtained from Hierarchical Clustering.


## 9 Nearest Neighbour Search
### 9.1
- Used the Spotify dataset after preprocessing the data from `data/interim` folder and generated a scree plot to determine the optimal number of dimensions for reduction. 
![scree_plot](./figures/9.1_Scree_Plot.png)
From the scree plot, Optimal number of dimensions found are 3 and reduced the spotify dataset to optimal number of dimensions obtained.

-   From Assignment 1, the best {k, distance metric} pair obtained was {25, `manhattan`} and KNN with the best {k, distance metric} pair was performed on both reduced spotify dataset and original dataset.
-   Compared various performance measures like Accuracy, Micro and Macro F1 score, Precision and Recall. First image shows measures for the original dataset and second image shows measures for the reduced dataset.

![results](./figures/9.2_A1_Measures.png)
![results](./figures/9.2_A2_Measures.png)

- Almost all measures decreased for the reduced dataset and affected the performance of the classifier badly.

Inference Time plot:
![inf_time](./figures/9.2_Inference_time_plot.png)

  Dimensionality reduction with PCA achieves notable improvements in inference time, making the model more efficient. However, this comes with a trade-off in classification performance. Future work should focus on optimizing the balance between dimensionality reduction and model accuracy, potentially through techniques such as feature selection or 
  advanced dimensionality reduction methods.
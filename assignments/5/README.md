# Assignment 5 Report

## 2 KDE

### Task 1 : KDE Class
- Hyperparameters for Kernels: Implemented support for three kernels: `Box`, `Gaussian`, and `Triangular`.
- `fit()` method: This method stores the data.
- `predict()` method: Given a point x, it computes the density at that point using the KDE formula.
- `visualize()` method: For only 2D data, it will plot the KDE along with the data points.

The general formula for Kernel Density Estimation (KDE) for a given point $x$ is:

$$
\hat{f}(\mathbf{x}) = \frac{1}{n h^d} \sum_{i=1}^{n} K\left(\frac{\mathbf{x} - \mathbf{x}_i}{h}\right)
$$

Where:
- \( n \) is the number of data points,
- \( h \) is the bandwidth (smoothing parameter),
- \( d \) is the dimensionality of the data,
- \( K \) is the kernel function (Gaussian, Box, Triangular),
- ${x}_i$ are the data points.

### 2.2 Task 2 : Generate Synthetic Data

- Generated dataset according to the given instructions.

 ![img](./figures/Task%202_2.png)

### 2.3 Task 3 : KDE vs GMM

- KDE with `Bandwidth 0.3` and `Kernel: gaussian`

 ![img](./figures/KDE.png)

- KDE with Different Bandwidths

 ![img](./figures/KDE_bandwidths.png)

- KDE with Different Kernels Functions

 ![img](./figures/KDE_kernels.png)

- GMM with `n_components = 2`

 ![img](./figures/GMM_2.png)

- GMM with `n_components = 2` and Density Plot

 ![img](./figures/GMM_2_Density.png)

- GMM with `n_components = 3, 4, 5`

 ![img](./figures/GMM_k.png)

- GMM with `n_components = 3` and Density Plot

 ![img](./figures/GMM_3_Density.png)

- GMM with `n_components = 4` and Density Plot

 ![img](./figures/GMM_4_Density.png)

- GMM with `n_components = 5` and Density Plot

 ![img](./figures/GMM_5_Density.png)

- As the number of GMM components increases:
   - The model becomes more flexible and can capture finer details in the data distribution.
   - The clustering becomes more granular and potentially more meaningful.
   - The fit becomes more sophisticated, though there might be a risk of overfitting with too many components.

### KDE vs GMM:

- *Kernel Density Estimation (KDE)*:
  - Provides a smoother, continuous representation of the density.
  - Shows gradual transitions in density.

- *Gaussian Mixture Model (GMM)*:
  - Produces discrete clusters.
  - Captures the core structure of the data through distinct components.

### Summary:
Both KDE and GMM effectively capture the underlying structure of the data but offer unique approaches:
- KDE emphasizes *continuous density estimation*.
- GMM emphasizes *clustering through distinct components*.

## 3 HMMs

### 3.2 Dataset
- MFCC Features as HeatMap for Digit 1

 ![img](./figures/MFCC_HeatMap_1.png)

- MFCC Features as HeatMap for Digit 4

 ![img](./figures/MFCC_HeatMap_4.png)

- MFCC Features as HeatMap for Digit 7

 ![img](./figures/MFCC_HeatMap_7.png)

- The visible patterns in the MFCC heatmap (temporal and frequency-based variations) align with the core strengths of HMMs, which excel at modeling time-dependent sequences. These features (and the transitions between them) are what make HMMs a suitable method for speech recognition tasks like digit recognition, where the sequence of phonemes and their transitions is key to identifying the spoken digit.

### 3.4 Metrics

![img](./figures/recg_acc.png)

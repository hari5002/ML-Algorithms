import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import logsumexp

class GMM:
    def __init__(self, k, max_iterations=1000, tol=1e-3):
        self.k = k
        self.max_iterations = max_iterations
        self.mixing_weights = None
        self.means = None
        self.covariances = None
        self.tol = tol
        
    def fit(self, X):
        self.num_samples, self.num_features = X.shape
        self.mixing_weights = np.random.rand(self.k)
        self.mixing_weights /= self.mixing_weights.sum()
        self.mixing_weights[-1] = 1 - np.sum(self.mixing_weights[:-1])
        self.means = X[np.random.choice(self.num_samples, self.k, replace=False)]
        self.covariances = np.array([np.eye(self.num_features)] * self.k)
        
        log_likelihood = 0
        for _ in range(self.max_iterations):
            r = self.e_step(X)
            self.m_step(X, r)

            new_log_likelihood = self.getLikelihood(X)
            if abs(new_log_likelihood - log_likelihood) < self.tol:
                break
            log_likelihood = new_log_likelihood
            

    def e_step(self, X):
        log_likelihoods = np.zeros((self.num_samples, self.k))

        for j in range(self.k):
            log_likelihoods[:, j] = multivariate_normal.logpdf(X, mean=self.means[j], cov=self.covariances[j])

        log_responsibilities_num = np.log(self.mixing_weights) + log_likelihoods
        log_responsibilities_den = logsumexp(log_responsibilities_num, axis=1, keepdims=True)

        log_responsibilities = log_responsibilities_num - log_responsibilities_den

        responsibilities = np.exp(log_responsibilities)
        return responsibilities

    def m_step(self, X, responsibilities):
        for j in range(self.k):
            r_j = responsibilities[:, j]
            r_j_sum = r_j.sum()

            self.mixing_weights[j] = r_j_sum / self.num_samples
            self.means[j] = np.dot(r_j, X) / r_j_sum

            X_mean_shifted = X - self.means[j]
            weighted_diff = (r_j[:, np.newaxis] * X_mean_shifted).T
            self.covariances[j] = np.dot(weighted_diff, X_mean_shifted) / r_j_sum
            self.covariances[j] += np.eye(self.num_features) * 1e-6 

    def predict(self, X):
        responsibilities = self.e_step(X)
        return np.argmax(responsibilities, axis=1)

    def getParams(self):
        return self.mixing_weights, self.means, self.covariances
    
    def getMembership(self, X):
        return self.e_step(X)
    
    def getLikelihood(self, X):
        log_likelihood_arr = np.zeros((self.num_samples, self.k))
        
        for j in range(self.k):
            log_likelihood_j = multivariate_normal.logpdf(X, mean=self.means[j], cov=self.covariances[j])
            log_likelihood_arr[:, j] = np.log(self.mixing_weights[j]) + log_likelihood_j

        log_likelihood = logsumexp(log_likelihood_arr, axis=1, keepdims=True)

        return np.sum(log_likelihood)
    
    def getBIC(self, X):
        log_likelihood = self.getLikelihood(X)
        num_params = self.k * self.num_features
        num_params += self.k * self.num_features * (self.num_features + 1) / 2
        num_params += self.k - 1

        bic = np.log(self.num_samples) * num_params - 2 * log_likelihood

        return bic
    
    def getAIC(self, X):
        log_likelihood = self.getLikelihood(X)
        num_params = self.k * self.num_features
        num_params += self.k * self.num_features * (self.num_features + 1) / 2
        num_params += self.k - 1

        aic = 2 * num_params - 2 * log_likelihood

        return aic
    
"""Linear Gaussian filtering and smoothing with constant system matrices."""
import numpy as np

def kalman_filter(observations, A, H, Q, R, m0, P0):
    """Compute predicted and filtered means and covariances.

    Inputs: observations (T,p), or (T,) for scalar measurements;
    A,Q,P0 (n,n), H (p,n), R (p,p), m0 (n,).
    All inputs are numeric, finite, with T >= 1. Covariances are
    symmetric positive semidefinite; innovation covariance is invertible.
    The prior describes x_0 and the first observation measures x_1.
    Returns four arrays with shapes (T,n), (T,n,n), (T,n), (T,n,n).
    """
    A,H,Q = (np.asarray(x,dtype=float) for x in (A,H,Q))
    R = np.atleast_2d(np.asarray(R,dtype=float))
    mean = np.asarray(m0,dtype=float).reshape(-1)
    covariance = np.asarray(P0,dtype=float)
    observations = np.asarray(observations,dtype=float).reshape(-1,H.shape[0])
    predicted_means, predicted_covariances = [], []
    filtered_means, filtered_covariances = [], []
    for observation in observations:
        # Prediction: propagate the previous posterior (slide 45).
        predicted_mean = A @ mean
        predicted_covariance = A @ covariance @ A.T + Q
        # Innovation and gain (slide 46); solve instead of inverting.
        innovation = observation - H @ predicted_mean
        innovation_covariance = H @ predicted_covariance @ H.T + R
        gain = np.linalg.solve(innovation_covariance,H @ predicted_covariance).T
        # Update the posterior mean and covariance.
        mean = predicted_mean + gain @ innovation
        covariance = predicted_covariance - gain @ innovation_covariance @ gain.T
        covariance = (covariance + covariance.T)/2
        predicted_means.append(predicted_mean)
        predicted_covariances.append(predicted_covariance)
        filtered_means.append(mean)
        filtered_covariances.append(covariance)
    return tuple(np.asarray(x) for x in (predicted_means,predicted_covariances,filtered_means,filtered_covariances))

def rts_smoother(A, predicted_means, predicted_covs, filtered_means, filtered_covs):
    """Compute retrospective state estimates via the RTS backward recursion.

    A is (n,n); means are (T,n); covariances are (T,n,n).
    Inputs are NumPy arrays from kalman_filter, T >= 1, with
    invertible predicted covariances. Returns smoothed means (T,n)
    and covariances (T,n,n), without modifying input arrays.
    """
    # At the terminal observation, smoothing equals filtering.
    smoothed_means = filtered_means.copy()
    smoothed_covariances = filtered_covs.copy()
    for k in range(len(filtered_means)-2,-1,-1):
        # Use the prediction for k+1, not the prediction for k.
        smoother_gain = np.linalg.solve(predicted_covs[k+1], A @ filtered_covs[k]).T
        smoothed_means[k] = filtered_means[k] + smoother_gain @ (smoothed_means[k+1]-predicted_means[k+1])
        smoothed_covariances[k] = filtered_covs[k] + smoother_gain @ (smoothed_covariances[k+1]-predicted_covs[k+1]) @ smoother_gain.T
        smoothed_covariances[k] = (smoothed_covariances[k]+smoothed_covariances[k].T)/2
    return smoothed_means, smoothed_covariances

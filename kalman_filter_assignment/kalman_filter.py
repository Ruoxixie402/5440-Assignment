"""Kalman filter and Rauch-Tung-Striebel smoother (NumPy)."""
import numpy as np

def kalman_filter(y, A, H, Q, R, m0, P0):
    """Return predicted means/covariances and filtered means/covariances.

    Prior is at x_0; measurements y[0],...,y[T-1] are at x_1,...,x_T.
    """
    A, H, Q = (np.asarray(x, dtype=float) for x in (A, H, Q))
    R = np.atleast_2d(np.asarray(R, dtype=float))
    y = np.asarray(y, dtype=float).reshape(-1, H.shape[0])
    m = np.asarray(m0, dtype=float).reshape(-1).copy()
    P = np.asarray(P0, dtype=float).copy()
    mp, pp, mf, pf = [], [], [], []
    for obs in y:
        m_minus = A @ m
        P_minus = A @ P @ A.T + Q
        innovation = obs - H @ m_minus
        S = H @ P_minus @ H.T + R
        K = np.linalg.solve(S, H @ P_minus).T
        m = m_minus + K @ innovation
        P = P_minus - K @ S @ K.T
        P = (P + P.T) / 2
        mp.append(m_minus)
        pp.append(P_minus)
        mf.append(m.copy())
        pf.append(P.copy())
    return tuple(np.asarray(v) for v in (mp, pp, mf, pf))

def rts_smoother(A, predicted_means, predicted_covs,
                 filtered_means, filtered_covs):
    """RTS backward pass, with final smooth state equal to final filter state."""
    A = np.asarray(A, dtype=float)
    sm, sp = filtered_means.copy(), filtered_covs.copy()
    for k in range(len(sm) - 2, -1, -1):
        J = np.linalg.solve(predicted_covs[k + 1],
                            A @ filtered_covs[k]).T
        sm[k] = filtered_means[k] + J @ (sm[k + 1] - predicted_means[k + 1])
        sp[k] = (filtered_covs[k] +
                 J @ (sp[k + 1] - predicted_covs[k + 1]) @ J.T)
        sp[k] = (sp[k] + sp[k].T) / 2
    return sm, sp

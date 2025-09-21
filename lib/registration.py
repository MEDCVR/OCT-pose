import numpy as np

def kabsch(P, Q, weights=None):
    """
    Solve argmin_{R,t} || R P_i + t - Q_i ||^2
    P: (N,3) model keypoints
    Q: (N,3) detected keypoints
    weights: (N,) optional nonnegative weights
    Returns: R (3,3), t (3,)
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    assert P.shape == Q.shape and P.shape[1] == 3
    N = P.shape[0]
    if weights is None:
        w = np.ones((N,1), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1,1)
        w = np.clip(w, 0.0, np.inf)

    W = np.sum(w)
    if W <= 0:
        raise ValueError("All weights are zero.")

    muP = (w * P).sum(axis=0) / W
    muQ = (w * Q).sum(axis=0) / W

    X = P - muP
    Y = Q - muQ

    # Weighted covariance
    H = X.T @ (w * Y)  # (3,3)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # Enforce right-handed rotation (no reflection)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = muQ - R @ muP
    return R, t

def huber_weights(res, delta):
    """res: (N,) residual norms; returns (N,) weights in [0,1]."""
    a = np.abs(res)
    w = np.ones_like(a)
    mask = a > delta
    # For Huber in IRLS, weights are psi(r)/r:
    # psi(r) = r if |r|<=delta else delta*sign(r)  => weight = 1 for small, = delta/|r| for large
    w[mask] = delta / a[mask]
    return w

def kabsch_irls(P, Q, iters=5, delta=2.0, init=(None, None)):
    """
    Robust refinement via IRLS (Huber). Starts from Kabsch or given (R,t).
    Keeps speed: a few SVDs only.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    if init[0] is None or init[1] is None:
        R, t = kabsch(P, Q)
    else:
        R, t = init

    for _ in range(iters):
        resid = (R @ P.T).T + t - Q
        r = np.linalg.norm(resid, axis=1) + 1e-12
        w = huber_weights(r, delta)
        R, t = kabsch(P, Q, weights=w)
    return R, t

# --- Example usage ---
if __name__ == "__main__":
    # Synthetic test
    '''
    rng = np.random.default_rng(0)
    P = rng.normal(size=(8,3))
    # Ground-truth transform
    theta = 0.3
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0],
                   [np.sin(theta),  np.cos(theta), 0],
                   [0,              0,             1]])
    t_true = np.array([0.2, -0.5, 0.3])
    Q_clean = (Rz @ P.T).T + t_true
    Q = Q_clean + 0.01 * rng.normal(size=Q_clean.shape)  # small noise

    R, t = kabsch(P, Q)              # fast, least-squares optimal
    Rr, tr = kabsch_irls(P, Q)       # robust (if needed)

    # Evaluate
    err = np.linalg.norm((R @ P.T).T + t - Q, axis=1).mean()
    print("Mean residual (Kabsch):", err)
    '''
    keypoints_est_mm = np.array([]) # Estimated keypoints

    w = 4.53 / 2
    h = 3.84 / 2
    d = 13.86 / 2
    
    keypoints_modelled = np.array([[0, 0, 0],
                                    [w, 0, 0],
                                    [-w, 0, 0],
                                    [w, 0, d],
                                    [-w, 0, d],
                                    [0, h, 0]])

    keypoints_det = np.concatenate((keypoints_est_mm[2:3, :], keypoints_est_mm[6:, :]), axis=0)
    R_est, _ = kabsch_irls(keypoints_modelled, keypoints_det, iters=10)
    ex_est, ey_est, ez_est = R_est[:, 0], R_est[:, 1], R_est[:, 2]


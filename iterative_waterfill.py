import numpy as np
from scipy.linalg import sqrtm, svd
from SR_MIMOMAC import SR_MIMOMAC
from waterfilling import waterfilling


def iterative_waterfill(Hd, F, G, Theta, Pmax, sigma2n, params=None):
    """
    Sum-rate maximizing iterative waterfilling for a RIS-assisted MIMO-MAC.
    Returns the optimal Tx covariance matrices that maximize the sum rate.

    Parameters
    ----------
    Hd : list of K arrays
    F : ndarray, RIS-to-BS channel
    G : list of K arrays, UE-to-RIS channels
    Theta : ndarray, RIS scattering matrix
    Pmax : float, power budget (linear)
    sigma2n : float, noise variance
    params : dict with optional keys 'maxiter', 'threshold'

    Returns
    -------
    SR : ndarray, sum-rate evolution (bps/Hz)
    Qtx : list of K Tx covariance matrices
    """
    K = len(Hd)
    Nrx, Ntx = Hd[0].shape

    maxiter = 1000
    threshold = 1e-2
    lambda_smooth = 0.9

    if params is not None:
        maxiter = params.get('maxiter', maxiter)
        threshold = params.get('threshold', threshold)

    Qtx = [(Pmax / Ntx) * np.eye(Ntx, dtype=complex) for _ in range(K)]

    SR = [SR_MIMOMAC(Hd, F, G, Theta, Qtx, sigma2n)]

    converged = False
    iter_count = 1

    while not converged:
        iter_count += 1

        for kk in range(K):
            Heq = Hd[kk] + F @ Theta @ G[kk].conj().T
            sum_int = sigma2n * np.eye(Nrx, dtype=complex)

            for jj in range(K):
                if jj != kk:
                    Heqjj = Hd[jj] + F @ Theta @ G[jj].conj().T
                    sum_int = sum_int + Heqjj @ Qtx[jj] @ Heqjj.conj().T

            H_eff = np.linalg.inv(sqrtm(sum_int)) @ Heq
            U, D, Vh = svd(H_eff, full_matrices=False)
            V = Vh.conj().T

            if Ntx > 1:
                sinrs = D ** 2
            else:
                sinrs = np.array([D ** 2])

            sinrs = np.clip(sinrs.flatten(), 1e-12, None)
            p, _ = waterfilling(1.0 / sinrs, Pmax)

            indp = np.where(p > 0)[0]
            if len(indp) > 0:
                p = p[indp]
                V = V[:, indp]
                Qtx[kk] = (lambda_smooth * Qtx[kk]
                           + (1 - lambda_smooth) * V @ np.diag(p) @ V.conj().T)

        SR.append(SR_MIMOMAC(Hd, F, G, Theta, Qtx, sigma2n))
        DeltaCap = SR[iter_count - 1] - SR[iter_count - 2]

        if (DeltaCap < threshold) or (iter_count >= maxiter):
            converged = True

    return np.array(SR[:iter_count]), Qtx

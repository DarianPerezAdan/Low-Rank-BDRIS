import numpy as np
from SR_MIMOMAC import SR_MIMOMAC


def OptimizeBDRIS_MIMOMAC_MO(Hd, F, G, Theta, Qtx, sigma2n, params=None):
    """
    Manifold Optimization for BD-RIS in a MIMO-MAC.

    Optimizes a unitary symmetric BD-RIS scattering matrix Theta to maximize
    the sum-rate for fixed transmit covariance matrices Qtx.

    Parameters
    ----------
    Hd : list of K arrays of shape (Nrx, Ntx)
    F : array of shape (Nrx, M)
    G : list of K arrays of shape (Ntx, M)
    Theta : array of shape (M, M), initial unitary symmetric matrix
    Qtx : list of K arrays of shape (Ntx, Ntx)
    sigma2n : float
    params : dict with optional keys 'maxiter', 'threshold'

    Returns
    -------
    Cfinal : float
    Ctotal : ndarray, sum-rate evolution per iteration
    Theta : array, optimized BD-RIS matrix
    """

    Nrx, M = F.shape
    K = len(G)

    maxiter = 1000
    threshold = 1e-2
    if params is not None:
        maxiter = params.get('maxiter', maxiter)
        threshold = params.get('threshold', threshold)

    Hdini = [h.copy() for h in Hd]
    Fini = F.copy()
    Gini = [g.copy() for g in G]

    Hd_work = []
    G_work = []
    for kk in range(K):
        Q_norm = (Qtx[kk] + Qtx[kk].conj().T) / 2 / sigma2n
        eigvals_q, eigvecs_q = np.linalg.eigh(Q_norm)
        if np.any(eigvals_q < 0):
            eigvals_q = np.abs(eigvals_q)
        sqrt_term = eigvecs_q @ np.diag(np.sqrt(eigvals_q)) @ eigvecs_q.conj().T
        Hd_work.append(Hd[kk] @ sqrt_term)
        G_work.append(sqrt_term @ G[kk])

    Ctotal = []
    C_init = SR_MIMOMAC(Hdini, Fini, Gini, Theta, Qtx, sigma2n)
    Ctotal.append(C_init)

    if np.isnan(C_init) or np.isinf(C_init) or C_init <= 0:
        return C_init, np.array([C_init]), Theta

    converged = False
    iter_count = 1
    no_improvement_count = 0
    best_capacity = C_init
    best_theta = Theta.copy()

    while not converged and iter_count < maxiter:
        iter_count += 1

        try:
            Theta = (Theta + Theta.T) / 2
            eigvals, eigvecs = np.linalg.eig(Theta)
            eigvals_mag = np.abs(eigvals)

            if np.min(eigvals_mag) < 1e-8 or np.max(eigvals_mag) > 1e8:
                break

            Q = eigvecs @ np.diag(np.sqrt(eigvals_mag)) @ eigvecs.T

        except Exception:
            break

        HGaux = np.zeros((Nrx, M), dtype=complex)
        Heq = np.zeros((Nrx, Nrx), dtype=complex)

        for kk in range(K):
            Heqk = Hd_work[kk] + F @ Theta @ G_work[kk].conj().T
            HGaux = HGaux + Heqk @ G_work[kk]
            Heq = Heq + Heqk @ Heqk.conj().T

        J = F.conj().T @ np.linalg.solve(np.eye(Nrx) + Heq @ Heq.conj().T, HGaux)

        R = 1j * np.imag(Q.conj().T @ (J + J.T) @ np.conj(Q) / 2)
        R = R + 1j * np.finfo(float).eps * np.eye(M)
        R = 1j * np.imag(R)
        R = (R + R.T) / 2

        Dr, Ur = np.linalg.eig(R)
        Draux = np.diag(np.exp(Dr))

        Qr = Q @ Ur
        Fr = F @ Qr
        Gr = [G_work[kk] @ np.conj(Qr) for kk in range(K)]

        theta = np.diag(Draux).copy()

        for mm in range(M):
            mindex = list(range(M))
            mindex.pop(mm)

            thetam = np.delete(theta, mm)
            Thetam = np.diag(thetam)

            Fm = Fr[:, mindex]
            fm = Fr[:, mm].reshape(-1, 1)

            Ainner = np.zeros((Nrx, Nrx), dtype=complex)
            rm = np.zeros((Nrx, 1), dtype=complex)

            for kk in range(K):
                Gm = Gr[kk][:, mindex]
                gm = Gr[kk][:, mm].reshape(-1, 1)

                Sk = Hd_work[kk] + Fm @ Thetam @ Gm.conj().T

                gm_norm_sq = (gm.conj().T @ gm)[0, 0]
                Ainner = Ainner + Sk @ Sk.conj().T + (fm @ fm.conj().T) * gm_norm_sq
                rm = rm + Sk @ gm

            A = np.eye(Nrx, dtype=complex) + Ainner

            angleopt = np.angle((fm.conj().T @ np.linalg.solve(A, rm))[0, 0])
            theta[mm] = np.exp(1j * angleopt)

        Theta = Qr @ np.diag(theta) @ Qr.T
        Theta = (Theta + Theta.T) / 2

        eigvals_theta = np.linalg.eigvalsh(Theta)
        max_eig = np.max(np.abs(eigvals_theta))

        if max_eig > 50.0:
            U_theta, S_theta, _ = np.linalg.svd(Theta)
            S_normalized = S_theta / np.sqrt(max_eig)
            Theta = U_theta @ np.diag(S_normalized) @ U_theta.conj().T
            Theta = (Theta + Theta.T) / 2

        C_new = SR_MIMOMAC(Hdini, Fini, Gini, Theta, Qtx, sigma2n)

        if np.isnan(C_new) or np.isinf(C_new) or C_new <= 0:
            break

        Ctotal.append(C_new)
        DeltaCap = Ctotal[-1] - Ctotal[-2]

        if C_new > best_capacity:
            best_capacity = C_new
            best_theta = Theta.copy()
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        if DeltaCap > 0 and DeltaCap < threshold:
            converged = True
        elif no_improvement_count >= 20:
            converged = True
            Theta = best_theta
        elif iter_count >= maxiter:
            converged = True
            Theta = best_theta

    if best_capacity > Ctotal[-1]:
        Ctotal.append(best_capacity)

    return Ctotal[-1], np.array(Ctotal), best_theta

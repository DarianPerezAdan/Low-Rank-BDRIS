import numpy as np
from SR_MIMOMAC import SR_MIMOMAC
from OptimizeBDRIS_MIMOMAC_MO import OptimizeBDRIS_MIMOMAC_MO
from iterative_waterfill import iterative_waterfill


def OptimizeBDRIS_MIMOMAC_MOItWF(Hd, F, G, Theta, Qtx, sigma2n, params=None):
    """
    This function jointly optimizes a beyond-diagonal RIS (BDRIS) and
    the TX covariance matrices (via Iterative Waterfilling) to maximize sum-rate
    in a MIMO-MAC. The BDRIS matrix is unitary and symmetric.

    Uses alternating optimization between:
    1. BD-RIS optimization (MO algorithm) with fixed precoders
    2. Precoder optimization (Iterative Waterfilling) with fixed BD-RIS

    Parameters:
    -----------
    Hd : list
        Direct channel matrices (list of K matrices, each Nrx x Ntx)
    F : ndarray
        Channel from RIS to BS, shape (Nrx, M)
    G : list
        Channels from UEs to RIS (list of K matrices, each Ntx x M)
    Theta : ndarray
        Initial unitary BD-RIS matrix, shape (M, M)
    Qtx : list
        Initial Tx covariance matrices (list of K matrices, each Ntx x Ntx)
    sigma2n : float
        Noise variance
    params : dict, optional
        Dictionary with algorithm parameters:
        - maxiter: max iterations for outer loop (default: 100)
        - threshold: convergence threshold for outer loop (default: 1e-3)
        - maxiterMO: max iterations for BD-RIS MO (default: 100)
        - thresholdMO: convergence threshold for MO (default: 1e-3)
        - maxiterItWF: max iterations for waterfilling (default: 100)
        - thresholdItWF: convergence threshold for WF (default: 1e-12)

    Returns:
    --------
    Cfinal : float
        Final sum rate
    Ctotal : ndarray
        Sum rate evolution with iterations
    Theta : ndarray
        Optimized BD-RIS matrix
    Qtx : list
        Optimized Tx covariance matrices
    """

    # Default parameters
    maxiter = 100
    threshold = 1e-3
    maxiterMO = 100
    thresholdMO = 1e-3
    maxiterItWF = 100
    thresholdItWF = 1e-12

    if params is not None:
        if 'maxiter' in params:
            maxiter = params['maxiter']
        if 'threshold' in params:
            threshold = params['threshold']
        if 'maxiterMO' in params:
            maxiterMO = params['maxiterMO']
        if 'thresholdMO' in params:
            thresholdMO = params['thresholdMO']
        if 'maxiterItWF' in params:
            maxiterItWF = params['maxiterItWF']
        if 'thresholdItWF' in params:
            thresholdItWF = params['thresholdItWF']

    # Optimization parameters for BDRIS MO
    opt_paramsBDRIS_MO = {
        'maxiter': maxiterMO,
        'threshold': thresholdMO
    }

    # Optimization parameters for Iterative Waterfilling
    opt_paramsItWF = {
        'maxiter': maxiterItWF,
        'threshold': thresholdItWF
    }

    # Initialize
    Ctotal = []
    Ctotal.append(SR_MIMOMAC(Hd, F, G, Theta, Qtx, sigma2n))

    converged = False
    iter_count = 1

    while not converged:
        iter_count += 1

        # Step 1: Optimize BDRIS for fixed covariances (MO algorithm)
        _, _, Theta = OptimizeBDRIS_MIMOMAC_MO(Hd, F, G, Theta, Qtx, sigma2n, opt_paramsBDRIS_MO)

        # Step 2: Optimize Tx covariances for fixed BDRIS (Iterative Waterfilling)
        # Extract power constraint from first user's covariance
        Pmax = np.real(np.trace(Qtx[0]))
        _, Qtx = iterative_waterfill(Hd, F, G, Theta, Pmax, sigma2n, opt_paramsItWF)

        # Compute new sum rate
        C_new = SR_MIMOMAC(Hd, F, G, Theta, Qtx, sigma2n)
        Ctotal.append(C_new)

        # Check convergence
        DeltaCap = Ctotal[iter_count - 1] - Ctotal[iter_count - 2]

        if (DeltaCap < threshold) or (iter_count >= maxiter):
            converged = True

    Ctotal = np.array(Ctotal[:iter_count])
    Cfinal = Ctotal[-1]

    return Cfinal, Ctotal, Theta, Qtx
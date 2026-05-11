import numpy as np


def SR_MIMOMAC(Hd, F, G, Theta, Qtx, sigma2n):
    """
    Compute the sum-rate capacity of a MIMO Multiple Access Channel (MAC)
    with a Beyond-Diagonal RIS (BD-RIS).

    The sum-rate is computed using the formula:
    C = log2(det(I + (1/sigma2n) * sum_k Heq_k @ Qtx_k @ Heq_k^H))

    where Heq_k = Hd_k + F @ Theta @ G_k^H is the equivalent channel for user k.

    Parameters:
    -----------
    Hd : list
        List of K direct channel matrices from users to BS
        Hd[k] is of shape (Nrx, Ntx) for user k
    F : ndarray
        Channel from RIS to BS, shape (Nrx, M_ris)
    G : list
        List of K channels from users to RIS
        G[k] is of shape (Ntx, M_ris) for user k
    Theta : ndarray
        BD-RIS scattering matrix, shape (M_ris, M_ris)
        Should be unitary and symmetric for BD-RIS
    Qtx : list
        List of K transmit covariance matrices
        Qtx[k] is of shape (Ntx, Ntx) for user k
    sigma2n : float
        Noise variance at the receiver

    Returns:
    --------
    sum_rate : float
        Sum-rate capacity in bits/s/Hz

    Notes:
    ------
    - All channel matrices should be complex-valued
    - The function assumes proper hermitian conjugate operations
    - For numerical stability, uses log-determinant computation
    """

    # Get dimensions
    K = len(Hd)  # Number of users
    Nrx = Hd[0].shape[0]  # Number of receive antennas at BS

    # Initialize the sum in the determinant
    # Start with identity matrix
    sum_matrix = np.eye(Nrx, dtype=complex)

    # Accumulate contributions from all users
    for k in range(K):
        # Compute equivalent channel for user k
        # Heq_k = Hd_k + F @ Theta @ G_k^H
        # G_k^H means conjugate transpose of G_k
        Heq_k = Hd[k] + F @ Theta @ G[k].conj().T

        # Add contribution: (1/sigma2n) * Heq_k @ Qtx_k @ Heq_k^H
        sum_matrix = sum_matrix + (1.0 / sigma2n) * (Heq_k @ Qtx[k] @ Heq_k.conj().T)

    # Compute determinant
    # Use np.linalg.slogdet for numerical stability with large matrices
    sign, logdet = np.linalg.slogdet(sum_matrix)

    # If determinant is not positive, return 0 (should not happen for well-conditioned systems)
    if sign <= 0:
        return 0.0

    # Compute sum-rate: log2(det(...))
    # logdet is natural log, convert to log2
    sum_rate = logdet / np.log(2)

    # Return real part (imaginary part should be negligible due to hermitian matrix)
    return np.real(sum_rate)


def SR_MIMOMAC_peruser(Hd, F, G, Theta, Qtx, sigma2n):
    """
    Compute the individual rate for each user in a MIMO-MAC with BD-RIS.

    This uses the maximum individual rate achievable by each user assuming
    all other users' signals are treated as interference.

    Parameters:
    -----------
    Same as SR_MIMOMAC

    Returns:
    --------
    rates : ndarray
        Array of shape (K,) with individual rates for each user
    """

    K = len(Hd)
    Nrx = Hd[0].shape[0]
    rates = np.zeros(K)

    for k in range(K):
        # Compute equivalent channel for user k
        Heq_k = Hd[k] + F @ Theta @ G[k].conj().T

        # Compute interference from all other users
        interference = sigma2n * np.eye(Nrx, dtype=complex)
        for j in range(K):
            if j != k:
                Heq_j = Hd[j] + F @ Theta @ G[j].conj().T
                interference = interference + Heq_j @ Qtx[j] @ Heq_j.conj().T

        # Compute rate for user k
        # R_k = log2(det(I + Heq_k @ Qtx_k @ Heq_k^H @ inv(interference)))
        # Equivalent: log2(det(interference + Heq_k @ Qtx_k @ Heq_k^H) / det(interference))

        signal_plus_interference = interference + Heq_k @ Qtx[k] @ Heq_k.conj().T

        sign_si, logdet_si = np.linalg.slogdet(signal_plus_interference)
        sign_i, logdet_i = np.linalg.slogdet(interference)

        if sign_si > 0 and sign_i > 0:
            rates[k] = (logdet_si - logdet_i) / np.log(2)
        else:
            rates[k] = 0.0

    return np.real(rates)


def verify_sum_rate_bound(Hd, F, G, Theta, Qtx, sigma2n):
    """
    Verify that the sum of individual rates does not exceed the sum-rate capacity.

    This is a sanity check function.

    Returns:
    --------
    is_valid : bool
        True if sum of individual rates <= sum-rate capacity (as it should be)
    sum_rate : float
        Sum-rate capacity
    sum_individual : float
        Sum of individual rates
    """

    sum_rate = SR_MIMOMAC(Hd, F, G, Theta, Qtx, sigma2n)
    individual_rates = SR_MIMOMAC_peruser(Hd, F, G, Theta, Qtx, sigma2n)
    sum_individual = np.sum(individual_rates)

    # Allow small numerical tolerance
    is_valid = sum_individual <= sum_rate + 1e-6

    return is_valid, sum_rate, sum_individual


if __name__ == "__main__":
    # Test the function with a simple example
    print("Testing SR_MIMOMAC function...")

    # Small system for testing
    K = 2  # 2 users
    Ntx = 2  # 2 TX antennas per user
    Nrx = 3  # 3 RX antennas at BS
    M_ris = 4  # 4 RIS elements

    # Generate random channels
    np.random.seed(42)
    Hd = [np.random.randn(Nrx, Ntx) + 1j * np.random.randn(Nrx, Ntx) for _ in range(K)]
    F = np.random.randn(Nrx, M_ris) + 1j * np.random.randn(Nrx, M_ris)
    G = [np.random.randn(Ntx, M_ris) + 1j * np.random.randn(Ntx, M_ris) for _ in range(K)]

    # Generate random unitary BD-RIS matrix
    Theta = np.linalg.qr(np.random.randn(M_ris, M_ris) + 1j * np.random.randn(M_ris, M_ris))[0]
    Theta = Theta @ Theta.T

    # Transmit covariances (isotropic)
    Pmax = 1.0
    Qtx = [Pmax / Ntx * np.eye(Ntx, dtype=complex) for _ in range(K)]

    # Noise variance
    sigma2n = 0.1

    # Compute sum-rate
    sum_rate = SR_MIMOMAC(Hd, F, G, Theta, Qtx, sigma2n)
    print(f"\nSum-rate: {sum_rate:.4f} b/s/Hz")

    # Compute individual rates
    individual_rates = SR_MIMOMAC_peruser(Hd, F, G, Theta, Qtx, sigma2n)
    print(f"Individual rates: {individual_rates}")
    print(f"Sum of individual rates: {np.sum(individual_rates):.4f} b/s/Hz")

    # Verify bound
    is_valid, sr, si = verify_sum_rate_bound(Hd, F, G, Theta, Qtx, sigma2n)
    print(f"\nBound verification: {'PASS' if is_valid else 'FAIL'}")
    print(f"Sum-rate capacity: {sr:.4f}")
    print(f"Sum of individual rates: {si:.4f}")

    print("\nTest completed successfully!")
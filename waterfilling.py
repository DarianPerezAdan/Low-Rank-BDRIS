import numpy as np


def waterfilling(inverse_gains, total_power):
    """
    Water-filling power allocation.

    Allocates total_power across channels following p_i = (mu - 1/g_i)^+
    where mu is chosen so that the powers sum to total_power.

    Parameters
    ----------
    inverse_gains : ndarray of shape (N,)
    total_power : float

    Returns
    -------
    power_allocation : ndarray of shape (N,)
    water_level : float
    """
    N = len(inverse_gains)

    if total_power <= 0 or N == 0:
        return np.zeros(N), 0.0

    inverse_gains = np.where(np.isfinite(inverse_gains), inverse_gains, 1e12)

    sorted_indices = np.argsort(inverse_gains)
    sorted_inv_gains = inverse_gains[sorted_indices]

    water_level = 0.0
    num_active_channels = 0

    for k in range(1, N + 1):
        sum_inv_gains = np.sum(sorted_inv_gains[:k])
        mu_candidate = (total_power + sum_inv_gains) / k

        if k < N:
            if mu_candidate < sorted_inv_gains[k]:
                water_level = mu_candidate
                num_active_channels = k
                break
        else:
            water_level = mu_candidate
            num_active_channels = k
            break

    power_allocation_sorted = np.zeros(N)
    for i in range(num_active_channels):
        power_allocation_sorted[i] = max(0.0, water_level - sorted_inv_gains[i])

    power_allocation = np.zeros(N)
    power_allocation[sorted_indices] = power_allocation_sorted

    return power_allocation, water_level


def waterfilling_with_constraints(inverse_gains, total_power,
                                  min_power=None, max_power=None):
    """
    Water-filling with per-channel power constraints.

    Parameters
    ----------
    inverse_gains : ndarray
    total_power : float
    min_power : float or ndarray, optional
    max_power : float or ndarray, optional

    Returns
    -------
    power_allocation : ndarray
    water_level : float
    """
    N = len(inverse_gains)

    if min_power is None:
        min_power = np.zeros(N)
    elif np.isscalar(min_power):
        min_power = np.ones(N) * min_power

    if max_power is None:
        max_power = np.ones(N) * np.inf
    elif np.isscalar(max_power):
        max_power = np.ones(N) * max_power

    active_channels = np.ones(N, dtype=bool)
    power_allocation = np.zeros(N)
    remaining_power = total_power

    max_iterations = N * 2
    mu = 0.0

    for _ in range(max_iterations):
        active_inv_gains = inverse_gains[active_channels]
        n_active = np.sum(active_channels)

        if n_active == 0:
            break

        temp_power, mu = waterfilling(active_inv_gains, remaining_power)
        power_allocation[active_channels] = temp_power

        violating_min = power_allocation < min_power
        violating_max = power_allocation > max_power

        if not np.any(violating_min) and not np.any(violating_max):
            break

        if np.any(violating_min):
            power_allocation[violating_min] = min_power[violating_min]
            active_channels[violating_min] = False
            remaining_power -= np.sum(min_power[violating_min])

        if np.any(violating_max):
            power_allocation[violating_max] = max_power[violating_max]
            active_channels[violating_max] = False
            remaining_power -= np.sum(max_power[violating_max])

        remaining_power = max(0.0, remaining_power)

    return power_allocation, mu

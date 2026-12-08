import numpy as np
from scipy.special import polygamma


def spectrum(y):
    """
        Eigenvalues of the empirical covariance.
    """
    cov = np.cov(y, rowvar=False, ddof=0)
    return np.linalg.eigvalsh(cov)[::-1].clip(min=0)


def beta_c(lambda_max, k, a, sigma2):
    """
        Critical beta for a symmetric Dirichlet prior.
    """
    if k < 2 or a <= 0 or sigma2 <= 0 or lambda_max <= 0:
        raise ValueError("Require K >= 2, a > 0, sigma2 > 0 and lambda_max > 0.")
    return float( ( lambda_max / sigma2 ) * (k * a + 1) / (k * a**2 * polygamma(1, a)))


def compute_beta_c(y, k, a, sigma2):
    cov = np.cov(y, rowvar=False, ddof=0)
    lambda_max = np.linalg.eigvalsh(cov)[-1]
    return beta_c(lambda_max, k, a, sigma2)


def residual_variance(eigenvalues, rank, d):
    """Centered rank-r residual power per observation dimension."""
    if rank < 0 or rank >= min(d, len(eigenvalues)):
        raise ValueError("Residual rank must be smaller than the data dimensions.")
    variance = float(np.sum(eigenvalues[rank:]) / d)
    if variance <= 0:
        raise ValueError("Zero residual variance; specify a positive likelihood variance.")
    return variance

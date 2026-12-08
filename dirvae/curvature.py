from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import polygamma
from torch.distributions import Dirichlet, kl_divergence

from .data import synthetic
from .model import expected_squared_error
from .threshold import beta_c

RATIOS = (0.5, 0.8, 1., 1.2, 1.5)


def probe(y, k, a, sigma2, h=1e-3):
    """
        Code corresponding to appendix C.3: 
        finite differences on each simplex tangent direction
        to probe the curvature
    """
    y = y.double()
    data_mean = y.mean(dim=0)
    centered_data = y - data_mean
    covariance = torch.cov(y.T, correction=0)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    critical_beta = beta_c(eigenvalues[-1].item(), k, a, sigma2)
    scores = centered_data @ eigenvectors[:, -1]
    scores = scores / (k * scores.abs().max())

    tangent_projector = torch.eye(k, dtype=y.dtype) - torch.ones(k, k, dtype=y.dtype) / k
    tangent_basis = torch.linalg.svd(tangent_projector).U[:, :k-1]
    prior_concentration = torch.full((len(y), k), a, dtype=y.dtype)
    prior = Dirichlet(prior_concentration)
    amplitudes = (-.1, -.075, -.05, -.025, -.01, 0., .01, .025, .05, .075, .1)
    rows, curves = [], []
    for direction_index, direction in enumerate(tangent_basis.T):
        posterior_mean_direction = scores[:, None] * direction
        weight_direction = k * (k*a+1) * (centered_data.T @ posterior_mean_direction / len(y))
        bias_direction = -weight_direction.mean(dim=1)

        def loss_terms(amplitude):
            gamma = prior_concentration + amplitude * k * a * posterior_mean_direction
            weights = amplitude * weight_direction
            bias = data_mean + amplitude * bias_direction
            reconstruction = expected_squared_error(y, gamma, weights, bias).mean().item() / (2*sigma2)
            kl = kl_divergence(Dirichlet(gamma), prior).mean().item()
            return reconstruction, kl

        reconstruction_zero, kl_zero = loss_terms(0.)
        reconstruction_minus, kl_minus = loss_terms(-h)
        reconstruction_plus, kl_plus = loss_terms(h)
        reconstruction_coefficient = (
            reconstruction_plus + reconstruction_minus - 2*reconstruction_zero
        ) / (2*h**2)
        kl_coefficient = (kl_plus + kl_minus - 2*kl_zero) / (2*h**2)
        theoretical_kl_coefficient = (
            .5 * k**2 * a**2 * polygamma(1, a)
            * posterior_mean_direction.square().sum(dim=-1).mean().item()
        )

        first_direction_profile = []
        if direction_index == 0:
            first_direction_profile = [loss_terms(amplitude) for amplitude in amplitudes]
        for ratio in RATIOS:
            beta = ratio * critical_beta
            theoretical = (beta - critical_beta) * theoretical_kl_coefficient
            measured = reconstruction_coefficient + beta * kl_coefficient
            rows.append((direction_index, ratio, theoretical, measured))
            for amplitude, (reconstruction, kl) in zip(amplitudes, first_direction_profile):
                loss_change = reconstruction - reconstruction_zero + beta * (kl - kl_zero)
                prediction = amplitude**2 * theoretical
                curves.append((ratio, amplitude, loss_change, prediction))
    return critical_beta, np.asarray(rows), np.asarray(curves)


def run(out, k=20):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    y, sigma2 = synthetic(k=k)
    critical_beta, rows, curves = probe(y, k, 1., sigma2)
    print(f"beta_c = {critical_beta:.6g}")
    np.savetxt(out / "curvature.csv", rows, delimiter=",", header="direction,rho,theoretical,finite_difference", comments="")
    np.savetxt(out / "parabolas.csv", curves, delimiter=",", header="rho,t,loss_difference,prediction", comments="")
    directions, ratios, theoretical, measured = rows.T
    curve_ratios, amplitudes, loss_changes, predictions = curves.T
    fig, (curvature_ax, loss_ax) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    curvature_ax.scatter(ratios, measured, s=10, color="tab:blue", alpha=.4)
    first_direction = directions == 0
    curvature_ax.plot(ratios[first_direction], theoretical[first_direction], "k--", label="Theory")
    curvature_ax.axhline(0, color="0.7", linewidth=.8)
    curvature_ax.axvline(1, color="0.5", linestyle=":")
    curvature_ax.set(xlabel=r"$\beta/\beta_c$", ylabel="Quadratic coefficient")
    curvature_ax.legend(frameon=False)
    for ratio in RATIOS:
        selected = curve_ratios == ratio
        line, = loss_ax.plot(amplitudes[selected], loss_changes[selected], "o-", ms=2, label=f"{ratio:g}")
        loss_ax.plot(amplitudes[selected], predictions[selected], "--", color=line.get_color())
    loss_ax.set(xlabel="Perturbation amplitude", ylabel=r"$\Delta\mathcal{L}_\beta$")
    loss_ax.legend(title=r"$\beta/\beta_c$", frameon=False, fontsize=8)
    fig.savefig(out / "curvature.pdf")
    plt.close(fig)
    away_from_threshold = ratios != 1
    theoretical = theoretical[away_from_threshold]
    measured = measured[away_from_threshold]
    relative_error = np.abs((measured - theoretical) / theoretical)
    print(f"Median relative error: {np.median(relative_error):.3g}")
    if np.any(np.sign(theoretical) != np.sign(measured)):
        raise RuntimeError("Unexpected finite-difference curvature sign.")

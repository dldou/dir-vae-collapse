import numpy as np
import torch
from torch.distributions import Dirichlet, kl_divergence
from torch.func import jacfwd, vmap
from torch.nn.functional import mse_loss
from scipy.optimize import linear_sum_assignment

from .model import DirichletVAE


def train(y, k, a, beta, sigma2, *, seed, epochs, batch_size, lr, width, depth=2,
          decoder="linear", decoder_width=128, samples=0, device="cpu", dtype=torch.float32, max_updates=None):
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    x = y.to(device=device, dtype=dtype)
    # Construct and initialize on CPU in the requested precision.
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = DirichletVAE(x.shape[1], k, width, depth, decoder, decoder_width)
    finally:
        torch.set_default_dtype(previous_dtype)
    model = model.to(device)
    model.constrain()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(x)
    batch_size = batch_size or n
    updates = 0
    for epoch in range(epochs):
        batches = [x] if batch_size >= n else (x[idx] for idx in torch.randperm(n, device=x.device).split(batch_size))
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            loss = model.loss(batch, a, beta, sigma2, samples)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}.")
            loss.backward()
            opt.step()
            model.constrain()
            updates += 1
            if max_updates is not None and updates >= max_updates:
                return model
    return model


@torch.no_grad()
def diagnostics(model, y, a, *, nonlinear=False):
    """Evaluate q(z | y) = Dirichlet(gamma(y)), where gamma is the encoder output."""
    p = next(model.parameters())
    model.eval()
    gamma = torch.cat([
        model.encode(batch.to(p)).cpu().double()
        for batch in y.split(2048)
    ])
    q = Dirichlet(gamma)
    m = q.mean
    # KL divergence
    kl = kl_divergence(q, Dirichlet(torch.full_like(gamma, a))).mean().item()
    # Latent usage metric
    um = (m - m.mean(dim=0)).square().sum(dim=-1).mean().item()
    # Simplex vertices
    vertices = model.decode(torch.eye(model.k).to(p)).cpu().double().numpy()
    stats = {"kl": max(kl, 0.), "um": um}
    if nonlinear:
        stats.update(nonlinear_diagnostics(model))
        # 32 posterior samples per observation for the nonlinear evaluation.
        with torch.random.fork_rng(devices=[p.device] if p.is_cuda else []):
            torch.manual_seed(0)
            squared_errors = []
            for batch, gamma_batch in zip(y.split(512), gamma.split(512)):
                batch = batch.to(p)
                posterior = Dirichlet(gamma_batch.to(p))
                pred = model.decode(posterior.sample((32,)))
                squared_errors.append((pred - batch).square().mean(dim=(0, 2)).cpu().double())
            stats["rmse_mc"] = torch.cat(squared_errors).mean().sqrt().item()
    else:
        w = model.weight.detach().cpu().double()
        # ||W P_T||_F
        stats["wt"] = torch.linalg.norm(w - w.mean(dim=1, keepdim=True)).item()
        pred = m.numpy() @ vertices
        stats["rmse"] = float(np.sqrt(np.mean((y.numpy() - pred)**2)))
    return stats, m.numpy(), vertices


@torch.no_grad()
def nonlinear_diagnostics(model, n=512):
    """Measure collapse and nonlinearity on uniformly sampled simplex points."""
    p = next(model.parameters())
    k = model.k
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        z = Dirichlet(torch.ones(k, dtype=torch.float64)).sample((n,)).to(p)

    jac = vmap(jacfwd(model.decode), chunk_size=64)(z)
    # applying P_T (same as centering the columns)
    tangent_jac = jac - jac.mean(dim=-1, keepdim=True)
    jt = torch.linalg.vector_norm(tangent_jac).item() / n**0.5

    out = model.decode(z)
    vertices = model.decode(torch.eye(k).to(p))
    var = (out - out.mean(dim=0)).square().sum(dim=-1).mean().item()
    affine_error = mse_loss(out, z @ vertices, reduction="sum").item() / n
    raff = affine_error / var if var > 1e-10 else float("nan")
    return {"jt": jt, "raff": raff}


def unmixing_metrics(m, vertices, endmembers, abundances):
    """
        Compute the Spectral Angle Distance (SAD) and 
        Abundance Root Mean Square Error (ARMSE) between 
        the estimated and true endmembers and abundances.

        For a true spectrum w_gt and an estimated one w:
            SAD(w_gt, w) = arccos((w_gt @ w) / (||w_gt||_2 * ||w||_2)).
            
        Optimal one-to-one matching (Hungarian matching) is computed with
        linear_sum_assignment by minimizing the sum of spectral angles.
        The reported SAD is the mean matched angle in radians. The same
        permutation is applied to the abundances before computing ARMSE.
    """
    w = vertices.T
    cosine = endmembers.T @ w / np.maximum(np.linalg.norm(endmembers, axis=0)[:, None] * np.linalg.norm(w, axis=0)[None, :], 
                                           1e-30)
    angles = np.arccos(cosine.clip(-1, 1))
    rows, perm = linear_sum_assignment(angles)
    return {"sad": float(angles[rows, perm].mean()), 
            "armse": float(np.sqrt(np.mean((abundances - m[:, perm])**2)))
           }, m[:, perm], vertices[perm]

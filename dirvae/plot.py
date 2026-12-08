from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np

LABELS = {"kl": r"$\mathrm{KL}_\phi$", 
          "um": r"$U_m$", # latent usage
          "wt": r"$\|WP_T\|_F$", # weight matrix projected onto the tangent space of the simplex
          "jt": r"$J_T$", # tangent Jacobian norm (only for nonlinear decoders)
          "raff": r"$R_{\mathrm{aff}}$", # relative affine interpolation error (only for nonlinear decoders)
          "rmse": "RMSE", 
          "sad": "SAD (rad)", 
          "armse": "Abundance RMSE"}

    
def sweep(rows, keys, path, *, group="decoder", xaxes=("rho",), median=False):
    fig, axes = plt.subplots(len(xaxes), len(keys), figsize=(3.25*len(keys), 3*len(xaxes)), squeeze=False, constrained_layout=True)
    groups = sorted(set(r[group] for r in rows), key=lambda x: float(x) if group == "a" else str(x))
    for j, xkey in enumerate(xaxes):
        for i, key in enumerate(keys):
            ax = axes[j, i]
            for g in groups:
                rr = [r for r in rows if r[group] == g and key in r]
                xs = sorted({r[xkey] for r in rr})
                values = [np.asarray([r[key] for r in rr if r[xkey] == x], dtype=float) for x in xs]
                if not values:
                    continue
                reduce = np.nanmedian if median else np.nanmean
                center = np.array([reduce(v) if np.isfinite(v).any() else np.nan for v in values])
                lower = np.array([np.nanmin(v) if np.isfinite(v).any() else np.nan for v in values])
                upper = np.array([np.nanmax(v) if np.isfinite(v).any() else np.nan for v in values])
                log = key not in ("rmse", "sad", "armse")
                if log:
                    center, lower, upper = [np.maximum(v, 1e-16) for v in (center, lower, upper)]
                label = f"a = {g:g}" if group == "a" else str(g)
                line, = ax.plot(xs, center, "o-", ms=3, label=label)
                ax.fill_between(xs, lower, upper, color=line.get_color(), alpha=.15)
            if key not in ("rmse", "sad", "armse"):
                ax.set_yscale("log")
            if xkey == "rho":
                ax.axvline(1, color="0.3", linestyle="--", linewidth=.8)
            ax.set(xlabel=r"$\beta/\widehat{\beta}_c$" if xkey == "rho" else r"$\beta$", ylabel=LABELS.get(key, key))
            if i == 0 and j == 0 and len(groups) > 1:
                ax.legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def simplex(panels, shape, path):
    if not panels:
        return
    xy = np.array([[0, 0], [1, 0], [.5, np.sqrt(3)/2]])
    ncols = min(6, len(panels))
    nrows = int(np.ceil(len(panels)/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6*ncols, 2.8*nrows), squeeze=False, constrained_layout=True)
    for ax, (rho, m, labels, vertices) in zip(axes.flat, panels):
        pts = m @ xy
        ax.plot(*np.vstack([xy, xy[0]]).T, color="black", linewidth=.8)
        for c in np.unique(labels):
            mask = labels == c
            ax.scatter(*pts[mask].T, s=2, alpha=.45, label=str(c))
        for point, image in zip(xy, vertices):
            image = image.reshape(shape).clip(0, 1)
            image = image[0] if shape[0] == 1 else image.transpose(1, 2, 0)
            ab = AnnotationBbox(OffsetImage(image, zoom=.7, cmap="gray"), point, frameon=False)
            ax.add_artist(ab)
        ax.set(xlim=(-.19, 1.19), ylim=(-.18, 1.03), aspect="equal", title=rf"$\beta/\widehat{{\beta}}_c={rho:g}$")
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.legend(handles, labels, loc="outside upper center", ncols=len(labels), frameon=False)
    fig.savefig(path)
    plt.close(fig)


def archetypes(panels, shape, path):
    if not panels:
        return
    k = len(panels[0][3])
    fig, axes = plt.subplots(k, len(panels), figsize=(2*len(panels), 2*k), squeeze=False, constrained_layout=True)
    for j, (rho, _, _, vertices) in enumerate(panels):
        for i, vertex in enumerate(vertices):
            ax = axes[i, j]
            image = vertex.reshape(shape).clip(0, 1)
            image = image[0] if shape[0] == 1 else image.transpose(1, 2, 0)
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(rf"$\beta/\widehat{{\beta}}_c={rho:g}$")
            if j == 0:
                ax.set_ylabel(f"Vertex {i+1}")
    fig.savefig(path)
    plt.close(fig)


def abundance_maps(panels, shape, path, ground_truth=None):
    if not panels:
        return
    items = ([('GT', ground_truth)] if ground_truth is not None else []) + panels
    k = items[-1][1].shape[1]
    fig, axes = plt.subplots(k, len(items), figsize=(1.65*len(items), 1.65*k), squeeze=False, constrained_layout=True)
    for j, (label, m) in enumerate(items):
        for i in range(k):
            ax = axes[i, j]
            im = ax.imshow(m[:, i].reshape(shape, order="F"), vmin=0, vmax=1, cmap="viridis")
            if i == 0:
                ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"EM {i}")
    fig.colorbar(im, ax=axes, shrink=.65)
    fig.savefig(path)
    plt.close(fig)

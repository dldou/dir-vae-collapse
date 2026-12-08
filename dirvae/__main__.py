import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import iqr

from . import curvature, data, plot
from .threshold import beta_c, spectrum, residual_variance
from .train import train, diagnostics, unmixing_metrics

IMAGE_RATIOS = [.1, .2, .5, .8, .9, .95, 1., 1.05, 1.2, 1.5, 2.]
HSI_RATIOS = [.1, .2, .5, .8, .9, .95, 1., 1.1, 1.2, 1.5, 2.]
NONLINEAR_RATIOS = [.5, .8, .9, .95, 1., 1.05, 1.2, 1.5, 2.]
PRIOR_RATIOS = [.4, .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.6, 2., 3.]
PRIORS = [.1, .2, .3, .5, .8, 1., 1.5, 2., 4., 6.]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parser():
    p = argparse.ArgumentParser(description="Dirichlet beta-VAE collapse experiments")
    sub = p.add_subparsers(dest="experiment", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, help="Output directory")
    common.add_argument("--threads", type=int, default=4, help="CPU threads")
    c = sub.add_parser("curvature", parents=[common])
    c.add_argument("--k", type=int, default=20)
    training = argparse.ArgumentParser(add_help=False, parents=[common])
    training.add_argument("--paper", action="store_true", help="Use the paper parameter grid and initialization seeds")
    training.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    training.add_argument("--epochs", type=int)
    training.add_argument("--seeds", type=int, nargs="+")
    training.add_argument("--ratios", type=float, nargs="+")
    training.add_argument("--width", type=int)
    training.add_argument("--batch-size", type=int, help="0 denotes full-batch training")
    training.add_argument("--lr", type=float)
    training.add_argument("--dtype", choices=["float32", "float64"])
    training.add_argument("--save-models", action="store_true")
    s = sub.add_parser("prior-shift", parents=[training])
    s.add_argument("--k", type=int)
    s.add_argument("--priors", type=float, nargs="+")
    image = argparse.ArgumentParser(add_help=False)
    image.add_argument("--data-root", type=Path, default=Path("data"))
    image.add_argument("--k", type=int, help="Number of archetypes (K >= 2; must match class count; inferred by default)")
    image.add_argument("--classes", type=int, nargs="+", choices=range(10), help="Image classes (default: 0 1 7 for MNIST/SVHN, 1 3 8 for FashionMNIST)")
    image.add_argument("--limit", type=int, help="Limit training observations (images only)")
    hsi = argparse.ArgumentParser(add_help=False)
    hsi.add_argument("--data-file", type=Path)
    hsi.add_argument("--gt-file", type=Path, help="Optional ground truth, used only for evaluation after training")
    hsi.add_argument("--sigma2", type=float, help="Override estimated likelihood variance")
    a = sub.add_parser("archetypal", parents=[training, image])
    a.add_argument("--dataset", choices=["mnist", "fashionmnist", "svhn"], default="mnist")
    u = sub.add_parser("unmixing", parents=[training, hsi])
    u.add_argument("--dataset", choices=list(data.HSI_SHAPES), default="samson")
    u.add_argument("--decoder", choices=["both", "softplus", "clamp"], default="both")
    u.add_argument("--samples", type=int, default=0, help="MC reconstruction samples; 0 uses exact expectation")
    u.add_argument("--updates", type=int, help="Number of minibatch updates")
    nl = sub.add_parser("nonlinear", parents=[training, image, hsi])
    nl.add_argument("--dataset", choices=["mnist", "samson"], default="mnist")
    return p


def main():
    args = parser().parse_args()
    torch.set_num_threads(args.threads)
    if args.experiment == "curvature":
        curvature.run(args.out or Path("results/curvature"), args.k)
        return
    experiment = args.experiment
    paper = args.paper
    nonlinear = experiment == "nonlinear"
    name = getattr(args, "dataset", None)
    is_hsi = name in data.HSI_SHAPES
    is_synthetic = experiment == "prior-shift"
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    labels = image_shape = endmembers = abundances = spatial = None
    if is_synthetic:
        k = args.k or 20
        y, sigma2 = data.synthetic(k=k)
        priors = args.priors or (PRIORS if paper else [.2, 1., 4.])
        ratios = PRIOR_RATIOS
        decoders = ["linear"]
        width, epochs, batch, lr, dtype = 128, 2000, 0, .003, "float64"
        samples, seed_count = 0, 3
    elif is_hsi:
        if getattr(args, "classes", None) is not None:
            raise ValueError("--classes is only available for image datasets.")
        if getattr(args, "k", None) is not None:
            raise ValueError("K is fixed by the hyperspectral dataset.")
        y, endmembers, abundances, spatial = data.hyperspectral(name, args.data_file, args.gt_file)
        k = data.HSI_SHAPES[name][-1]
        sigma2 = args.sigma2
        priors = [1.]
        ratios = NONLINEAR_RATIOS if nonlinear else HSI_RATIOS
        decoders = ["nonlinear-positive"] if nonlinear else (["softplus", "clamp"] if args.decoder == "both" else [args.decoder])
        width, epochs, batch, lr, dtype = (256 if nonlinear else 128, 3000 if nonlinear else 600, 512 if name == "jasperridge" else 256, .003, "float32")
        samples, seed_count = (4 if nonlinear else args.samples), 5
    else:
        if args.classes is None:
            args.classes = list(data.DEFAULT_IMAGE_CLASSES[name])
        class_count = len(args.classes)
        k = class_count if args.k is None else args.k
        if k < 2:
            raise ValueError("K must be at least 2.")
        if k != class_count:
            raise ValueError(f"K must equal the number of selected classes ({class_count}); got {k}.")
        y, labels, image_shape = data.images(name, args.data_root, args.limit, classes=args.classes)
        sigma2, priors = getattr(args, "sigma2", None), [1.]
        ratios = NONLINEAR_RATIOS if nonlinear else IMAGE_RATIOS
        decoders = ["nonlinear"] if nonlinear else ["linear"]
        width, epochs, batch, lr, dtype = (512 if name == "svhn" else 256, 3000, 256, .0003 if name == "svhn" else .003, "float32")
        samples, seed_count = (4 if nonlinear else 0), 5
    eig = spectrum(y.numpy())
    if sigma2 is None:
        sigma2 = residual_variance(eig, k if is_hsi else k-1, y.shape[1])
    if not paper:
        if is_synthetic:
            ratios = [.8, .9, 1., 1.1]
        elif experiment == "archetypal":
            ratios = [.8, .9, 1., 1.1]
        else:
            ratios = [.2, .5, 1., 1.2]
    ratios = args.ratios or ratios
    seeds = args.seeds if args.seeds is not None else list(range(seed_count if paper else 1))
    epochs = args.epochs if args.epochs is not None else epochs
    batch = args.batch_size if args.batch_size is not None else batch
    if getattr(args, "updates", None) is not None:
        if batch <= 0 or args.updates <= 0:
            raise ValueError("--updates requires positive batch size and update count")
        max_updates = args.updates
        epochs = int(np.ceil(max_updates / np.ceil(len(y)/batch)))
    else:
        max_updates = None
    width = args.width or width
    lr = args.lr or lr
    dtype = args.dtype or dtype
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; select --device cpu or install the CUDA extra.")
    if epochs <= 0 or batch < 0 or samples < 0 or min(ratios) <= 0:
        raise ValueError("Invalid training hyperparameters.")
    out = args.out or Path("results") / (experiment if name is None else f"{experiment}-{name}") / ("paper" if paper else "default")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.csv").exists():
        raise FileExistsError(f"{out}/metrics.csv already exists; choose a fresh --out directory.")
    print(f"N={len(y)}, D={y.shape[1]}, K={k}, lambda_max={eig[0]:.7g}, sigma2={sigma2:.7g}, device={device}", flush=True)
    config = vars(args) | {"n": len(y), "d": y.shape[1], "k": k, "sigma2": sigma2, "lambda_max": float(eig[0]), "priors": priors, "ratios": ratios, "seeds": seeds, "width": width, "epochs": epochs, "batch_size": batch, "lr": lr, "dtype": dtype, "decoders": decoders, "samples": samples, "device": device, "torch_version": torch.__version__}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    rows, panels = [], {d: [] for d in decoders}
    eval_idx = np.random.default_rng(0).choice(len(y), min(2000, len(y)), replace=False) if labels is not None else None
    if eval_idx is not None:
        np.savez_compressed(out / "evaluation_subset.npz", indices=eval_idx, labels=labels[eval_idx])
    for a in priors:
        bc = beta_c(eig[0], k, a, sigma2)
        for decoder in decoders:
            for rho in ratios:
                for seed in seeds:
                    beta = rho * bc
                    print(f"Training a={a:g} rho={rho:g} {decoder} seed={seed}", flush=True)
                    model = train(y, k, a, beta, sigma2, seed=seed, epochs=epochs, batch_size=batch, lr=lr, width=width, decoder=decoder, decoder_width=128 if is_hsi else 256, samples=samples, device=device, dtype=getattr(torch, dtype), max_updates=max_updates)
                    stats, m, vertices = diagnostics(model, y, a, nonlinear=nonlinear)
                    if is_hsi and endmembers is not None and not nonlinear:
                        gt_stats, m, vertices = unmixing_metrics(m, vertices, endmembers, abundances)
                        stats.update(gt_stats)
                    row = {"a": a, "rho": rho, "beta": beta, "beta_c": bc, "decoder": decoder, "seed": seed, **stats}
                    rows.append(row)
                    write_csv(out / "metrics.csv", rows)
                    print(f"a={a:g} rho={rho:g} {decoder} seed={seed}: KL={stats['kl']:.4g} Um={stats['um']:.4g}", flush=True)
                    stem = f"{decoder}_a{a:g}_rho{rho:g}_seed{seed}"
                    if args.save_models:
                        torch.save(model.state_dict(), out / f"{stem}.pt")
                    if not is_synthetic and seed == seeds[0]:
                        np.savez_compressed(out / f"{stem}.npz", means=m, vertices=vertices)
                        if labels is not None:
                            panels[decoder].append((rho, m[eval_idx], labels[eval_idx], vertices))
                        elif not nonlinear:
                            panels[decoder].append((f"{rho:g}", m))
    grouped = []
    for a in priors:
        for decoder in decoders:
            for rho in ratios:
                group = [r for r in rows if r["a"] == a and r["decoder"] == decoder and r["rho"] == rho]
                if not group:
                    continue
                summary = {"a": a, "decoder": decoder, "rho": rho, "beta": group[0]["beta"], "beta_c": group[0]["beta_c"], "n_seeds": len(group)}
                for key in group[0]:
                    if key in ("a", "decoder", "rho", "beta", "beta_c", "seed"):
                        continue
                    v = np.asarray([r[key] for r in group], dtype=float)
                    v = v[np.isfinite(v)]
                    if len(v):
                        summary.update({f"{key}_mean": v.mean(), f"{key}_std": v.std(ddof=1) if len(v) > 1 else float("nan"), f"{key}_median": np.median(v), f"{key}_min": v.min(), f"{key}_max": v.max(), f"{key}_half_iqr": iqr(v)/2})
                grouped.append(summary)
    write_csv(out / "summary.csv", grouped)
    keys = ["kl", "um", "jt", "raff"] if nonlinear else ["kl", "um", "wt"]
    if is_hsi and not nonlinear:
        keys += ["rmse"] + (["sad", "armse"] if endmembers is not None else [])
    plot.sweep(rows, keys, out / "diagnostics.pdf", group="a" if is_synthetic else "decoder", xaxes=("beta", "rho") if is_synthetic else ("rho",), median=is_synthetic or name == "jasperridge")
    for decoder, values in panels.items():
        if labels is not None:
            if k == 3:
                plot.simplex(values, image_shape, out / f"simplex_{decoder}.pdf")
            else:
                plot.archetypes(values, image_shape, out / f"archetypes_{decoder}.pdf")
        elif is_hsi and not nonlinear:
            plot.abundance_maps(values, spatial, out / f"abundances_{decoder}.pdf", abundances)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()

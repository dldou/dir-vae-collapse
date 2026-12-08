# A Critical $\beta$-Scale for Posterior Collapse in Dirichlet $\beta$-VAEs

**Delphine Doutsas and Bruno Figliuzzi**

This repository contains the code accompanying our paper. Variational Autoencoders (VAEs) are trained by minimizing the negative $\beta$-ELBO,
```math
    L_\beta = L_{\text{Rec.}} + \beta \mathrm{KL},
```
for a fixed $\beta$. However, they might suffer from posterior collapse, where the variational posterior distribution $q_\phi(z\mid y)$ becomes equal to the prior $p(z)$ and independent from the observation. In this work, through a local stability analysis, we derive a critical value 
```math
\beta_c = \frac{\lambda_\max(\Sigma)}{\sigma^2} \frac{Ka+1}{K a^2 \psi_1(a)}
```
above which the collapsed solution is a local minimum in Dirichlet $\beta$-VAEs with a symmetric prior and an affine Gaussian decoder and where
- A symmetric Dirichlet prior $p(z)=\mathrm{Dir}(a\mathbf{1}_K)$, with $z \in \Delta^{K-1}$ (the simplex) and $a>0$; 
- The largest eigenvalue $\lambda_{\max}(\Sigma)$ of the data covariance matrix $\Sigma$;
- The Gaussian likelihood variance $\sigma^2$;
the  critical $\beta$-threshold is
$$
    \beta_c = \frac{\lambda_{\max}(\Sigma)}{\sigma^2}\frac{Ka+1}{Ka^2\psi_1(a)}
$$
where $\psi_1$ denotes the trigamma function. 

Our experiments show that, although $\beta_c$ is derived from a local analysis, it remains a practical reference scale for anticipating and diagnosing posterior collapse, or for guiding the $\beta$ choice.


## Installation

Use `--extra cpu` for CPU installation or `--extra cu128` for an NVIDIA GPU with a CUDA 12.8-compatible driver.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run one of these commands from the repository root for CPU or GPU installation:

```bash
uv sync --extra cpu 
uv sync --extra cu128 
```

We used an NVIDIA GPU with a compatible CUDA 12.8 driver. The environment is specified in `pyproject.toml`. Python 3.12 is the default.

## Running the experiments in the paper

By default, the training experiments use a short grid with 1 seed (`--seeds 0`) for each combination of parameters. The option `--paper` selects the grid used in the paper.

Use `--ratios` to choose the values $\beta/\beta_c$, `--priors` to choose the concentrations for `prior-shift`, and `--seeds` to choose the seeds. The options `--epochs`, and `--width` change the number of epochs, and the encoder width. Use `--help` to list its options. Training uses CUDA when available and CPU otherwise. 

### Critical threshold in convex archetypal analysis

We train a Dirichlet $\beta$-VAE on MNIST, FashionMNIST or SVHN, where each observation is reconstructed as a convex combination of $K$ learned archetypes, with $K=3$ by default. For each dataset, we first compute $\beta_c$ and then train models for fixed values of $\beta$ below and above this threshold (see the paper for the exact grid). 

To run the full grid of the paper on MNIST and SVHN:

```bash
uv run python -m dirvae archetypal --dataset mnist --paper
uv run python -m dirvae archetypal --dataset fashionmnist --paper
uv run python -m dirvae archetypal --dataset svhn --paper
```

### Effect of the prior's parameter

We vary the parameter $a>0$ of the symmetric prior $p(z)=\mathrm{Dir}(a\mathbf{1}_K)$ while keeping the synthetic dataset fixed for a fixed $K$. We compare posterior collapse as a function of $\beta$ and $\beta/\beta_c(a)$ to show how the prior concentration shifts the collapse threshold.

To use the full grid of the paper for $K=20$ and $K=50$ (CUDA is used when available):

```bash
uv run python -m dirvae prior-shift --paper --k 20 --out results/prior-k20
uv run python -m dirvae prior-shift --paper --k 50 --out results/prior-k50
```

### Hyperspectral unmixing

Each pixel spectrum is assumed to be a linear combination of the pure material spectra, with $K=3$ materials for Samson and $K=4$ for Jasper Ridge. We train Dirichlet $\beta$-VAEs for $\beta$ values below and above $\beta_c$ to show the onset of posterior collapse above $\beta_c$.

Training uses only the observed pixel spectra given by `--data-file`. The ground truth is used only after training to evaluate the learned material spectra and abundances.

Download Samson (95 × 95 pixels, 156 bands) and Jasper Ridge (100 × 100 pixels, 198 bands) from the [dataset page](https://lesun.weebly.com/hyperspectral-data-set.html). Use the MATLAB versions where variables will be detected automatically. A [data mirror](https://github.com/gaetanosettembre/data_unmixing) is also available. 

```bash
uv run python -m dirvae unmixing --dataset samson --paper --data-file data/Samson.mat --gt-file data/Samson_GT.mat

uv run python -m dirvae unmixing --dataset jasperridge --paper --data-file data/jasperRidge2_R198.mat --gt-file data/Jasper_GT.mat
```

By default, we train both nonnegative decoder variants (clamp and softplus). Use `--decoder clamp` or `--decoder softplus` to train only one of them. To train on Jasper Ridge with a Monte Carlo estimate of the reconstruction term, use the clamp decoder, four posterior samples per observation and 3,000 minibatch updates:

```bash
uv run python -m dirvae unmixing --dataset jasperridge \
    --data-file data/jasperRidge2_R198.mat --gt-file data/Jasper_GT.mat \
    --decoder clamp --samples 4 --updates 3000 --seeds 0 \
    --ratios 0.1 0.2 0.5 0.8 0.9 0.95 1 1.1 1.2 1.5 2 3 \
    --out results/jasper-mc
```

### Nonlinear decoder (Appendix F)

We replace the affine decoder with a shallow nonlinear decoder and train on MNIST and Samson. We test whether $\beta_c$, derived for the affine decoder, remains a useful reference for posterior collapse in this case. 

```bash
uv run python -m dirvae nonlinear --dataset mnist --paper
uv run python -m dirvae nonlinear --dataset samson --paper --data-file data/Samson.mat
```

### Local curvature at posterior collapse 

At collapse $q_\phi(z\mid y)=p(z)$, the posterior parameters and the decoder are perturbed along the directions of the largest eigenvalue of the data covariance. We measure the change in the negative $\beta$-ELBO and compare its quadratic coefficient $\mathcal{Q}_\beta$ (computed by finite differences) with the prediction of the local stability analysis. This checks change of sign of the curvature at $\beta = \beta_c$.

```bash
uv run python -m dirvae curvature
```

## If you want to use the threshold on your own data

```python
from dirvae import compute_beta_c

# Y: (n_samples, n_features), a: concentration per component.
beta_c = compute_beta_c(Y, k=3, a=1.0, sigma2=0.01)
```

## Outputs

Each training sweep writes `config.json`, `metrics.csv` (one row per run), `summary.csv` (statistics across seeds), and PDF plots to `results/`. The default output directory ends in `default/` or `paper/`. Image simplex coordinates, decoded vertices and HSI abundances are saved as NPZ files for the first selected seed. Add `--save-models` to save checkpoints. Use a distinct `--out` directory for independent sweeps.

## Citation

If you want to cite this work:

```bibtex
@inproceedings{doutsascritical,
  title={A Critical $\beta$-Scale for Posterior Collapse in Dirichlet $\beta$-VAEs},
  author={Doutsas, Delphine and Figliuzzi, Bruno},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems}
}
```

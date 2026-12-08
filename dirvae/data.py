import numpy as np
import torch
from scipy.io import loadmat


def synthetic(n=8000, d=150, k=20, seed=0, a_data=1., tau=4., sigma_factor=1.):
    """Synthetic linear mixture model of Appendix C.1, in float64."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        w = tau * torch.randn(d, k, dtype=torch.float64)
        w = w - w.mean(dim=1, keepdim=True)
        sigma2 = float(sigma_factor**2 * w.square().sum() / (d * k * (k * a_data + 1)))
        z = torch.distributions.Dirichlet(torch.full((k,), a_data, dtype=torch.float64)).sample((n,))
        y = z @ w.T + sigma2**0.5 * torch.randn(n, d, dtype=torch.float64)
    return y, sigma2


DEFAULT_IMAGE_CLASSES = {"mnist": (0, 1, 7), "fashionmnist": (1, 3, 8), "svhn": (0, 1, 7)}


def images(name, root, limit=None, seed=0, classes=None):
    from torchvision import datasets

    classes = DEFAULT_IMAGE_CLASSES[name] if classes is None else tuple(classes)
    if not classes or len(set(classes)) != len(classes) or any(c not in range(10) for c in classes):
        raise ValueError("Select one or more distinct class IDs between 0 and 9.")
    rng = np.random.default_rng(seed)
    if name == "svhn":
        ds = datasets.SVHN(root, split="train", download=True)
        labels = np.asarray(ds.labels)
        idx = np.concatenate([rng.choice(np.flatnonzero(labels == c), 3000, replace=False) for c in classes])
        shape = (3, 32, 32)
    else:
        cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
        ds = cls(root, train=True, download=True)
        labels = np.asarray(ds.targets)
        idx = np.flatnonzero(np.isin(labels, classes))
        shape = (1, 28, 28)
    if limit is not None and limit < len(idx):
        idx = rng.choice(idx, size=limit, replace=False)
    data = torch.as_tensor(ds.data)[idx].float().flatten(1) / 255
    return data, labels[idx], shape


HSI_SHAPES = {"samson": (95, 95, 156, 3), "jasperridge": (100, 100, 198, 4)}


def _mat_array(path, keys, rows, cols, spatial=None):
    mat = loadmat(path)
    for candidate in keys:
        if candidate not in mat:
            continue
        x = np.asarray(mat[candidate], dtype=np.float64)
        if x.shape == (rows, cols):
            return x
        if x.shape == (cols, rows):
            return x.T
        if spatial is not None:
            h, w = spatial
            if x.shape == (h, w, cols):
                return x.reshape(rows, cols, order="F")
            if x.shape == (cols, h, w):
                return x.transpose(1, 2, 0).reshape(rows, cols, order="F")
    available = {name: arr.shape for name, arr in mat.items() if not name.startswith("__")}
    raise ValueError(f"{path}: expected {keys} with shape ({rows}, {cols}) or its transpose. Available arrays: {available}")


def hyperspectral(name, data_file, gt_file=None):
    h, w, d, k = HSI_SHAPES[name]
    if data_file is None:
        raise ValueError("Supply the MATLAB scene with --data-file (see README).")
    y = _mat_array(data_file, ["Y", "V", "X"], h*w, d, (h, w))
    if not np.isfinite(y).all() or y.max() <= 0:
        raise ValueError("Invalid reflectance data.")
    y = y / y.max()
    endmembers = abundances = None
    if gt_file is not None:
        endmembers = _mat_array(gt_file, ["M", "E", "endmembers"], d, k)
        abundances = _mat_array(gt_file, ["A", "S", "XT", "abundances"], h*w, k, (h, w))
    return torch.from_numpy(y), endmembers, abundances, (h, w)

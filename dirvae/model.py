import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Dirichlet, kl_divergence


def mlp(d, k, widths):
    layers = []
    for width in widths:
        layer = nn.Linear(d, width)
        nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("tanh"))
        nn.init.zeros_(layer.bias)
        layers.extend([layer, nn.Tanh()])
        d = width
    layer = nn.Linear(d, k)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers, layer)


def expected_squared_error(y, gamma, w, b=None):
    """Exact Dirichlet reconstruction expectation, per observation (Eq. 25).

    w has shape (D, K). The variance term is evaluated without forming
    a batch of covariance matrices.
    """
    s = gamma.sum(dim=-1, keepdim=True)
    m = gamma / s
    # (centering the columns is the same as applying P_T to project 
    # onto the tangent space of the simplex)
    wt = w - w.mean(dim=1, keepdim=True)
    pred = F.linear(m, w, b)
    variance = (m @ wt.square().sum(dim=0) - (m @ wt.T).square().sum(dim=-1)) / (s.squeeze(-1) + 1)
    return (y - pred).square().sum(dim=-1) + variance.clamp_min(0)


class DirichletVAE(nn.Module):
    def __init__(self, d, k, width=128, depth=2, decoder="linear", decoder_width=128):
        super().__init__()
        self.k = k
        self.decoder_type = decoder
        self.encoder = mlp(d, k, [width] * depth)
        if decoder.startswith("nonlinear"):
            self.decoder = mlp(k, d, [decoder_width])
            if decoder == "nonlinear-positive":
                # Samson: W2 h(z), no output bias
                self.decoder[-1].bias = None
        else:
            self.decoder = nn.Linear(k, d, bias=(decoder == "linear"))
            nn.init.xavier_uniform_(self.decoder.weight)
            if self.decoder.bias is not None:
                nn.init.zeros_(self.decoder.bias)

    def encode(self, y):
        return F.softplus(self.encoder(y)) + 1e-4

    @property
    def weight(self):
        if self.decoder_type.startswith("nonlinear"):
            raise ValueError("A nonlinear decoder has no single mixing matrix.")
        w = self.decoder.weight
        return F.softplus(w) + 1e-8 if self.decoder_type == "softplus" else w

    def decode(self, z):
        if self.decoder_type == "softplus":
            return F.linear(z, self.weight, self.decoder.bias)
        y = self.decoder(z)
        return F.softplus(y) + 1e-8 if self.decoder_type == "nonlinear-positive" else y

    @torch.no_grad()
    def constrain(self):
        if self.decoder_type == "clamp":
            self.decoder.weight.clamp_(min=0)

    def loss(self, y, a, beta, sigma2, samples=4):
        gamma = self.encode(y)
        q = Dirichlet(gamma)
        kl = kl_divergence(q, Dirichlet(torch.full_like(gamma, a)))
        if samples == 0:
            rec = expected_squared_error(y, gamma, self.weight, self.decoder.bias)
        else:
            z = q.rsample((samples,))
            rec = (y - self.decode(z)).square().sum(dim=-1).mean(dim=0)
        return (rec / (2 * sigma2) + beta * kl).mean()

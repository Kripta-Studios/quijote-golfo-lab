"""Frozen search spaces for ck_050, ordered like the runtime mixture."""

from itertools import product
from typing import Any

Params = dict[str, Any]


def grid(**axes: tuple) -> list[Params]:
    return [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]


BIAS = grid(rank=(0,), eta_b=(0.0, 0.03, 0.08, 0.20, 0.45), gamma_b=(0.99, 0.997, 1.0))
WEIGHTS = grid(
    rank=(32, 64),
    eta_w=(0.1, 0.3, 0.7, 1.4),
    lambda_rls=(8.0, 24.0, 64.0),
    gamma_w=(0.985, 0.995),
    beta_m=(0.0, 0.5),
    warmup=(1, 16),
)
NEWTON = grid(
    beta0=(0.98, 1.0, 1.02),
    h0=(16.0, 64.0, 256.0),
    gamma_beta=(0.99, 0.997, 1.0),
    lambda_beta=(0.5, 2.0, 8.0),
)
SOFT = grid(
    eta_sb=(0.0, 0.02, 0.05, 0.1, 0.18, 0.3, 0.45),
    alpha_fs=(0.0, 0.001, 0.005, 0.015, 0.04),
)

INDEXES = [
    {"name": "raw_fm_short", "type": "wavelet_fm"},
    {"name": "raw_fm_long", "type": "wavelet_fm", "share_from": "raw_fm_short"},
    {"name": "canon", "type": "canonical_fm"},
    {"name": "morph", "type": "morph_trie"},
]
DOCUMENTS = ["dawg", "unigram", "cache"]
SOLO = {
    "raw_fm_short": grid(
        min_order=(1, 2, 3),
        max_order=(7,),
        discount=(0.4, 0.6, 0.75),
        theta=(1.0, 4.0, 16.0),
    ),
    "raw_fm_long": grid(
        min_order=(5, 6, 8),
        max_order=(1000,),
        discount=(0.3, 0.5, 0.7),
        theta=(0.25, 1.0, 4.0),
    ),
    "canon": grid(
        min_order=(2, 3, 4, 6),
        max_order=(1000,),
        discount=(0.4, 0.6, 0.75),
        theta=(1.0, 4.0, 16.0),
    ),
    "morph": grid(theta_morph=(0.0, 4.0, 16.0, 64.0)),
    "dawg": grid(
        min_order=(1, 2, 3), discount=(0.45, 0.65, 0.8), theta=(1.0, 4.0, 12.0)
    ),
    "unigram": grid(
        alpha_0=(16.0, 64.0, 256.0, 512.0),
        rho_uni=(0.98, 0.995, 1.0),
        d_uni=(0.0, 0.25),
    ),
    "cache": grid(
        theta_c=(8.0, 16.0, 24.0, 32.0),
        lambda_rec=(0.0, 0.05, 0.15, 0.4),
        kappa_c=(32.0, 64.0, 128.0, 256.0),
    ),
}

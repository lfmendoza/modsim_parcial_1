from __future__ import annotations
import random
from typing import List, Tuple
import numpy as np

# ----- Set de Datos proporcionados -----
VALUES: List[float] = [2, 6, 5, 9, 5, 5, 5, 4, 2, 2]
PROBS:  List[float] = [0.18, 0.03, 0.11, 0.16, 0.08, 0.04, 0.07, 0.03, 0.02, 0.28]

# ------------------------ Utilidades de muestreo ------------------------
def build_cdf(probs: List[float]) -> np.ndarray:
    cdf = np.cumsum(probs, dtype=float)
    cdf[-1] = 1.0  # robustez
    return cdf

def inv_transform_index(u: float, cdf: np.ndarray) -> int:
    return int(np.searchsorted(cdf, u, side="left"))

def sample_with_replacement(size: int, values: List[float], cdf: np.ndarray, rng: random.Random) -> np.ndarray:
    idxs = [inv_transform_index(rng.random(), cdf) for _ in range(size)]
    return np.array([values[i] for i in idxs], dtype=float)

# ------------------------ Bootstrapping ------------------------
def bootstrap_means(iters: int, sample_size: int, values: List[float], probs: List[float], seed: int) -> np.ndarray:
    rng = random.Random(seed)
    cdf = build_cdf(probs)
    out = np.empty(iters, dtype=float)
    for b in range(iters):
        sample = sample_with_replacement(sample_size, values, cdf, rng)
        out[b] = float(np.mean(sample))
    return out

# ------------------------ Discretización en K bins ------------------------
def discretize_uniform_bins(data: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    low, high = float(np.min(data)), float(np.max(data))
    edges = np.linspace(low, high, k + 1)
    counts, _ = np.histogram(data, bins=edges)
    probs = counts / counts.sum() if counts.sum() > 0 else np.ones(k) / k
    mids = 0.5 * (edges[:-1] + edges[1:])
    return edges, probs, mids

# ------------------------ LCG + Aceptación–Rechazo ------------------------
class LCG:
    """LCG mixto (reproducible, minimalista)."""
    __slots__ = ("state", "a", "c", "m")
    def __init__(self, seed: int = 2025, a: int = 1103515245, c: int = 12345, m: int = 2**31):
        self.state = seed % m
        self.a, self.c, self.m = a, c, m
    def rand(self) -> float:
        self.state = (self.a * self.state + self.c) % self.m
        return self.state / self.m  # U[0,1)

def accept_reject(n: int, p_target: np.ndarray, seed: int) -> np.ndarray:
    k = len(p_target)
    p = p_target / p_target.sum() if p_target.sum() > 0 else np.ones(k) / k
    max_p = float(np.max(p))
    lcg = LCG(seed=seed)
    samples = np.empty(n, dtype=int)
    i = 0
    while i < n:
        j = min(int(lcg.rand() * k), k - 1)   # propuesta uniforme
        u = lcg.rand()
        if u <= (p[j] / max_p if max_p > 0 else 1.0):  # aceptación
            samples[i] = j
            i += 1
    return samples

# ------------------------ Pipeline compacto (opcional) ------------------------
def run_pipeline(
    iters: int = 10_000, sample_n: int = 10, bins: int = 5, seed_boot: int = 42, seed_lcg: int = 2025, center: bool = True
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Corre todo y devuelve:
    means, std_means, edges, p_bins, mids, pmf_ar, c_const
    """
    orig_mean = float(np.mean(VALUES))
    data = [v - orig_mean for v in VALUES] if center else list(map(float, VALUES))
    means = bootstrap_means(iters, sample_n, data, PROBS, seed_boot)
    std_means = float(np.std(means, ddof=1))
    edges, p_bins, mids = discretize_uniform_bins(means, bins)
    samples = accept_reject(10_000, p_bins, seed_lcg)
    counts_ar = np.array([np.sum(samples == j) for j in range(bins)], dtype=float)
    pmf_ar = counts_ar / counts_ar.sum()
    c_const = float(bins * np.max(p_bins))
    return means, std_means, edges, p_bins, mids, pmf_ar, c_const

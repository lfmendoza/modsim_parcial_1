#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Genera artefactos para el informe: imágenes y .tex parciales en build/."""
from __future__ import annotations
import argparse, os
import numpy as np
import matplotlib.pyplot as plt
from sim_core import run_pipeline

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def save_hist(means: np.ndarray, path: str) -> None:
    plt.figure()
    plt.hist(means, bins=30)
    plt.title("Distribución de medias (Bootstrapping)")
    plt.xlabel("Media muestral")
    plt.ylabel("Frecuencia")
    plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()

def save_pmf(p: np.ndarray, path: str) -> None:
    plt.figure()
    plt.bar(range(len(p)), p)
    plt.title("Función de masa de probabilidad (PMF) estimada")
    plt.xlabel("Categoría (rango #)"); plt.ylabel("Probabilidad")
    plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()

def save_cdf(p: np.ndarray, path: str) -> None:
    cdf = np.cumsum(p)
    xs = np.arange(len(p))
    plt.figure()
    plt.step(xs, cdf, where="post")
    plt.ylim(0, 1.05)
    plt.title("Función de distribución acumulada (CDF) estimada")
    plt.xlabel("Categoría (rango #)"); plt.ylabel("Probabilidad acumulada")
    plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()

def write_stats_tex(path: str, std_means: float, c_const: float) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("% generado por make_artifacts.py\n")
        f.write("\\newcommand{\\StdMeans}{%.6f}\n" % std_means)
        f.write("\\newcommand{\\ConstRechazo}{%.3f}\n" % c_const)

def write_bins_table_tex(path: str, edges: np.ndarray, probs: np.ndarray, mids: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("% tabla generada por make_artifacts.py\n")
        f.write("\\begin{tabular}{@{}lcc@{}}\\toprule\nRango & $p_i$ & Punto medio \\\\\n\\midrule\n")
        k = len(probs)
        for i in range(k):
            left, right = edges[i], edges[i+1]
            rb = ")" if i < k - 1 else "]"
            f.write("B%d=[%.6f,\\,%.6f%s] & %.6f & %.6f \\\\\n" % (i, left, right, rb, probs[i], mids[i]))
        f.write("\\bottomrule\n\\end{tabular}\n")

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Crea figuras y .tex para el informe.")
    ap.add_argument("--iters", type=int, default=10_000)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--seed_boot", type=int, default=42)
    ap.add_argument("--seed_lcg", type=int, default=2025)
    ap.add_argument("--center", action="store_true")
    ap.add_argument("--outdir", default="build")
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    ensure_dir(args.outdir)

    means, std_means, edges, p_bins, mids, pmf_ar, c_const = run_pipeline(
        iters=args.iters, sample_n=args.n, bins=args.bins,
        seed_boot=args.seed_boot, seed_lcg=args.seed_lcg, center=args.center
    )

    # guardar gráficos
    save_hist(means, os.path.join(args.outdir, "hist_bootstrap.png"))
    save_pmf(pmf_ar, os.path.join(args.outdir, "pmf_ar.png"))
    save_cdf(pmf_ar, os.path.join(args.outdir, "cdf_ar.png"))

    # guardar fragmentos .tex
    write_stats_tex(os.path.join(args.outdir, "generated_stats.tex"), std_means, c_const)
    write_bins_table_tex(os.path.join(args.outdir, "generated_bins_table.tex"), edges, p_bins, mids)

    print("Artefactos en:", os.path.abspath(args.outdir))

if __name__ == "__main__":
    main()

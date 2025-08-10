#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compila el informe LaTeX (requiere que make_artifacts.py ya haya corrido)."""
import os, shutil, subprocess, sys

def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

def main() -> None:
    latex = shutil.which("pdflatex") or shutil.which("xelatex") or shutil.which("lualatex")
    if not latex:
        print("No se encontró pdflatex/xelatex/lualatex en PATH.")
        print("Ejemplo:  pdflatex informe_modsim.tex")
        sys.exit(1)
    # 2 pasadas para enlaces/refs
    run([latex, "-interaction=nonstopmode", "-halt-on-error", "informe_modsim.tex"])
    run([latex, "-interaction=nonstopmode", "-halt-on-error", "informe_modsim.tex"])

if __name__ == "__main__":
    main()

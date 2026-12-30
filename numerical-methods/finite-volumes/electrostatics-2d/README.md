# Electrostatics in two dimensions

Application 2 — résolution de l’équation de Laplace dans une cavité rectangulaire par volumes finis centrés sur les cellules. Comparaison du potentiel, du champ électrique, des charges de bord et de l’énergie à la solution analytique.

- [Notebook](electrostatics-2d.ipynb) : calculs et résultats.
- [Script Python](electrostatics-2d.py) : solveur et figures.
- [Convergence](electrostatics-2d-convergence.csv) : quatre maillages.
- [Figures](electrostatics-2d-figures.pdf) : sept figures.
- [Application 2 (LaTeX)](application-2.tex) et [panneaux PDF](electrostatics-2d-panels.pdf).

```bash
python -m pip install numpy scipy matplotlib
python electrostatics-2d.py
```

Le script écrit les résultats dans `results/`. La section LaTeX utilise `amsmath`, `amssymb`, `graphicx` et `subcaption`.

Références : J. D. Jackson, *Classical Electrodynamics*, 3e éd., § 2.9 ; R. Eymard, T. Gallouët et R. Herbin, *Finite Volume Methods*, Handbook of Numerical Analysis, vol. 7, 2000.

# Electrostatics in two dimensions

Application 2 — résolution de l'équation de Laplace dans une cavité rectangulaire par volumes finis centrés sur les cellules. Le potentiel, le champ électrique, les charges de bord et l'énergie sont comparés à la solution analytique.

- [Notebook](electrostatics-2d.ipynb) : calculs exécutés et résultats.
- [Script](electrostatics-2d.py) : solveur et génération des figures.
- [Convergence](electrostatics-2d-convergence.csv) : quatre maillages.
- [Figures](electrostatics-2d-figures.pdf) : sept figures.

```bash
python -m pip install numpy scipy matplotlib
python electrostatics-2d.py
```

Le script écrit les résultats dans le dossier results/.

Références : J. D. Jackson, Classical Electrodynamics, 3e éd., § 2.9 ; R. Eymard, T. Gallouët et R. Herbin, Finite Volume Methods, Handbook of Numerical Analysis, vol. 7, 2000.

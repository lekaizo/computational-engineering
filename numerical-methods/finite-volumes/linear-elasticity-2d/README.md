# Élasticité linéaire en dimension deux

Application de la méthode des volumes finis aux équations de Navier–Cauchy : poutre rectangulaire soumise à un chargement transversal, avec solution analytique de référence.

## Fichiers

- [Notebook exécuté](linear-elasticity-2d.ipynb) : formulation, discrétisation, simulation et résultats.
- [Script Python](linear-elasticity-2d.py) : reproduction des calculs et des figures.
- [Figures PDF](linear-elasticity-2d-figures.pdf) : illustrations en qualité vectorielle.
- [Données de convergence](linear-elasticity-2d-convergence.csv) : résultats sur quatre maillages.

## Reproduction

```bash
python -m pip install numpy scipy matplotlib
python linear-elasticity-2d.py
```

Le notebook peut également être exécuté intégralement dans Jupyter. Les résultats sont comparés à la solution analytique aux mêmes centres de cellules.

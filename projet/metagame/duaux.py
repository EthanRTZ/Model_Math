"""TP3 : la classe Dual du TP, étendue aux vecteurs.

Au TP3, le gradient demandait une évaluation par variable. Ici un seul Dual porte
toutes les dérivées à la fois : pour un vecteur de n nombres, `valeur` a pour
taille n et `derivee` est un tableau n x n, où derivee[i, j] est la dérivée de
la composante i par rapport à la variable j.
"""

import numpy as np


def en_colonne(v):
    """Ajoute une dimension à v, pour multiplier la ligne i de derivee par v[i]."""
    return np.asarray(v)[..., np.newaxis]


class Dual:
    def __init__(self, valeur, derivee):
        self.valeur = valeur
        self.derivee = derivee

    def __sub__(self, constante):
        return Dual(self.valeur - constante, self.derivee)

    def __mul__(self, autre):
        if not isinstance(autre, Dual):  # produit par une constante
            return Dual(self.valeur * autre, self.derivee * autre)
        return Dual(
            self.valeur * autre.valeur,
            self.derivee * en_colonne(autre.valeur) + en_colonne(self.valeur) * autre.derivee,
        )

    def __truediv__(self, autre):
        numerateur = self.derivee * en_colonne(autre.valeur) - en_colonne(self.valeur) * autre.derivee
        return Dual(self.valeur / autre.valeur, numerateur / en_colonne(autre.valeur) ** 2)


def exp(u):
    return Dual(np.exp(u.valeur), en_colonne(np.exp(u.valeur)) * u.derivee)


def somme(u):
    return Dual(np.sum(u.valeur), np.sum(u.derivee, axis=0))


def partie_positive(u):
    """max(u, 0) : la dérivée est conservée là où u > 0, nulle ailleurs."""
    positif = u.valeur > 0
    return Dual(u.valeur * positif, u.derivee * en_colonne(positif))


def multiplier(matrice, u):
    """Produit d'une matrice constante par un vecteur dual."""
    return Dual(matrice @ u.valeur, matrice @ u.derivee)


def gradient(point, fonction, G):
    """(valeur, gradient) de fonction(point, G)."""
    n = len(point)
    # Dérivée de la variable i par rapport à la variable j : 1 si i = j, 0 sinon.
    resultat = fonction(Dual(point, np.eye(n)), G)
    return resultat.valeur, resultat.derivee


def evaluer(point, fonction, G):
    """Seulement la valeur : les variables sont traitées comme des constantes."""
    return fonction(Dual(point, np.zeros((len(point), 1))), G).valeur

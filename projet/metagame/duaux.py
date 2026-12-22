"""TP3 : nombres duaux, étendus aux vecteurs numpy.

Un Dual porte un vecteur `valeur` de taille n et un tableau `derivee` de taille
(n, m) : ses dérivées selon m directions suivies en même temps. Avec m = 1 on
obtient une dérivée directionnelle, avec m = n un gradient complet.
"""

import numpy as np


class Dual:
    __array_priority__ = 1000  # numpy laisse la main à nos opérateurs réfléchis

    def __init__(self, valeur, derivee):
        self.valeur = np.asarray(valeur, dtype=float)
        self.derivee = np.asarray(derivee, dtype=float)

    @staticmethod
    def _eclater(autre):
        return (autre.valeur, autre.derivee) if isinstance(autre, Dual) else (np.asarray(autre), 0.0)

    def __add__(self, autre):
        valeur, derivee = Dual._eclater(autre)
        return Dual(self.valeur + valeur, self.derivee + derivee)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.valeur, -self.derivee)

    def __sub__(self, autre):
        return self + (-autre)

    def __rsub__(self, autre):
        return (-self) + autre

    def __mul__(self, autre):
        valeur, derivee = Dual._eclater(autre)
        return Dual(
            self.valeur * valeur,
            self.derivee * valeur[..., None] + self.valeur[..., None] * derivee,
        )

    __rmul__ = __mul__

    def __truediv__(self, autre):
        valeur, derivee = Dual._eclater(autre)
        quotient = self.valeur / valeur
        return Dual(quotient, (self.derivee - quotient[..., None] * derivee) / valeur[..., None])

    def __rmatmul__(self, matrice):
        """Produit matrice constante @ vecteur dual : la dérivée suit la même matrice."""
        return Dual(matrice @ self.valeur, matrice @ self.derivee)


def exp(u):
    if not isinstance(u, Dual):
        return np.exp(u)
    e = np.exp(u.valeur)
    return Dual(e, e[..., None] * u.derivee)


def somme(u):
    if not isinstance(u, Dual):
        return np.sum(u)
    return Dual(u.valeur.sum(), u.derivee.sum(axis=0))


def partie_positive(u):
    if not isinstance(u, Dual):
        return np.maximum(u, 0.0)
    positif = u.valeur > 0
    return Dual(np.where(positif, u.valeur, 0.0), positif[..., None] * u.derivee)


def decaler(u):
    """Soustrait le maximum, traité comme une constante, pour éviter les débordements d'exp."""
    return u - (u.valeur.max() if isinstance(u, Dual) else np.max(u))


def gradient(fonction, point):
    """(valeur, gradient) d'une fonction à valeur réelle, en suivant toutes les directions."""
    sortie = fonction(Dual(point, np.eye(len(point))))
    return float(sortie.valeur), sortie.derivee


def derivee_directionnelle(fonction, point, direction):
    """(f(x), J_f(x) · direction) pour une fonction à valeur vectorielle."""
    sortie = fonction(Dual(point, np.asarray(direction)[:, None]))
    return sortie.valeur, sortie.derivee[:, 0]

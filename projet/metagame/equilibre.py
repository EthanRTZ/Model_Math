"""L'équilibre du jeu : la population contre laquelle aucune combinaison ne gagne."""

import numpy as np
from scipy.optimize import linprog

from .duaux import exp, multiplier, partie_positive, somme


def exploitabilite(G, p):
    """Gain du meilleur contre à la population p. Nulle si et seulement si p est un équilibre."""
    return np.max(G @ p)


def equilibre_exact(G):
    """Référence par programmation linéaire (scipy) : p >= 0, somme 1, G p <= 0.

    Attention au signe : avec G p >= 0, le solveur renvoie sans prévenir la pire
    population possible. On vérifie donc l'exploitabilité avant de rendre p.
    """
    n = len(G)
    # Rien à minimiser : on cherche seulement un p qui respecte les contraintes.
    solution = linprog(np.zeros(n), A_ub=G, b_ub=np.zeros(n), A_eq=np.ones((1, n)), b_eq=[1])
    p = solution.x
    p[p < 1e-10] = 0
    p = p / p.sum()
    if exploitabilite(G, p) > 1e-7:
        raise RuntimeError("le solveur n'a pas trouvé d'équilibre")
    return p


def est_unique(G, p):
    """L'équilibre p est-il le seul ?

    Deux conditions suffisent : tout ce qui n'est pas joué perd strictement contre
    p, et les gains nuls entre combinaisons jouées ne laissent qu'un mélange possible.
    """
    joues = p > 0
    gains = G @ p
    if np.any(gains[~joues] > -1e-9):
        return False
    sous_jeu = G[joues][:, joues]
    # Le système sous_jeu @ q = 0 a une seule direction de solutions : p lui-même.
    return np.linalg.matrix_rank(sous_jeu) == joues.sum() - 1


def perte(p, G):
    """Demi-somme des carrés des gains des contres : nulle seulement à l'équilibre."""
    gains = partie_positive(multiplier(G, p))
    return somme(gains * gains) * 0.5


def perte_softmax(theta, G):
    """La perte, avec p = softmax(theta)."""
    poids = exp(theta - np.max(theta.valeur))
    return perte(poids / somme(poids), G)


def perte_carree(theta, G):
    """La perte, avec p = theta² / somme(theta²) : une part nulle est atteinte en
    theta = 0, alors que softmax la repousse à l'infini."""
    carres = theta * theta
    return perte(carres / somme(carres), G)

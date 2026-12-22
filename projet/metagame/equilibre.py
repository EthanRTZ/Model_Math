"""L'équilibre du jeu : la population contre laquelle aucune combinaison ne gagne."""

import numpy as np
from scipy.optimize import linprog, minimize

from .duaux import partie_positive, somme
from .dynamique import softmax


def exploitabilite(G, p):
    """Gain du meilleur contre à la population p. Nulle si et seulement si p est un équilibre."""
    return float((G @ p).max())


def equilibre_exact(G):
    """Référence par programmation linéaire (scipy) : p >= 0, somme 1, G p <= 0.

    Attention au signe : avec G p >= 0, le solveur renvoie sans broncher la pire
    population possible. On vérifie donc l'exploitabilité avant de rendre p.
    """
    n = len(G)
    solution = linprog(np.zeros(n), A_ub=G, b_ub=np.zeros(n), A_eq=np.ones((1, n)), b_eq=[1.0])
    p = np.where(solution.x > 1e-10, solution.x, 0.0)
    p /= p.sum()
    if exploitabilite(G, p) > 1e-7:
        raise RuntimeError("le solveur n'a pas trouvé d'équilibre")
    return p


def est_unique(G, p, tolerance=1e-9):
    """Condition suffisante d'unicité : seules les combinaisons jouées sont des
    meilleures réponses, et elles ne laissent qu'un seul mélange possible."""
    support = p > 0
    meilleures = (G @ p) > -tolerance
    if not np.array_equal(support, meilleures):
        return False
    sous_jeu = np.vstack([G[np.ix_(support, support)], np.ones(support.sum())])
    return np.linalg.matrix_rank(sous_jeu) == support.sum()


def perte(G):
    """Fonction à minimiser : demi-somme des carrés des gains des contres."""

    def valeur(theta):
        gains = partie_positive(G @ softmax(theta))
        return somme(gains * gains) * 0.5

    return valeur


def perte_carree(G):
    """Même perte, avec p = theta² / somme(theta²) : une part nulle est atteinte en theta = 0,
    alors que softmax la repousse à l'infini."""

    def valeur(theta):
        carres = theta * theta
        gains = partie_positive(G @ (carres / somme(carres)))
        return somme(gains * gains) * 0.5

    return valeur


def equilibre_le_plus_varie(G):
    """Quand il existe plusieurs équilibres, celui d'entropie maximale.

    Tout équilibre ne joue que des meilleures réponses à n'importe quel autre
    équilibre : on peut donc se restreindre à celles du premier trouvé.
    """
    depart = equilibre_exact(G)
    if est_unique(G, depart):
        return depart
    candidats = np.flatnonzero(G @ depart > -1e-9)
    sous_jeu = G[:, candidats]
    k = len(candidats)

    def oppose_de_l_entropie(q):
        logarithme = np.log(np.maximum(q, 1e-15))
        return q @ logarithme, logarithme + 1

    solution = minimize(
        oppose_de_l_entropie,
        0.99 * depart[candidats] + 0.01 / k,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints=[
            {"type": "eq", "fun": lambda q: q.sum() - 1, "jac": lambda q: np.ones(k)},
            {"type": "ineq", "fun": lambda q: -sous_jeu @ q, "jac": lambda q: -sous_jeu},
        ],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    p = np.zeros(len(G))
    p[candidats] = np.maximum(solution.x, 0)
    p /= p.sum()
    # En cas d'échec du solveur, le premier équilibre reste une réponse valable.
    return p if exploitabilite(G, p) < 1e-7 else depart

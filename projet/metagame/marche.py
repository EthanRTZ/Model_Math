"""TP2 : le métagame vu comme une marche aléatoire, et son PageRank."""

import numpy as np


def matrice_de_transition(G, temperature=1.0):
    """P[i, j] : probabilité qu'un joueur de i, battu par j, adopte j.

    Le joueur ne copie que ce qui le bat, d'autant plus volontiers que la défaite
    est nette. La température joue le même rôle qu'au TP2 : basse, il ne copie que
    son pire ennemi ; haute, n'importe quel vainqueur.
    """
    n = len(G)
    P = np.zeros((n, n))
    for i in range(n):
        defaites = np.maximum(-G[i], 0)
        if defaites.max() == 0:
            P[i] = 1 / n  # un puits : rien ne bat i, on repart au hasard
        else:
            poids = (defaites / defaites.max()) ** (1 / temperature)
            P[i] = poids / poids.sum()
    return P


def pagerank(P, amortissement=0.85, tolerance=1e-12, iterations=10_000):
    """Distribution stationnaire avec saut aléatoire.

    Renvoie (rangs, ecarts), où ecarts[t] est le changement total au tour t.
    """
    n = len(P)
    v = np.ones(n) / n
    ecarts = []
    for _ in range(iterations):
        suivant = amortissement * (v @ P) + (1 - amortissement) / n
        ecart = np.abs(suivant - v).sum()
        ecarts.append(ecart)
        v = suivant
        if ecart < tolerance:
            break
    return v, ecarts


def deuxieme_valeur_propre(P):
    """Module de la deuxième valeur propre de P : elle fixe la vitesse d'oubli."""
    modules = np.abs(np.linalg.eigvals(P))
    return np.sort(modules)[-2]


def perplexite(p):
    """2 puissance l'entropie : le nombre de choix « réellement » en jeu."""
    p = p[p > 0]
    entropie = -np.sum(p * np.log2(p))
    return 2**entropie


def simuler_un_joueur(P, amortissement, tours, graine=0):
    """Fait marcher un joueur au hasard et renvoie le temps passé sur chaque combinaison."""
    aleatoire = np.random.default_rng(graine)
    n = len(P)
    cumul = np.cumsum(P, axis=1)
    visites = np.zeros(n)
    position = 0
    for _ in range(tours):
        if aleatoire.random() < amortissement:
            # Tirage selon la ligne P[position], à partir des probabilités cumulées.
            tirage = aleatoire.random() * cumul[position, -1]
            position = np.searchsorted(cumul[position], tirage, side="right")
        else:
            position = aleatoire.integers(n)
        visites[position] += 1
    return visites / tours

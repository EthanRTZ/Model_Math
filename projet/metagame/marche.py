"""TP2 : le métagame vu comme une marche aléatoire, et son PageRank."""

import numpy as np


def matrice_de_transition(G, temperature=1.0):
    """P[i, j] : probabilité qu'un joueur de i, battu par j, adopte j.

    Le joueur ne copie que ce qui le bat, d'autant plus volontiers que la défaite
    est nette. La température joue le rôle vu au TP2 : basse, il ne copie que son
    pire ennemi ; haute, n'importe quel vainqueur. Une combinaison que rien ne
    bat (un puits) envoie son joueur sur une combinaison au hasard.
    """
    defaites = np.maximum(-G, 0.0)
    pires = defaites.max(axis=1, keepdims=True)
    relatives = np.divide(defaites, pires, out=np.zeros_like(defaites), where=pires > 0)
    poids = np.where(relatives > 0, relatives ** (1.0 / temperature), 0.0)
    poids[pires.ravel() == 0] = 1.0
    return poids / poids.sum(axis=1, keepdims=True)


def pagerank(P, amortissement=0.85, tolerance=1e-12, iterations=10_000):
    """Distribution stationnaire avec saut aléatoire. Renvoie (rangs, historique des écarts)."""
    n = len(P)
    v = np.full(n, 1.0 / n)
    ecarts = []
    for _ in range(iterations):
        suivant = amortissement * (v @ P) + (1 - amortissement) / n
        ecarts.append(np.abs(suivant - v).sum())
        v = suivant
        if ecarts[-1] < tolerance:
            break
    return v, np.array(ecarts)


def deuxieme_valeur_propre(P):
    """Module de la deuxième valeur propre de P : elle fixe la vitesse d'oubli."""
    return float(np.sort(np.abs(np.linalg.eigvals(P)))[-2])


def perplexite(p):
    """2 puissance l'entropie : le nombre de choix « réellement » en jeu."""
    p = p[p > 0]
    return float(2.0 ** -np.sum(p * np.log2(p)))


def simuler_joueurs(P, amortissement, joueurs, tours, graine=0):
    """Vérification indépendante : de vrais joueurs qui changent d'équipe au hasard."""
    aleatoire = np.random.default_rng(graine)
    n = len(P)
    cumulees = np.cumsum(P, axis=1)
    cumulees[:, -1] = 1.0
    equipe = aleatoire.integers(n, size=joueurs)
    for _ in range(tours):
        copie = (aleatoire.random(joueurs)[:, None] > cumulees[equipe]).sum(axis=1)
        hasard = aleatoire.integers(n, size=joueurs)
        equipe = np.where(aleatoire.random(joueurs) < amortissement, copie, hasard)
    return np.bincount(equipe, minlength=n) / joueurs

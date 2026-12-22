"""TP1 : valeurs singulières calculées à la main, rang effectif, hiérarchie et cycles."""

import numpy as np


def puissance_iteree_par_bloc(M, k, iterations=200, graine=0):
    """Les k plus grandes valeurs singulières de M, et leurs vecteurs (colonnes de V).

    C'est la puissance itérée du TP1, appliquée à k vecteurs à la fois. Sans
    précaution, ils s'aligneraient tous sur la première direction : à chaque
    tour, la décomposition QR les remet perpendiculaires entre eux.
    """
    aleatoire = np.random.default_rng(graine)
    V, _ = np.linalg.qr(aleatoire.normal(size=(M.shape[1], k)))
    for _ in range(iterations):
        V, _ = np.linalg.qr(M.T @ (M @ V))
    valeurs = np.linalg.norm(M @ V, axis=0)
    return valeurs, V


def tronquer(U, S, Vt, k):
    """Meilleure approximation de rang k (Eckart-Young)."""
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]


def energie_cumulee(S):
    """energie[k - 1] : fraction de l'énergie portée par les k premières couches."""
    return np.cumsum(S**2) / np.sum(S**2)


def separer_hierarchie(G):
    """Écrit G = H + C : H[i, j] = force_i - force_j (hiérarchie), C le reste (cycles).

    La force est le gain moyen. H et C sont orthogonales, donc leurs énergies
    s'additionnent. Renvoie (force, H, C).
    """
    n = len(G)
    force = G.mean(axis=1)
    H = np.zeros((n, n))
    for i in range(n):
        H[i] = force[i] - force
    return force, H, G - H


def part_hierarchie(G):
    """Part de l'énergie de G expliquée par un simple classement."""
    _, H, _ = separer_hierarchie(G)
    return np.sum(H**2) / np.sum(G**2)


def duels_bien_predits(approximation, G):
    """Fraction des duels non nuls dont l'approximation donne le bon vainqueur."""
    decisifs = G != 0
    bons = np.sign(approximation[decisifs]) == np.sign(G[decisifs])
    return np.mean(bons)


def melanger_les_duels(G, graine):
    """Un jeu « au hasard » : mêmes gains, mais redistribués entre les paires."""
    aleatoire = np.random.default_rng(graine)
    lignes, colonnes = np.triu_indices(len(G), 1)  # chaque duel une seule fois
    gains = aleatoire.permutation(G[lignes, colonnes])
    gains = gains * aleatoire.choice([-1, 1], size=len(gains))
    M = np.zeros_like(G)
    M[lignes, colonnes] = gains
    return M - M.T

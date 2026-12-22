"""TP1 : valeurs singulières calculées à la main, rang effectif, plans cycliques."""

import numpy as np


def iteration_orthogonale(M, k, iterations=500, tolerance=1e-13, graine=0):
    """Les k premiers triplets singuliers de M, par puissance itérée sur un bloc.

    C'est la puissance itérée du TP1 appliquée à k vecteurs à la fois ; la
    décomposition QR les empêche de tous s'aligner sur la première direction.
    Renvoie (U, S, Vt, nombre d'itérations).
    """
    aleatoire = np.random.default_rng(graine)
    V, _ = np.linalg.qr(aleatoire.normal(size=(M.shape[1], k)))
    precedentes = np.zeros(k)
    for numero in range(1, iterations + 1):
        V, _ = np.linalg.qr(M.T @ (M @ V))
        S = np.linalg.norm(M @ V, axis=0)
        if np.abs(S - precedentes).max() <= tolerance * S.max():
            break
        precedentes = S
    # Dans le sous-espace trouvé, un petit problème k x k remet les vecteurs en ordre.
    Q, R = np.linalg.qr(M @ V)
    u, S, wt = np.linalg.svd(R)
    return Q @ u, S, wt @ V.T, numero


def tronquer(U, S, Vt, k):
    return (U[:, :k] * S[:k]) @ Vt[:k]


def energie_cumulee(S):
    return np.cumsum(S**2) / np.sum(S**2)


def rang_pour_energie(S, fraction):
    """Plus petit k dont les k premières couches portent la fraction d'énergie voulue."""
    return int(np.argmax(energie_cumulee(S) >= fraction)) + 1


def separer_hierarchie(G):
    """Écrit G = H + C : H[i, j] = force_i - force_j (hiérarchie), C le reste (cycles).

    La force est le gain moyen. H et C sont orthogonales pour Frobenius, donc
    leurs énergies s'additionnent. Renvoie (force, H, C).
    """
    force = G.mean(axis=1)
    H = force[:, None] - force[None, :]
    return force, H, G - H


def part_energie(partie, tout):
    return float(np.sum(partie**2) / np.sum(tout**2))


def duels_bien_predits(approximation, G):
    """Fraction des duels non nuls dont l'approximation donne le bon vainqueur."""
    decisifs = np.triu(G != 0, 1)
    return float(np.mean(np.sign(approximation[decisifs]) == np.sign(G[decisifs])))


def melanger_les_duels(G, graine):
    """Modèle nul : mêmes gains, mais distribués au hasard entre les paires."""
    aleatoire = np.random.default_rng(graine)
    lignes, colonnes = np.triu_indices(len(G), 1)
    signes = aleatoire.choice([-1.0, 1.0], size=lignes.size)
    M = np.zeros_like(G)
    M[lignes, colonnes] = signes * aleatoire.permutation(G[lignes, colonnes])
    return M - M.T

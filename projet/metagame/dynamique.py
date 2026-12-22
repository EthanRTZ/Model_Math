"""TP3 : des joueurs qui apprennent, et le pas au-delà duquel ils n'apprennent plus.

L'état est un vecteur de scores theta ; la population joue p = softmax(theta).
Toutes les fonctions acceptent des flottants ou des duaux.
"""

import numpy as np

from .duaux import decaler, derivee_directionnelle, exp, somme


def softmax(theta):
    poids = exp(decaler(theta))
    return poids / somme(poids)


def pas_naif(G, theta, eta):
    """Chacun augmente ce qui gagne contre la population actuelle."""
    return theta + eta * (G @ softmax(theta))


def pas_anticipe(G, theta, eta):
    """Extragradient : chacun répond à la population telle qu'elle sera au prochain pas."""
    return theta + eta * (G @ softmax(pas_naif(G, theta, eta)))


def suivre(pas, G, theta, eta, iterations):
    """Renvoie la suite des populations p visitées, départ compris."""
    populations = [softmax(theta)]
    for _ in range(iterations):
        theta = pas(G, theta, eta)
        theta = theta - theta.max()  # softmax ignore les constantes ; on évite la dérive
        populations.append(softmax(theta))
    return np.array(populations)


def jacobienne_des_gains(G, p):
    """M = G (diag(p) - p pᵀ) : la dérivée de theta -> G softmax(theta)."""
    return G @ (np.diag(p) - np.outer(p, p))


def pulsations(G, p):
    """Les valeurs propres de M sont ±iω. On les lit comme des valeurs singulières.

    M a le même spectre que R G Rᵀ antisymétrique, où R vérifie Rᵀ R = diag(p) - p pᵀ ;
    ses valeurs singulières sont exactement les ω, chacune en double.
    """
    support = p > 0
    racine = np.sqrt(p[support])
    R = np.diag(racine) - np.outer(racine, p[support])
    return np.linalg.svd(R @ G[np.ix_(support, support)] @ R.T, compute_uv=False)


def facteur_naif(eta, omega):
    """|1 + iηω| : toujours supérieur à 1, donc aucun pas ne convient."""
    return np.sqrt(1 + (eta * omega) ** 2)


def facteur_anticipe(eta, omega):
    """|1 + iηω - η²ω²| : inférieur à 1 si et seulement si ηω < 1."""
    s2 = (eta * omega) ** 2
    return np.sqrt((1 - s2) ** 2 + s2)


def s_eloigne(G, theta, eta, tours=6000):
    """L'apprentissage anticipé finit-il plus agité qu'au départ ?

    Le départ, ce sont les 10 premiers pas et pas davantage : au-dessus du seuil,
    l'agitation sature en quelques centaines de pas, et une référence prise trop
    tard ferait croire que rien ne croît.
    """
    trajet = suivre(pas_anticipe, G, theta, eta, tours)
    agitation = np.abs(np.diff(trajet, axis=0)).sum(axis=1)
    return agitation[-300:].max() > agitation[:10].max()


def mesurer_seuil(G, p, theta, etapes=9):
    """Encadre par dichotomie le pas où l'équilibre p devient instable, sans utiliser
    la prédiction autrement que pour choisir l'intervalle de recherche."""
    prediction = 1 / pulsations(G, p)[0]
    bas, haut = 0.8 * prediction, 1.3 * prediction
    for _ in range(etapes):
        milieu = (bas + haut) / 2
        if s_eloigne(G, theta, milieu):
            haut = milieu
        else:
            bas = milieu
    return bas, haut


def exposant_de_lyapunov(G, theta, eta, transitoire, iterations, graine=0):
    """Vitesse moyenne à laquelle deux populations voisines s'écartent, par pas.

    La dérivée le long de la trajectoire est exacte (duaux), sans écart fini à
    choisir. Positif : chaos. Négatif : retour à l'équilibre. On suit la
    perturbation sur p et non sur theta, dont certaines directions sont neutres.
    """
    for _ in range(transitoire):
        theta = pas_anticipe(G, theta, eta)
        theta = theta - theta.max()

    def suivante(p):
        mi_chemin = p * exp(decaler(eta * (G @ p)))
        mi_chemin = mi_chemin / somme(mi_chemin)
        q = p * exp(decaler(eta * (G @ mi_chemin)))
        return q / somme(q)

    direction = np.random.default_rng(graine).normal(size=len(theta)) * softmax(theta)
    cumul = 0.0
    for _ in range(iterations):
        p = softmax(theta)
        direction = direction - p * direction.sum()  # rester tangent au simplexe
        direction = direction / np.linalg.norm(direction)
        _, direction = derivee_directionnelle(suivante, p, direction)
        cumul += np.log(np.linalg.norm(direction))
        theta = pas_anticipe(G, theta, eta)
        theta = theta - theta.max()
    return cumul / iterations

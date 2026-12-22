"""TP3 : des joueurs qui apprennent, et le pas au-delà duquel ils n'apprennent plus.

Chaque combinaison a un score theta ; la population joue p = softmax(theta).
"""

import numpy as np


def softmax(theta):
    poids = np.exp(theta - theta.max())  # retirer le maximum évite les débordements
    return poids / poids.sum()


def pas_naif(G, theta, eta):
    """Chacun augmente le score de ce qui gagne contre la population actuelle."""
    return theta + eta * (G @ softmax(theta))


def pas_anticipe(G, theta, eta):
    """Extragradient : chacun répond à la population telle qu'elle sera au prochain pas."""
    prevision = pas_naif(G, theta, eta)
    return theta + eta * (G @ softmax(prevision))


def suivre(pas, G, theta, eta, iterations):
    """Renvoie le tableau des populations visitées, départ compris."""
    populations = [softmax(theta)]
    for _ in range(iterations):
        theta = pas(G, theta, eta)
        populations.append(softmax(theta))
    return np.array(populations)


def matrice_linearisee(G, p):
    """M = G (diag(p) - p pᵀ) : près de l'équilibre p, un petit écart e sur theta
    change les gains de M e."""
    return G @ (np.diag(p) - np.outer(p, p))


def pulsation_maximale(G, p):
    """Les valeurs propres de M sont imaginaires pures, ±iω. Renvoie le plus grand ω."""
    valeurs_propres = np.linalg.eigvals(matrice_linearisee(G, p))
    return np.max(np.abs(valeurs_propres.imag))


def facteur_naif(eta, omega):
    """|1 + iηω| : toujours supérieur à 1, donc aucun pas ne convient."""
    return np.sqrt(1 + (eta * omega) ** 2)


def facteur_anticipe(eta, omega):
    """|1 + iηω - η²ω²| : inférieur à 1 si et seulement si ηω < 1."""
    return np.sqrt((1 - (eta * omega) ** 2) ** 2 + (eta * omega) ** 2)


def pres_de_l_equilibre(p, graine=1):
    """Un point de départ légèrement écarté de l'équilibre p."""
    aleatoire = np.random.default_rng(graine)
    return np.log(np.maximum(p, 1e-6)) + 1e-3 * aleatoire.normal(size=len(p))


def s_eloigne(G, theta, eta, tours=6000):
    """L'apprentissage anticipé finit-il plus agité qu'au départ ?

    Le départ, ce sont les 10 premiers pas et pas davantage : au-dessus du seuil,
    l'agitation atteint son maximum en quelques centaines de pas, et une référence
    prise trop tard ferait croire que rien n'augmente.
    """
    trajet = suivre(pas_anticipe, G, theta, eta, tours)
    agitation = np.abs(trajet[1:] - trajet[:-1]).sum(axis=1)
    return agitation[-300:].max() > agitation[:10].max()


def mesurer_seuil(G, theta, bas=1.0, haut=4.0, etapes=10):
    """Encadre par dichotomie le pas où l'apprentissage cesse de converger.

    L'intervalle de départ est fixe : la mesure n'utilise pas la valeur prédite.
    """
    for _ in range(etapes):
        milieu = (bas + haut) / 2
        if s_eloigne(G, theta, milieu):
            haut = milieu
        else:
            bas = milieu
    return bas, haut


def population_suivante(G, p, eta):
    """Un pas anticipé écrit directement sur la population, sans passer par les scores."""
    prevision = p * np.exp(eta * (G @ p))
    prevision = prevision / prevision.sum()
    suivante = p * np.exp(eta * (G @ prevision))
    return suivante / suivante.sum()


def exposant_de_lyapunov(G, p, eta, transitoire=2000, iterations=1500):
    """Vitesse à laquelle deux populations voisines s'écartent, en moyenne par pas.

    Positif : chaos. On suit deux populations distantes de 1e-8 ; après chaque pas
    on note de combien l'écart a grandi, puis on le ramène à 1e-8. On compare des
    populations et non des scores : ajouter 1 à tous les scores ne change rien au
    jeu, cet écart-là ne doit donc pas compter.
    """
    distance = 1e-8
    for _ in range(transitoire):
        p = population_suivante(G, p, eta)

    aleatoire = np.random.default_rng(0)
    ecart = p * aleatoire.normal(size=len(p))
    ecart = ecart - p * ecart.sum()  # le voisin doit rester de somme 1
    total = 0
    for _ in range(iterations):
        voisin = p + ecart * distance / np.linalg.norm(ecart)
        p = population_suivante(G, p, eta)
        ecart = population_suivante(G, voisin, eta) - p
        total += np.log(np.linalg.norm(ecart) / distance)
    return total / iterations

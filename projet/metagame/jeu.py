"""Du tableau des types au jeu à somme nulle entre combinaisons de types."""

import numpy as np


def combinaisons(nombre_de_types):
    """Toutes les identités possibles d'un Pokémon : un type seul, puis deux types."""
    liste = [(i,) for i in range(nombre_de_types)]
    for i in range(nombre_de_types):
        for j in range(i + 1, nombre_de_types):
            liste.append((i, j))
    return liste


def nommer(noms, combinaison):
    return "/".join(noms[i] for i in combinaison)


def matrice_des_degats(efficacite):
    """D[i, j] : meilleur multiplicateur que la combinaison i inflige à la combinaison j."""
    combos = combinaisons(len(efficacite))

    # subi[a, j] : multiplicateur de l'attaque a sur la combinaison j.
    # Pour un double type, les deux multiplicateurs se multiplient.
    subi = np.ones((len(efficacite), len(combos)))
    for j, defenseur in enumerate(combos):
        for t in defenseur:
            subi[:, j] *= efficacite[:, t]

    # L'attaquant choisit la meilleure attaque parmi celles de ses propres types.
    degats = np.zeros((len(combos), len(combos)))
    for i, attaquant in enumerate(combos):
        for t in attaquant:
            degats[i] = np.maximum(degats[i], subi[t])
    return degats


def matrice_de_gain(efficacite, regle="difference"):
    """G[i, j] > 0 si i bat j. G est antisymétrique : ce que i gagne, j le perd.

    « difference » compare les dégâts infligés et reçus ; « log » compare leurs
    ordres de grandeur (une immunité y compte comme un multiplicateur 1/8).
    """
    degats = matrice_des_degats(efficacite)
    if regle == "log":
        degats = np.log2(np.maximum(degats, 1 / 8))
    return degats - degats.T

"""Du tableau des types au jeu à somme nulle entre combinaisons de types."""

from itertools import combinations

import numpy as np


def combinaisons(nombre_de_types):
    """Toutes les identités possibles d'un Pokémon : un type seul, ou deux types."""
    simples = [(i,) for i in range(nombre_de_types)]
    return simples + list(combinations(range(nombre_de_types), 2))


def nommer(noms, combinaison):
    return "/".join(noms[i] for i in combinaison)


def matrice_des_degats(efficacite):
    """D[i, j] : meilleur multiplicateur que la combinaison i inflige à la combinaison j.

    Les faiblesses d'un double type se multiplient ; l'attaquant choisit la
    meilleure attaque parmi celles de ses propres types.
    """
    combos = combinaisons(len(efficacite))
    subi = np.column_stack([efficacite[:, list(c)].prod(axis=1) for c in combos])
    return np.vstack([subi[list(c)].max(axis=0) for c in combos])


def matrice_de_gain(efficacite, regle="difference"):
    """G[i, j] > 0 si i bat j. G est antisymétrique : ce que i gagne, j le perd.

    « difference » compare les dégâts infligés et reçus ; « log » compare leurs
    ordres de grandeur (une immunité y compte comme un multiplicateur 1/8).
    """
    degats = matrice_des_degats(efficacite)
    if regle == "log":
        degats = np.log2(np.maximum(degats, 1 / 8))
    elif regle != "difference":
        raise ValueError(f"règle inconnue : {regle}")
    return degats - degats.T

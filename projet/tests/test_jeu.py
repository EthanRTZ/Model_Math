"""Les données sont-elles justes, et le jeu bien construit ?"""

from pathlib import Path

import numpy as np
import pytest

from metagame.jeu import combinaisons, matrice_de_gain, matrice_des_degats, nommer
from metagame.types import EPOQUES, table_des_types

ANGLAIS = {
    "normal": "Normal", "fighting": "Combat", "flying": "Vol", "poison": "Poison", "ground": "Sol",
    "rock": "Roche", "bug": "Insecte", "ghost": "Spectre", "steel": "Acier", "fire": "Feu",
    "water": "Eau", "grass": "Plante", "electric": "Électrik", "psychic": "Psy", "ice": "Glace",
    "dragon": "Dragon", "dark": "Ténèbres", "fairy": "Fée",
}


def lire_pokeapi():
    """Lit table_pokeapi.txt : blocs[époque][attaquant] = [cibles x2, cibles x1/2, cibles x0]."""
    chemin = Path(__file__).parent / "table_pokeapi.txt"
    blocs = {}
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        if ligne.startswith("["):
            epoque = ligne.strip("[]")
            blocs[epoque] = {}
        elif ligne and not ligne.startswith("#"):
            morceaux = ligne.split("|")
            attaquant = morceaux[0].strip()
            blocs[epoque][attaquant] = [cibles.split() for cibles in morceaux[1:]]
    return blocs


def relations_pokeapi(epoque):
    """Relations de l'époque : celles de gen6+, remplacées par les blocs plus anciens."""
    blocs = lire_pokeapi()
    relations = dict(blocs["gen6+"])
    if epoque in ("gen2-5", "gen1"):
        relations.update(blocs["gen2-5"])
    if epoque == "gen1":
        relations.update(blocs["gen1"])
    return relations


@pytest.mark.parametrize("epoque", EPOQUES)
def test_table_identique_a_pokeapi(epoque):
    noms, E = table_des_types(epoque)
    attendu = np.ones_like(E)
    for attaquant, cibles in relations_pokeapi(epoque).items():
        for multiplicateur, defenseurs in zip((2.0, 0.5, 0.0), cibles):
            for defenseur in defenseurs:
                a, d = ANGLAIS[attaquant], ANGLAIS[defenseur]
                if a in noms and d in noms:
                    attendu[noms.index(a), noms.index(d)] = multiplicateur
    assert np.array_equal(E, attendu)


@pytest.mark.parametrize("epoque, types, combos", [("gen1", 15, 120), ("gen2-5", 17, 153), ("gen6+", 18, 171)])
def test_nombre_de_combinaisons(epoque, types, combos):
    noms, E = table_des_types(epoque)
    assert len(noms) == types
    assert len(combinaisons(types)) == combos


def test_duels_connus():
    noms, E = table_des_types()
    combos = [nommer(noms, c) for c in combinaisons(len(noms))]
    D = matrice_des_degats(E)
    # Glace sur Sol/Vol : 2 x 2 ; Sol sur Eau/Vol : immunité ; Eau/Sol n'a que Plante pour faiblesse.
    assert D[combos.index("Glace"), combos.index("Sol/Vol")] == 4
    assert D[combos.index("Sol"), combos.index("Eau/Vol")] == 0
    faiblesses = [noms[i] for i in range(18) if D[i, combos.index("Eau/Sol")] > 1]
    assert faiblesses == ["Plante"]


def test_types_simples_sous_jeu_de_la_table():
    # L'étude 7 lit le jeu sans doubles types dans le coin de G : il doit valoir E - Eᵀ.
    noms, E = table_des_types()
    assert np.array_equal(matrice_de_gain(E)[:18, :18], E - E.T)


@pytest.mark.parametrize("regle", ["difference", "log"])
def test_gain_antisymetrique(regle):
    G = matrice_de_gain(table_des_types()[1], regle)
    assert np.array_equal(G, -G.T)

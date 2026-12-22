"""Tables d'efficacité des types Pokémon, pour les trois époques du jeu.

La table a changé deux fois : en génération 2 (ajout d'Acier et Ténèbres,
corrections sur Spectre, Insecte, Poison et Glace) et en génération 6 (ajout de
Fée, Acier perd deux résistances). On décrit la table actuelle, puis les écarts.
"""

import numpy as np

EPOQUES = ("gen1", "gen2-5", "gen6+")

# attaquant : (défenseurs x2, défenseurs x1/2, défenseurs x0)
_ACTUELLE = {
    "Normal": ("", "Roche Acier", "Spectre"),
    "Feu": ("Plante Glace Insecte Acier", "Feu Eau Roche Dragon", ""),
    "Eau": ("Feu Sol Roche", "Eau Plante Dragon", ""),
    "Plante": ("Eau Sol Roche", "Feu Plante Poison Vol Insecte Dragon Acier", ""),
    "Électrik": ("Eau Vol", "Plante Électrik Dragon", "Sol"),
    "Glace": ("Plante Sol Vol Dragon", "Feu Eau Glace Acier", ""),
    "Combat": ("Normal Glace Roche Ténèbres Acier", "Poison Vol Psy Insecte Fée", "Spectre"),
    "Poison": ("Plante Fée", "Poison Sol Roche Spectre", "Acier"),
    "Sol": ("Feu Électrik Poison Roche Acier", "Plante Insecte", "Vol"),
    "Vol": ("Plante Combat Insecte", "Électrik Roche Acier", ""),
    "Psy": ("Combat Poison", "Psy Acier", "Ténèbres"),
    "Insecte": ("Plante Psy Ténèbres", "Feu Combat Poison Vol Spectre Acier Fée", ""),
    "Roche": ("Feu Glace Vol Insecte", "Combat Sol Acier", ""),
    "Spectre": ("Psy Spectre", "Ténèbres", "Normal"),
    "Dragon": ("Dragon", "Acier", "Fée"),
    "Ténèbres": ("Psy Spectre", "Combat Ténèbres Fée", ""),
    "Acier": ("Glace Roche Fée", "Feu Eau Électrik Acier", ""),
    "Fée": ("Combat Dragon Ténèbres", "Feu Poison Acier", ""),
}

# époque : (types absents, corrections {(attaquant, défenseur): multiplicateur})
_ECARTS = {
    "gen6+": ((), {}),
    "gen2-5": (("Fée",), {("Spectre", "Acier"): 0.5, ("Ténèbres", "Acier"): 0.5}),
    "gen1": (
        ("Fée", "Acier", "Ténèbres"),
        {
            ("Spectre", "Psy"): 0.0,
            ("Insecte", "Poison"): 2.0,
            ("Poison", "Insecte"): 2.0,
            ("Glace", "Feu"): 1.0,
        },
    ),
}


def table_des_types(epoque="gen6+"):
    """Renvoie (noms, E) où E[a, d] multiplie les dégâts de l'attaque a sur le défenseur d."""
    absents, corrections = _ECARTS[epoque]
    noms = [nom for nom in _ACTUELLE if nom not in absents]
    rang = {nom: i for i, nom in enumerate(noms)}
    efficacite = np.ones((len(noms), len(noms)))
    for attaquant in noms:
        for multiplicateur, cibles in zip((2.0, 0.5, 0.0), _ACTUELLE[attaquant]):
            for defenseur in cibles.split():
                if defenseur in rang:
                    efficacite[rang[attaquant], rang[defenseur]] = multiplicateur
    for (attaquant, defenseur), multiplicateur in corrections.items():
        efficacite[rang[attaquant], rang[defenseur]] = multiplicateur
    return noms, efficacite

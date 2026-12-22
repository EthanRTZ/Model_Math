"""Ce que partagent les études : chemins, chargement du jeu, style des figures."""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metagame.jeu import combinaisons, matrice_de_gain, nommer
from metagame.types import table_des_types

sys.stdout.reconfigure(encoding="utf-8")

BLEU, ORANGE, VERT, GRIS = "#257de0", "#f47230", "#00b894", "#9c9c9c"
FIGURES = RACINE / "figures"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "text.color": "#191919",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 110,
})


def charger(epoque="gen6+", regle="difference"):
    """(noms des combinaisons, matrice de gain) pour une époque."""
    types, efficacite = table_des_types(epoque)
    noms = [nommer(types, c) for c in combinaisons(len(types))]
    return noms, matrice_de_gain(efficacite, regle)


def types_joues(noms, p):
    """Les types portés par au moins une combinaison jouée."""
    joues = set()
    for nom, part in zip(noms, p):
        if part > 0:
            joues.update(nom.split("/"))
    return joues


def titre(texte):
    print(f"\n=== {texte} ===")


def enregistrer(figure, nom):
    FIGURES.mkdir(exist_ok=True)
    figure.tight_layout()
    figure.savefig(FIGURES / nom)
    plt.close(figure)
    print(f"[figure {nom}]")

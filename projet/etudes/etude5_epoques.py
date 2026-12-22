"""Étude 5. Les changements de table ont-ils rendu le jeu plus varié ? Et lequel ferait mieux ?"""

import numpy as np
from commun import BLEU, GRIS, charger, enregistrer, plt, titre

from metagame.equilibre import equilibre_exact, equilibre_le_plus_varie, est_unique
from metagame.jeu import matrice_de_gain
from metagame.marche import perplexite
from metagame.spectre import part_energie, separer_hierarchie
from metagame.types import EPOQUES, table_des_types


def variete(efficacite, regle="difference"):
    """Nombre effectif de combinaisons jouées à l'équilibre (perplexité)."""
    return perplexite(equilibre_le_plus_varie(matrice_de_gain(efficacite, regle)))


titre("Trois époques, deux façons de compter un duel")
print("époque   règle       | combinaisons | hiérarchie | variété | variété/nombre | équilibre unique")
for regle in ("difference", "log"):
    for epoque in EPOQUES:
        _, G = charger(epoque, regle)
        v = perplexite(equilibre_le_plus_varie(G))
        print(f"{epoque:8s} {regle:11s} | {len(G):12d} | {part_energie(separer_hierarchie(G)[1], G):10.1%} |"
              f" {v:7.2f} | {v / len(G):14.1%} | {est_unique(G, equilibre_exact(G))}")

titre("Génération 6 : la Fée, ou l'affaiblissement de l'Acier ?")
types, E = table_des_types("gen6+")
acier = types.index("Acier")
ancienne = E.copy()
ancienne[[types.index("Spectre"), types.index("Ténèbres")], acier] = 0.5
sans_fee = [i for i, t in enumerate(types) if t != "Fée"]
scenarios = {
    "avant (gen 2-5)": ancienne[np.ix_(sans_fee, sans_fee)],
    "Acier affaibli seul": E[np.ix_(sans_fee, sans_fee)],
    "Fée seule": ancienne,
    "les deux (gen 6+)": E,
}
resultats = {}
for regle in ("difference", "log"):
    resultats[regle] = {nom: variete(table, regle) for nom, table in scenarios.items()}
    print(f"{regle:11s} :", ", ".join(f"{nom} {v:.2f}" for nom, v in resultats[regle].items()))

titre("Changer une seule case de la table actuelle")
actuelle = variete(E)
essais = []
for a in range(len(E)):
    for d in range(len(E)):
        for valeur in (0.0, 0.5, 1.0, 2.0):
            if valeur != E[a, d]:
                table = E.copy()
                table[a, d] = valeur
                essais.append((variete(table), a, d, valeur))
essais.sort(reverse=True)
scores = np.array([e[0] for e in essais])
print(f"{len(essais)} modifications essayées, variété actuelle {actuelle:.2f}")
print(f"{np.mean(scores > actuelle + 1e-6):.0%} l'augmentent, {np.mean(scores < actuelle - 1e-6):.0%} la réduisent")

for nom, liste in (("meilleures", essais[:6]), ("pires", essais[-3:])):
    print(f"{nom} :")
    for v, a, d, valeur in liste:
        table = E.copy()
        table[a, d] = valeur
        print(f"  {types[a]} -> {types[d]} : x{E[a, d]:g} devient x{valeur:g}   variété {v:.2f}"
              f"   (règle log : {variete(table, 'log'):.2f} contre {resultats['log']['les deux (gen 6+)']:.2f})")

figure, (gauche, droite) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=(1, 1.2))
_, E1 = table_des_types("gen1")
barres = {"gen 1": variete(E1), "gen 2-5": resultats["difference"]["avant (gen 2-5)"], "gen 6+": actuelle}
gauche.bar(barres.keys(), barres.values(), color=BLEU, width=0.55)
for i, v in enumerate(barres.values()):
    gauche.text(i, v + 0.2, f"{v:.1f}", ha="center")
gauche.grid(axis="x", visible=False)
gauche.set(ylabel="combinaisons effectivement jouées", title="La variété augmente à chaque refonte")
droite.hist(scores, bins=40, color=GRIS)
droite.axvline(actuelle, color="#191919", ls="--", lw=1)
droite.text(actuelle + 0.1, droite.get_ylim()[1] * 0.95, "table actuelle")
droite.set(xlabel="variété après modification", ylabel="nombre de modifications",
           title=f"Les {len(essais)} modifications d'une seule case")
enregistrer(figure, "5_epoques.png")

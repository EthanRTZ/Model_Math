"""Étude 5. Les changements de table ont-ils rendu le jeu plus varié ? Et lequel ferait mieux ?"""

import numpy as np
from commun import BLEU, GRIS, charger, enregistrer, plt, titre

from metagame.equilibre import equilibre_exact, est_unique
from metagame.jeu import matrice_de_gain
from metagame.marche import perplexite
from metagame.spectre import part_hierarchie
from metagame.types import EPOQUES, table_des_types


def variete(efficacite, regle="difference"):
    """Nombre effectif de combinaisons jouées à l'équilibre (perplexité).

    S'il existe plusieurs équilibres, la variété n'est pas définie : on renvoie nan.
    """
    G = matrice_de_gain(efficacite, regle)
    p = equilibre_exact(G)
    return perplexite(p) if est_unique(G, p) else np.nan


titre("Trois époques, deux façons de compter un duel")
for regle in ("difference", "log"):
    for epoque in EPOQUES:
        noms, G = charger(epoque, regle)
        p = equilibre_exact(G)
        print(f"{epoque:8s} {regle:11s} : {len(G)} combinaisons, hiérarchie {part_hierarchie(G):.1%}")
        if est_unique(G, p):
            print(f"    équilibre unique, variété {perplexite(p):.2f}")
        else:
            # Une combinaison que rien ne bat forme un équilibre à elle seule.
            imbattables = [noms[i] for i in range(len(G)) if G[i].min() >= 0]
            print(f"    plusieurs équilibres ; combinaisons que rien ne bat : {imbattables}")

titre("Génération 6 : la Fée, ou l'affaiblissement de l'Acier ?")
types, E = table_des_types("gen6+")
acier = types.index("Acier")
ancienne = E.copy()
ancienne[types.index("Spectre"), acier] = 0.5
ancienne[types.index("Ténèbres"), acier] = 0.5
fee = types.index("Fée")  # la dernière ligne et la dernière colonne de la table
scenarios = {
    "avant (gen 2-5)": ancienne[:fee, :fee],
    "Acier affaibli seul": E[:fee, :fee],
    "Fée seule": ancienne,
    "les deux (gen 6+)": E,
}
resultats = {}
for regle in ("difference", "log"):
    for nom, table in scenarios.items():
        resultats[regle, nom] = variete(table, regle)
        print(f"{regle:11s} {nom:20s} variété {resultats[regle, nom]:.2f}")

titre("Changer une seule case de la table actuelle")


def modifier(attaquant, defenseur, valeur):
    table = E.copy()
    table[attaquant, defenseur] = valeur
    return table


actuelle = variete(E)
essais = []
ecartees = 0  # modifications qui créent plusieurs équilibres
for a in range(len(E)):
    for d in range(len(E)):
        for valeur in (0.0, 0.5, 1.0, 2.0):
            if valeur != E[a, d]:
                nouvelle = variete(modifier(a, d, valeur))
                if np.isnan(nouvelle):
                    ecartees += 1
                else:
                    essais.append((nouvelle, a, d, valeur))
essais.sort(reverse=True)  # trie selon la variété, premier élément de chaque essai
scores = np.array([essai[0] for essai in essais])
print(f"{len(essais) + ecartees} modifications essayées, dont {ecartees} écartées (plusieurs équilibres), variété actuelle {actuelle:.2f}")
print(f"{np.mean(scores > actuelle + 1e-6):.0%} l'augmentent, {np.mean(scores < actuelle - 1e-6):.0%} la réduisent")

for nom, liste in (("meilleures", essais[:6]), ("pires", essais[-3:])):
    print(f"{nom} (nan : plusieurs équilibres) :")
    for v, a, d, valeur in liste:
        autre_regle = variete(modifier(a, d, valeur), "log")
        print(f"  {types[a]} -> {types[d]} : x{E[a, d]:g} devient x{valeur:g}   variété {v:.2f}"
              f"   (règle log : {autre_regle:.2f} contre {resultats['log', 'les deux (gen 6+)']:.2f})")

figure, (gauche, droite) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=(1, 1.2))
hauteurs = [1, resultats["difference", "avant (gen 2-5)"], actuelle]
gauche.bar(["gen 1", "gen 2-5", "gen 6+"], hauteurs, color=[GRIS, BLEU, BLEU], width=0.55)
gauche.text(0, hauteurs[0] + 0.2, "1 suffit\n(Eau/Dragon)", ha="center")
gauche.text(1, hauteurs[1] + 0.2, f"{hauteurs[1]:.1f}", ha="center")
gauche.text(2, hauteurs[2] + 0.2, f"{hauteurs[2]:.1f}", ha="center")
gauche.grid(axis="x", visible=False)
gauche.set(ylabel="combinaisons effectivement jouées", title="Un meilleur choix a existé, en génération 1")
droite.hist(scores, bins=40, color=GRIS)
droite.axvline(actuelle, color="#191919", ls="--", lw=1)
droite.text(actuelle + 0.1, droite.get_ylim()[1] * 0.95, "table actuelle")
droite.set(xlabel="variété après modification", ylabel="nombre de modifications",
           title="Changer une seule case de la table")
enregistrer(figure, "5_epoques.png")

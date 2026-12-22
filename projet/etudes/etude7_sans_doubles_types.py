"""Étude 7. Et si les doubles types n'existaient pas ?"""

import numpy as np
from commun import BLEU, GRIS, charger, enregistrer, plt, titre

from metagame.dynamique import mesurer_seuil, pres_de_l_equilibre, pulsation_maximale
from metagame.equilibre import equilibre_exact, est_unique
from metagame.marche import perplexite
from metagame.spectre import melanger_les_duels, part_hierarchie


def types_simples(noms, G):
    """Le même jeu, restreint aux combinaisons d'un seul type : elles sont rangées en premier."""
    nombre = len([nom for nom in noms if "/" not in nom])
    return noms[:nombre], G[:nombre, :nombre]


def presence(noms, p, types):
    """Répartition des types portés. Un double type compte pour moitié dans chacun,
    pour que le total fasse 100 % dans les deux jeux et qu'ils soient comparables."""
    parts = np.zeros(len(types))
    for nom, part in zip(noms, p):
        portes = nom.split("/")
        for t in portes:
            parts[types.index(t)] += part / len(portes)
    return parts


def comparer(nom_du_jeu, G):
    p = equilibre_exact(G)
    hasard = np.mean([part_hierarchie(melanger_les_duels(G, graine)) for graine in range(100)])
    print(f"{nom_du_jeu:29s} | {len(G):5d} | {part_hierarchie(G):10.1%} | {hasard:9.1%} |"
          f" {np.sum(p > 0):5d} | {perplexite(p):7.1f} | {perplexite(p) / len(G):13.0%} | {est_unique(G, p)}")


titre("Les deux jeux côte à côte")
print("jeu                           | choix | hiérarchie | au hasard | joués | variété | variété/choix | unique")
for regle in ("difference", "log"):
    noms, G = charger("gen6+", regle)
    _, G_simple = types_simples(noms, G)
    comparer(f"avec doubles types {regle}", G)
    comparer(f"types simples      {regle}", G_simple)

noms, G = charger()
types, G_simple = types_simples(noms, G)
p_double = equilibre_exact(G)
p_simple = equilibre_exact(G_simple)

titre("Qui joue quoi, sans doubles types")
for i in np.argsort(-p_simple):
    if p_simple[i] > 0:
        print(f"  {types[i]:9s} {p_simple[i]:6.1%}")

titre("Pourquoi certains types disparaissent")
gains = G_simple @ p_simple
for i in np.flatnonzero(p_simple == 0):
    apports = G_simple[i] * p_simple
    pires = [f"{types[j]} ({apports[j]:+.3f})" for j in np.argsort(apports)[:3]]
    print(f"  {types[i]:9s} perd {-gains[i]:.3f} par duel contre l'équilibre, surtout à cause de {', '.join(pires)}")

# Avec la règle log, l'équilibre n'est pas unique. Mais un type qui perd strictement
# contre l'un des équilibres n'est joué dans aucun autre.
noms_log, G_log = charger("gen6+", "log")
_, G_log = types_simples(noms_log, G_log)
gains_log = G_log @ equilibre_exact(G_log)
print("règle log, exclus de tous les équilibres :", [types[i] for i in range(18) if gains_log[i] < -1e-9])

titre("Répartition des types portés")
avec = presence(noms, p_double, types)
for i in np.argsort(-(p_simple - avec)):
    print(f"  {types[i]:9s} avec doubles types {avec[i]:6.1%} | sans {p_simple[i]:6.1%}")

titre("Le seuil de pas reste-t-il prévisible ?")
bas, haut = mesurer_seuil(G_simple, pres_de_l_equilibre(p_simple))
print(f"prédit {1 / pulsation_maximale(G_simple, p_simple):.4f} | mesuré entre {bas:.4f} et {haut:.4f}")

ordre = np.argsort(p_simple + 1e-3 * avec)
lignes = np.arange(len(types))
figure, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(lignes + 0.2, 100 * p_simple[ordre], height=0.36, color=BLEU, label="sans doubles types")
ax.barh(lignes - 0.2, 100 * avec[ordre], height=0.36, color=GRIS, label="avec doubles types (moitié pour chacun)")
ax.set_yticks(lignes, [types[i] for i in ordre])
ax.grid(axis="y", visible=False)
ax.set(xlabel="part des types portés à l'équilibre (%)",
       title="Sans doubles types, cinq types disparaissent")
ax.legend(loc="lower right")
enregistrer(figure, "7_sans_doubles_types.png")

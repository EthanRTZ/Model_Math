"""Étude 7. Et si les doubles types n'existaient pas ?"""

import numpy as np
from commun import BLEU, GRIS, charger, enregistrer, plt, titre

from metagame.dynamique import mesurer_seuil, pulsations
from metagame.equilibre import equilibre_exact, est_unique
from metagame.marche import perplexite
from metagame.spectre import melanger_les_duels, part_energie, separer_hierarchie


def types_simples(noms, G):
    """Le même jeu, restreint aux combinaisons d'un seul type."""
    simples = [i for i, nom in enumerate(noms) if "/" not in nom]
    return [noms[i] for i in simples], G[np.ix_(simples, simples)]


def presence(noms, p, types):
    """Répartition des types portés. Un double type compte pour moitié dans chacun,
    pour que le total fasse 100 % dans les deux jeux et qu'ils soient comparables."""
    parts = np.zeros(len(types))
    for nom, part in zip(noms, p):
        portes = nom.split("/")
        for t in portes:
            parts[types.index(t)] += part / len(portes)
    return parts


def part_hierarchie(G):
    return part_energie(separer_hierarchie(G)[1], G)


def exclus_de_tout_equilibre(G, p, tolerance=1e-9):
    """Un choix strictement perdant contre un équilibre n'est joué dans aucun autre."""
    return np.flatnonzero(G @ p < -tolerance)


titre("Les deux jeux côte à côte")
print("jeu                           | choix | hiérarchie | au hasard | joués | variété | variété/choix | unique")
for regle in ("difference", "log"):
    noms, G = charger("gen6+", regle)
    for nom_du_jeu, (n_, G_) in {"avec doubles types": (noms, G), "types simples": types_simples(noms, G)}.items():
        p = equilibre_exact(G_)
        hasard = np.mean([part_hierarchie(melanger_les_duels(G_, graine)) for graine in range(100)])
        print(f"{nom_du_jeu:18s} {regle:10s} | {len(G_):5d} | {part_hierarchie(G_):10.1%} | {hasard:9.1%} |"
              f" {np.sum(p > 0):5d} | {perplexite(p):7.1f} | {perplexite(p) / len(G_):13.0%} | {est_unique(G_, p)}")

noms, G = charger()
types, G_simple = types_simples(noms, G)
p_double, p_simple = equilibre_exact(G), equilibre_exact(G_simple)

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
_, G_log = types_simples(*charger("gen6+", "log"))
exclus = exclus_de_tout_equilibre(G_log, equilibre_exact(G_log))
print("règle log, exclus de tous les équilibres :", ", ".join(types[i] for i in exclus))

titre("Répartition des types portés")
avec = presence(noms, p_double, types)
for i in np.argsort(-(p_simple - avec)):
    print(f"  {types[i]:9s} avec doubles types {avec[i]:6.1%} | sans {p_simple[i]:6.1%}")

titre("Le seuil de pas reste-t-il prévisible ?")
depart = np.log(np.where(p_simple > 0, p_simple, 1e-6)) + 1e-3 * np.random.default_rng(4).normal(size=len(types))
bas, haut = mesurer_seuil(G_simple, p_simple, depart)
print(f"prédit {1 / pulsations(G_simple, p_simple)[0]:.4f} | mesuré entre {bas:.4f} et {haut:.4f}")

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

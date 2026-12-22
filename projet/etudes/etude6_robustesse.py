"""Étude 6. Les conclusions survivent-elles à une autre règle de gain et à une autre époque ?"""

import numpy as np
from commun import charger, titre

from metagame.dynamique import mesurer_seuil, pulsations
from metagame.equilibre import equilibre_exact, est_unique, exploitabilite
from metagame.marche import matrice_de_transition, pagerank
from metagame.spectre import duels_bien_predits, separer_hierarchie, tronquer

titre("Hiérarchie, imitation et équilibre")
print("jeu                 | vainqueur prédit par la force | par 1 plan | exploitabilité de l'imitation | types absents de l'équilibre")
jeux = [(epoque, regle) for epoque in ("gen2-5", "gen6+") for regle in ("difference", "log")]
for epoque, regle in jeux:
    noms, G = charger(epoque, regle)
    p = equilibre_exact(G)
    _, H, _ = separer_hierarchie(G)
    joues = {t for i in np.flatnonzero(p) for t in noms[i].split("/")}
    absents = [t for t in noms if "/" not in t and t not in joues]
    imitation = exploitabilite(G, pagerank(matrice_de_transition(G))[0])
    print(f"{epoque:8s} {regle:10s} | {duels_bien_predits(H, G):29.0%} | "
          f"{duels_bien_predits(tronquer(*np.linalg.svd(G), 2), G):10.0%} | {imitation:29.2f} | {', '.join(absents) or 'aucun'}")

titre("Seuil de pas : prédit par 1/ω1, mesuré par dichotomie")
for epoque, regle in jeux:
    noms, G = charger(epoque, regle)
    p = equilibre_exact(G)
    depart = np.log(np.where(p > 0, p, 1e-6)) + 1e-3 * np.random.default_rng(3).normal(size=len(G))
    bas, haut = mesurer_seuil(G, p, depart)
    print(f"{epoque:8s} {regle:10s} | unique : {est_unique(G, p)} | prédit {1 / pulsations(G, p)[0]:.4f}"
          f" | mesuré entre {bas:.4f} et {haut:.4f}")

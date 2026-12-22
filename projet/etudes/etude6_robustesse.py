"""Étude 6. Les conclusions survivent-elles à une autre règle de gain et à une autre époque ?"""

import numpy as np
from commun import charger, titre, types_joues

from metagame.dynamique import mesurer_seuil, pres_de_l_equilibre, pulsation_maximale
from metagame.equilibre import equilibre_exact, est_unique, exploitabilite
from metagame.marche import matrice_de_transition, pagerank
from metagame.spectre import duels_bien_predits, separer_hierarchie, tronquer

for epoque in ("gen2-5", "gen6+"):
    for regle in ("difference", "log"):
        titre(f"{epoque}, règle {regle}")
        noms, G = charger(epoque, regle)
        p = equilibre_exact(G)

        _, H, _ = separer_hierarchie(G)
        U, S, Vt = np.linalg.svd(G)
        print(f"vainqueur bien prédit : par la force {duels_bien_predits(H, G):.0%},"
              f" par un seul plan cyclique {duels_bien_predits(tronquer(U, S, Vt, 2), G):.0%}")

        imitation, _ = pagerank(matrice_de_transition(G))
        print(f"exploitabilité de la population qui imite : {exploitabilite(G, imitation):.2f}")

        joues = types_joues(noms, p)
        absents = [nom for nom in noms if "/" not in nom and nom not in joues]
        print(f"équilibre unique : {est_unique(G, p)}, types absents : {absents}")

        bas, haut = mesurer_seuil(G, pres_de_l_equilibre(p, graine=3))
        print(f"seuil de pas : prédit {1 / pulsation_maximale(G, p):.4f}, mesuré entre {bas:.4f} et {haut:.4f}")

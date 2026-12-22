"""Étude 2 (TP2). Que joue une population où chacun copie ce qui l'a battu ?"""

import networkx as nx
import numpy as np
from commun import BLEU, ORANGE, VERT, charger, enregistrer, plt, titre
from scipy.stats import spearmanr

from metagame.equilibre import equilibre_exact, exploitabilite
from metagame.marche import (
    deuxieme_valeur_propre, matrice_de_transition, pagerank, perplexite, simuler_un_joueur,
)

noms, G = charger()
n = len(G)
d = 0.85
P = matrice_de_transition(G)
rangs, _ = pagerank(P, d)

titre("Trois calculs indépendants de la même distribution")
graphe = nx.from_numpy_array(P, create_using=nx.DiGraph)
reference = nx.pagerank(graphe, alpha=d, tol=1e-13, max_iter=1000)
print("lignes stochastiques :", np.allclose(P.sum(axis=1), 1))
print(f"écart maximal avec networkx : {max(abs(reference[i] - rangs[i]) for i in range(n)):.1e}")
tours = 200_000
frequences = simuler_un_joueur(P, d, tours)
bruit = np.sqrt(np.mean(rangs * (1 - rangs)) / tours)
print(f"un joueur suivi pendant {tours} tours : écart type {np.std(frequences - rangs):.1e},"
      f" bruit d'échantillonnage attendu {bruit:.1e}")

titre("Le classement")
print("les plus jouées :", ", ".join(f"{noms[i]} {rangs[i]:.2%}" for i in np.argsort(-rangs)[:6]))
print(f"une population uniforme donnerait {1 / n:.2%} à chacune")
force = G.mean(axis=1)
print(f"corrélation de rang avec le gain moyen : {spearmanr(rangs, force).statistic:.2f}")

titre("Température : copier n'importe quel vainqueur, ou seulement le pire ennemi")
couleurs = {1.0: BLEU, 0.1: VERT, 0.01: ORANGE}  # les températures tracées
print("  T   | |λ2|  | prédit d|λ2| | mesuré | perplexité | exploitabilité | favorite")
figure, ax = plt.subplots(figsize=(8, 4.2))
for T in (3.0, 1.0, 0.3, 0.1, 0.03, 0.01):
    P_T = matrice_de_transition(G, T)
    r, ecarts = pagerank(P_T, d)
    lambda2 = deuxieme_valeur_propre(P_T)
    # Vitesse mesurée : décroissance moyenne par tour sur la seconde moitié du calcul.
    fin = len(ecarts) - 1
    milieu = fin // 2
    mesure = (ecarts[fin] / ecarts[milieu]) ** (1 / (fin - milieu))
    print(f"{T:5.2f} | {lambda2:.3f} | {d * lambda2:.3f}        | {mesure:.3f}  | {perplexite(r):6.1f}     |"
          f" {exploitabilite(G, r):.3f}          | {noms[np.argmax(r)]} {r.max():.1%}")
    if T in couleurs:
        numeros = np.arange(len(ecarts))
        prediction = ecarts[milieu] * (d * lambda2) ** (numeros - float(milieu))
        ax.semilogy(numeros + 1, ecarts, color=couleurs[T], label=f"T = {T:g}")
        ax.semilogy(numeros + 1, prediction, "--", color=couleurs[T], lw=1)
print(f"équilibre de Nash, pour comparaison : perplexité {perplexite(equilibre_exact(G)):.1f}, exploitabilité 0")
ax.set(xlabel="tour", ylabel="changement de la population", ylim=(1e-13, 2),
       title="Plus on copie son seul pire ennemi, plus la population met de temps à se poser\n"
             "(pointillés : pente prédite par la 2e valeur propre)")
ax.legend()
enregistrer(figure, "2_convergence.png")

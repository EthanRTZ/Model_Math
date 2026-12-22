"""Étude 3 (TP3). Atteindre l'équilibre : référence, duaux, et l'échec du softmax."""

import time

import numpy as np
from commun import BLEU, charger, enregistrer, plt, titre
from scipy.optimize import minimize

from metagame.duaux import gradient
from metagame.dynamique import pas_anticipe, pas_naif, pulsations, softmax, suivre
from metagame.equilibre import (
    equilibre_exact, est_unique, exploitabilite, perte, perte_carree,
)

noms, G = charger()
n = len(G)
p = equilibre_exact(G)

titre("L'équilibre exact (programmation linéaire)")
print(f"exploitabilité {exploitabilite(G, p):.1e}, unique : {est_unique(G, p)}, {np.sum(p > 0)} combinaisons jouées sur {n}")
for i in np.argsort(-p)[: np.sum(p > 0)]:
    print(f"  {noms[i]:18s} {p[i]:6.1%}   gain moyen {G[i].mean():+.2f}")
absents = [t for t in noms[:18] if not any(p[i] > 0 and t in noms[i].split("/") for i in range(n))]
print("types absents de l'équilibre :", absents)

titre("Gradient par nombres duaux : contrôle et coût")
theta = np.random.default_rng(0).normal(size=n)
fonction = perte(G)
_, automatique = gradient(fonction, theta)
q = softmax(theta)
gains = np.maximum(G @ q, 0)
a_la_main = (np.diag(q) - np.outer(q, q)) @ (G.T @ gains)
print(f"écart relatif au gradient dérivé à la main : {np.linalg.norm(automatique - a_la_main) / np.linalg.norm(a_la_main):.1e}")
pas = 1e-6
finies = np.array([(fonction(theta + pas * e) - fonction(theta - pas * e)) / (2 * pas) for e in np.eye(n)])
print(f"écart relatif des différences finies centrées : {np.linalg.norm(finies - a_la_main) / np.linalg.norm(a_la_main):.1e}")


def duree(calcul, repetitions=30):
    mesures = []
    for _ in range(repetitions):
        debut = time.perf_counter()
        calcul()
        mesures.append(time.perf_counter() - debut)
    return min(mesures)


rapport = duree(lambda: gradient(fonction, theta)) / duree(lambda: fonction(theta))
print(f"un gradient dual coûte {rapport:.0f} évaluations simples (pour {n} variables)")

titre("Quatre chemins vers l'équilibre")
print(f"{'méthode':44s} {'appels':>7s} {'exploitabilité':>15s} {'distance à p*':>14s}")


def ligne(nom, appels, population):
    print(f"{nom:44s} {appels:7d} {exploitabilite(G, population):15.1e} {np.abs(population - p).sum():14.1e}")


def descendre(fonction_perte, theta):
    options = {"maxiter": 3000, "maxfun": 3000, "ftol": 1e-25, "gtol": 1e-14}
    return minimize(lambda t: gradient(fonction_perte, t), theta, jac=True, method="L-BFGS-B", options=options)


for graine in (1, 2, 3):
    depart = 0.1 * np.random.default_rng(graine).normal(size=n)
    resultat = descendre(perte(G), depart)
    ligne(f"L-BFGS + duaux, softmax(theta), départ {graine}", resultat.nfev, softmax(resultat.x))
    resultat = descendre(perte_carree(G), 1 + depart)
    ligne(f"L-BFGS + duaux, theta²/somme, départ {graine}", resultat.nfev, resultat.x**2 / np.sum(resultat.x**2))
eta = 0.7 / pulsations(G, p)[0]
naive = suivre(pas_naif, G, depart, 0.05, 20_000)
ligne("apprentissage naïf, dernière population", 20_000, naive[-1])
ligne("apprentissage naïf, moyenne dans le temps", 20_000, naive.mean(axis=0))
ligne("apprentissage anticipé, dernière population", 40_000, suivre(pas_anticipe, G, depart, eta, 20_000)[-1])

joues = np.argsort(p)[-np.sum(p > 0):]
figure, ax = plt.subplots(figsize=(8, 5.4))
ax.barh([noms[i] for i in joues], 100 * p[joues], color=BLEU, height=0.65)
for rang, i in enumerate(joues):
    ax.text(100 * p[i] + 0.15, rang, f"{100 * p[i]:.1f}", va="center", fontsize=8)
ax.grid(axis="y", visible=False)
ax.set(xlabel="part de la population à l'équilibre (%)", title="Aucun meilleur type : l'équilibre mélange 19 combinaisons")
enregistrer(figure, "3_equilibre.png")

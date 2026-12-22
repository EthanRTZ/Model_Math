"""Étude 3 (TP3). Atteindre l'équilibre : référence, duaux, et l'échec du softmax."""

import numpy as np
from commun import BLEU, charger, enregistrer, plt, titre, types_joues
from scipy.optimize import minimize

from metagame.duaux import evaluer, gradient
from metagame.dynamique import pas_anticipe, pas_naif, pulsation_maximale, softmax, suivre
from metagame.equilibre import (
    equilibre_exact, est_unique, exploitabilite, perte_carree, perte_softmax,
)

noms, G = charger()
n = len(G)
p = equilibre_exact(G)
nombre_joue = np.sum(p > 0)

titre("L'équilibre exact (programmation linéaire)")
print(f"exploitabilité {exploitabilite(G, p):.1e}, unique : {est_unique(G, p)}, {nombre_joue} combinaisons jouées sur {n}")
for i in np.argsort(-p)[:nombre_joue]:
    print(f"  {noms[i]:18s} {p[i]:6.1%}   gain moyen {G[i].mean():+.2f}")
print("types absents de l'équilibre :", [t for t in noms[:18] if t not in types_joues(noms, p)])

titre("Contrôle du gradient calculé par nombres duaux")
theta = np.random.default_rng(0).normal(size=n)
_, automatique = gradient(theta, perte_softmax, G)

q = softmax(theta)
gains = np.maximum(G @ q, 0)
a_la_main = (np.diag(q) - np.outer(q, q)) @ (G.T @ gains)

h = 1e-6
finies = np.zeros(n)
for i in range(n):
    decalage = np.zeros(n)
    decalage[i] = h
    apres = evaluer(theta + decalage, perte_softmax, G)
    avant = evaluer(theta - decalage, perte_softmax, G)
    finies[i] = (apres - avant) / (2 * h)

norme = np.linalg.norm(a_la_main)
print(f"écart relatif au gradient dérivé à la main : {np.linalg.norm(automatique - a_la_main) / norme:.1e}")
print(f"écart relatif des différences finies centrées : {np.linalg.norm(finies - a_la_main) / norme:.1e}")

titre("Descente de gradient : softmax ou carré ? (10 départs, 1000 appels)")


def descendre(perte, depart):
    """Descente de scipy ; jac=True signifie que gradient renvoie (valeur, gradient)."""
    options = {"maxiter": 1000, "maxfun": 1000, "ftol": 1e-25, "gtol": 1e-14}
    return minimize(gradient, depart, args=(perte, G), jac=True, method="L-BFGS-B", options=options)


erreurs_softmax = []
erreurs_carre = []
for graine in range(1, 11):
    depart = 0.1 * np.random.default_rng(graine).normal(size=n)
    theta = descendre(perte_softmax, depart).x
    erreurs_softmax.append(exploitabilite(G, softmax(theta)))
    theta = descendre(perte_carree, 1 + depart).x
    erreurs_carre.append(exploitabilite(G, theta**2 / np.sum(theta**2)))
for nom, erreurs in (("softmax(theta)", erreurs_softmax), ("theta²/somme", erreurs_carre)):
    print(f"{nom:15s} exploitabilité : médiane {np.median(erreurs):.1e},"
          f" de {min(erreurs):.1e} à {max(erreurs):.1e}")

titre("Apprentissage pas à pas (20 000 tours)")


def ligne(nom, population):
    print(f"{nom:31s} exploitabilité {exploitabilite(G, population):.1e},"
          f" distance à l'équilibre {np.abs(population - p).sum():.1e}")


naive = suivre(pas_naif, G, depart, 0.05, 20_000)
ligne("naïf, dernière population", naive[-1])
ligne("naïf, moyenne dans le temps", naive.mean(axis=0))
eta = 0.7 / pulsation_maximale(G, p)
anticipe = suivre(pas_anticipe, G, depart, eta, 20_000)
ligne("anticipé, dernière population", anticipe[-1])

joues = np.argsort(p)[-nombre_joue:]
figure, ax = plt.subplots(figsize=(8, 5.4))
ax.barh([noms[i] for i in joues], 100 * p[joues], color=BLEU, height=0.65)
for rang, i in enumerate(joues):
    ax.text(100 * p[i] + 0.15, rang, f"{100 * p[i]:.1f}", va="center", fontsize=8)
ax.grid(axis="y", visible=False)
ax.set(xlabel="part de la population à l'équilibre (%)", title="Aucun meilleur type : l'équilibre mélange 19 combinaisons")
enregistrer(figure, "3_equilibre.png")

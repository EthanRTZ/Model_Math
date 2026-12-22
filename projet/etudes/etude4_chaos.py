"""Étude 4 (TP1 + TP3). Le pas exact au-delà duquel la population n'apprend plus."""

import numpy as np
from commun import BLEU, GRIS, ORANGE, VERT, charger, enregistrer, plt, titre

from metagame.dynamique import (
    exposant_de_lyapunov, facteur_anticipe, facteur_naif, matrice_linearisee, mesurer_seuil,
    pas_anticipe, pas_naif, pres_de_l_equilibre, pulsation_maximale, softmax, suivre,
)
from metagame.equilibre import equilibre_exact, exploitabilite

noms, G = charger()
n = len(G)
p = equilibre_exact(G)
omega = pulsation_maximale(G, p)
seuil = 1 / omega
print(f"plus grande pulsation ω1 = {omega:.5f}, donc seuil prédit η* = 1/ω1 = {seuil:.4f}")

titre("Facteur de croissance par pas, au voisinage de l'équilibre")
# On se limite aux combinaisons jouées, et on part décalé dans la direction la plus rapide.
joues = p > 0
G_joues = G[joues][:, joues]
p_joues = p[joues]
valeurs, vecteurs = np.linalg.eig(matrice_linearisee(G_joues, p_joues))
print(f"parties réelles des valeurs propres : au plus {np.abs(valeurs.real).max():.0e} (imaginaires pures)")
direction = vecteurs[:, np.argmax(valeurs.imag)].real


def facteur_mesure(pas, eta, tours=40):
    """Croissance moyenne par pas de la distance à l'équilibre."""
    trajet = suivre(pas, G_joues, np.log(p_joues) + 1e-7 * direction, eta, tours)
    debut = np.linalg.norm(trajet[0] - p_joues)
    fin = np.linalg.norm(trajet[-1] - p_joues)
    return (fin / debut) ** (1 / tours)


print("η/η*  | naïf prédit  mesuré | anticipé prédit  mesuré")
for r in (0.25, 0.5, 0.75, 1.0, 1.1):
    eta = r * seuil
    print(f"{r:5.2f} | {facteur_naif(eta, omega):.4f}       {facteur_mesure(pas_naif, eta):.4f}  |"
          f" {facteur_anticipe(eta, omega):.4f}           {facteur_mesure(pas_anticipe, eta):.4f}")

titre("Le seuil, mesuré sur le jeu complet (171 combinaisons, non linéaire)")
proche = pres_de_l_equilibre(p)
bas, haut = mesurer_seuil(G, proche)
print(f"seuil mesuré par dichotomie : entre {bas:.4f} et {haut:.4f}"
      f" | prédit {seuil:.4f} | écart {abs((bas + haut) / 2 / seuil - 1):.1%}")

titre("Au-delà du seuil : ni convergence, ni explosion")
rapports = [0.8, 0.95, 1.02, 1.05, 1.08, 1.12, 1.16, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0]
exposants = []
print("η/η*  | exposant de Lyapunov")
for r in rapports:
    exposants.append(exposant_de_lyapunov(G, softmax(proche), r * seuil))
    print(f"{r:5.2f} | {exposants[-1]:+.4f}")

aleatoire = np.random.default_rng(1)
for r in (0.95, 1.05, 1.3):
    trajet = suivre(pas_anticipe, G, 0.1 * aleatoire.normal(size=n), r * seuil, 12_000)[2000:]
    print(f"η = {r:.2f} η* : exploitabilité finale {exploitabilite(G, trajet[-1]):.4f},"
          f" de la moyenne dans le temps {exploitabilite(G, trajet.mean(axis=0)):.4f}")

suivie = int(np.argmax(p))
figure, (haut_fig, bas_fig) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for r in np.linspace(0.8, 2.0, 121):
    visites = suivre(pas_anticipe, G, proche, r * seuil, 2300)[-150:, suivie]
    haut_fig.plot(np.full(150, r), 100 * visites, "o", ms=0.9, mew=0, color=BLEU, alpha=0.5)
haut_fig.axhline(100 * p[suivie], color=GRIS, lw=1)
haut_fig.set(ylabel=f"part de {noms[suivie]} (%)",
             title="Sous η* la population se fixe ; au-delà elle tourne, puis devient chaotique")
bas_fig.plot(rapports, exposants, "o-", color=ORANGE, ms=5)
bas_fig.axhline(0, color=GRIS, lw=1)
bas_fig.set(xlabel="pas d'apprentissage η / η*", ylabel="exposant de Lyapunov")
for ax in (haut_fig, bas_fig):
    ax.axvline(1, color="#191919", lw=1, ls="--")
haut_fig.text(1.01, 0.93, "seuil prédit", transform=haut_fig.get_xaxis_transform(), fontsize=9)
enregistrer(figure, "4_bifurcation.png")

figure, ax = plt.subplots(figsize=(8, 4.2))
for r, couleur in ((0.7, VERT), (1.05, BLEU), (1.5, ORANGE)):
    trajet = suivre(pas_anticipe, G, proche, r * seuil, 3000)
    ax.semilogy(np.abs(trajet - p).sum(axis=1), color=couleur, lw=1.2, label=f"η = {r:g} η*")
ax.set(xlabel="tour", ylabel="distance à l'équilibre", title="Même départ, trois pas d'apprentissage")
ax.legend(loc="center right")
enregistrer(figure, "4_trajectoires.png")

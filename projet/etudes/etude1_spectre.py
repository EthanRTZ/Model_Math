"""Étude 1 (TP1). Y a-t-il des types forts, ou seulement des cycles ?"""

import numpy as np
from commun import BLEU, GRIS, ORANGE, charger, enregistrer, plt, titre

from metagame.spectre import (
    duels_bien_predits, energie_cumulee, melanger_les_duels, part_hierarchie,
    puissance_iteree_par_bloc, separer_hierarchie, tronquer,
)

noms, G = charger()
n = len(G)
U, S, Vt = np.linalg.svd(G)

titre("SVD à la main contre numpy")
for k in (6, 7):
    valeurs, V = puissance_iteree_par_bloc(G, k, graine=0)
    _, autre = puissance_iteree_par_bloc(G, k, graine=1)
    ecart = np.max(np.abs(valeurs - S[:k]) / S[:k])
    # V Vᵀ est la projection sur l'espace trouvé : égale si et seulement si l'espace est le même.
    meme_espace = np.allclose(V @ V.T, autre @ autre.T, atol=1e-6)
    print(f"k={k} : écart relatif maximal {ecart:.1e} | même espace depuis un autre départ : {meme_espace}")
print("k=7 coupe une paire : la valeur converge, mais le dernier vecteur dépend du départ")
print("valeurs singulières :", S[:8].round(2), "-> toujours par paires")

titre("Hiérarchie contre cycles")
force, H, _ = separer_hierarchie(G)
part = part_hierarchie(G)
print(f"hiérarchie {part:.1%} de l'énergie, cycles {1 - part:.1%}")
nuls = [melanger_les_duels(G, graine) for graine in range(100)]
parts_nulles = [part_hierarchie(M) for M in nuls]
print(f"si les duels étaient tirés au hasard : {np.mean(parts_nulles):.1%} (max sur 100 : {np.max(parts_nulles):.1%})")
ordre = np.argsort(-force)
print("meilleurs gains moyens :", ", ".join(f"{noms[i]} {force[i]:+.2f}" for i in ordre[:5]))
print("pires gains moyens     :", ", ".join(f"{noms[i]} {force[i]:+.2f}" for i in ordre[-5:]))
for i in ordre[:3]:
    print(f"  {noms[i]} est pourtant battu par {np.sum(G[i] < 0)} combinaisons sur {n - 1}")

titre("Rang effectif")
spectres_nuls = np.array([np.linalg.svd(M, compute_uv=False) for M in nuls])
bord = spectres_nuls[:, 0].max()
print(f"rang algébrique {np.linalg.matrix_rank(G)} | rang effectif {np.sum(S > bord)}"
      f" (valeurs au-dessus du maximum obtenu au hasard, {bord:.1f})")
energie = energie_cumulee(S)
print(f"90 % de l'énergie avec k = {np.sum(energie < 0.9) + 1}, 99 % avec k = {np.sum(energie < 0.99) + 1}")
print("vainqueur bien prédit : classement par force "
      f"{duels_bien_predits(H, G):.1%}")
for k in (2, 4, 8, 14, 20):
    print(f"  SVD de rang {k:2d} : {duels_bien_predits(tronquer(U, S, Vt, k), G):.1%}"
          f"   (énergie {energie[k - 1]:.1%})")

figure, ax = plt.subplots(figsize=(8, 4.2))
rangs = np.arange(1, 41)
ax.plot(rangs, S[:40], "o-", color=BLEU, ms=4, label="table des types réelle")
ax.plot(rangs, spectres_nuls.mean(axis=0)[:40], color=GRIS, label="mêmes duels, répartis au hasard")
ax.set(xlabel="indice", ylabel="valeur singulière", title="Six plans cycliques dépassent ce que donnerait le hasard")
ax.legend()
enregistrer(figure, "1_spectre.png")

# Premier plan cyclique : G ≈ s1 (x yᵀ - y xᵀ), soit un pierre-feuille-ciseaux continu.
x, y = U[:, 0], U[:, 1]
if S[0] * (x @ G @ y) < 0:
    y = -y
figure, ax = plt.subplots(figsize=(7, 7))
ax.scatter(x, y, s=14, color=GRIS, label="doubles types")
simples = [i for i, nom in enumerate(noms) if "/" not in nom]
ax.scatter(x[simples], y[simples], s=40, color=ORANGE, label="types simples")
for i in simples:
    dessous = noms[i] in ("Normal", "Ténèbres", "Vol", "Acier")
    ax.annotate(noms[i], (x[i], y[i]), xytext=(5, -11 if dessous else 4), textcoords="offset points", fontsize=8)
ax.axhline(0, color="#cccccc", lw=1)
ax.axvline(0, color="#cccccc", lw=1)
ax.set_aspect("equal")
ax.set_title(f"Premier plan cyclique ({(S[0]**2 + S[1]**2) / np.sum(S**2):.0%} de l'énergie)\n"
             "Chacun bat ce qui le suit, sens anti-horaire, sur un demi-tour")
ax.legend(loc="upper left")
enregistrer(figure, "1_plan_cyclique.png")

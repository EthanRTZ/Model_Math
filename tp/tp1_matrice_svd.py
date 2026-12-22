"""TP1. Ce qu'une matrice sait faire

Énoncé de Christophe Guyeux (CC BY-NC-SA 4.0) : https://cours.gclab.fr/modelisation/tp1-matrice-svd/
Les réponses rédigées sont dans tp1_matrice_svd.txt, les graphiques dans figures/.
"""

import sys
import time
from pathlib import Path

import matplotlib.cbook as cbook
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)


def titre(texte):
    print(f"\n=== {texte} ===")


def enregistrer(nom):
    """Enregistre le graphique courant au lieu d'ouvrir une fenêtre bloquante."""
    plt.tight_layout()
    plt.savefig(FIGURES / f"tp1_{nom}.png", dpi=110)
    plt.close()
    print(f"[graphique : figures/tp1_{nom}.png]")


with cbook.get_sample_data("grace_hopper.jpg") as fichier:
    A = np.asarray(Image.open(fichier).convert("L"), dtype=float)

m, n = A.shape
norme = np.linalg.norm(A)
print("forme :", A.shape, "| intensités de", A.min(), "à", A.max(), "|", A.size, "coefficients")
plt.imshow(A, cmap="gray")
plt.title("A, une matrice 600 x 512")
plt.axis("off")
enregistrer("image")


titre("Exercice 1.1 : le rang de la photographie")
# Calculer le rang de A, et dire ce qu'il apprend sur la possibilité de résumer l'image
# par quelques lignes.
print("rang :", np.linalg.matrix_rank(A), "| maximum possible :", min(A.shape))


titre("Exercice 2.1 : où est l'information ?")
# Quelle fraction de l'énergie totale les 10, puis les 50 plus grandes valeurs singulières
# portent-elles ?
U, S, Vt = np.linalg.svd(A, full_matrices=False)
energie = np.cumsum(S**2) / np.sum(S**2)
for k in (1, 10, 50):
    print(f"{k:3d} premières : {energie[k - 1]:.4f}")
print(f"sigma1 / sigma2 = {S[0] / S[1]:.2f}")

plt.semilogy(S)
plt.xlabel("indice de la valeur singulière")
plt.ylabel("valeur singulière (échelle log)")
plt.title("Spectre de la photographie")
enregistrer("spectre")


titre("Essai personnel : cette première couche est-elle « de l'information » ?")
S_centree = np.linalg.svd(A - A.mean(), compute_uv=False)
energie_centree = np.cumsum(S_centree**2) / np.sum(S_centree**2)
for k in (1, 10, 50):
    print(f"k={k:3d}  brute {energie[k - 1]:.4f}   centrée {energie_centree[k - 1]:.4f}")


titre("Exercice 3.1 : vérifier le théorème plutôt que le croire")
# Comparer l'erreur relative mesurée après reconstruction et celle prédite par les seules
# valeurs singulières jetées.
def reconstruire(k):
    """Meilleure approximation de rang k ; Vt est déjà transposée."""
    return (U[:, :k] * S[:k]) @ Vt[:k]


def erreur(B):
    return np.linalg.norm(A - B) / norme


for k in (1, 5, 10, 20, 50, 100, 200):
    predite = np.sqrt(np.sum(S[k:] ** 2)) / norme
    print(f"k={k:4d}  mesurée {erreur(reconstruire(k)):.4f}   prédite {predite:.4f}")

figure, axes = plt.subplots(1, 4, figsize=(12, 4))
for ax, k in zip(axes, (1, 5, 20, 100)):
    ax.imshow(reconstruire(k), cmap="gray")
    ax.set_title(f"k = {k}")
    ax.axis("off")
enregistrer("reconstructions")


titre("Essai personnel : est-ce vraiment la *meilleure* approximation de rang k ?")
k = 20
rng = np.random.default_rng(0)


def projeter(colonnes):
    """Projection de A sur l'espace engendré par des colonnes : rang <= k."""
    Q, _ = np.linalg.qr(colonnes)
    return Q @ (Q.T @ A)


regulieres = A[:, np.linspace(0, n - 1, k).astype(int)]
hasard = []
for _ in range(200):
    choisies = rng.choice(n, k, replace=False)
    hasard.append(erreur(projeter(A[:, choisies])))
melanges = []
for _ in range(200):
    poids = rng.normal(size=(n, k))
    melanges.append(erreur(projeter(A @ poids)))
print(f"SVD tronquée                       : {erreur(reconstruire(k)):.4f}")
print(f"20 colonnes régulièrement espacées : {erreur(projeter(regulieres)):.4f}")
print(f"20 colonnes au hasard (meilleur/200): {min(hasard):.4f}")
print(f"20 mélanges aléatoires (meilleur/200): {min(melanges):.4f}")


titre("Le piège signalé par l'énoncé : Vt.T à la place de Vt")
faux = (U[:, :20] * S[:20]) @ Vt.T[:20]
print("mêmes formes :", faux.shape == A.shape)
print(f"faux : {erreur(faux):.4f} | bon : {erreur(reconstruire(20)):.4f} | matrice nulle : {erreur(0 * A):.4f}")


titre("Exercice 4.1 : jusqu'où peut-on aller, et est-ce que cela suffit ?")
# À partir de quel k stocke-t-on plus que l'original ? Quel k pour passer sous 10 %, 5 %,
# 1 % d'erreur ?
cout_couche = m + n + 1
print(f"seuil : k* = {m * n / cout_couche:.2f}, donc perte dès k = {m * n // cout_couche + 1}")

def erreur_predite(k):
    """Erreur relative en gardant k couches, d'après les valeurs singulières jetées."""
    return np.sqrt(np.sum(S[k:] ** 2)) / norme


for cible in (0.10, 0.05, 0.01):
    k = 0
    while erreur_predite(k) >= cible:
        k += 1
    print(f"erreur < {cible:.0%} dès k = {k:3d}   stockage {k * cout_couche / (m * n):.2f}")


titre("Essai personnel : et la stratégie de JPEG, à budget égal ?")
# Ligne i de C : un cosinus de fréquence i, échantillonné sur 8 pixels.
C = np.zeros((8, 8))
C[0] = np.sqrt(1 / 8)
for i in range(1, 8):
    for j in range(8):
        C[i, j] = np.sqrt(2 / 8) * np.cos(np.pi * (2 * j + 1) * i / 16)
print("base de cosinus orthonormée :", np.allclose(C @ C.T, np.eye(8)))


def par_blocs(image, gauche, droite):
    """Remplace chaque bloc 8 x 8 par gauche @ bloc @ droite."""
    resultat = np.zeros_like(image)
    for i in range(0, m, 8):
        for j in range(0, n, 8):
            resultat[i:i + 8, j:j + 8] = gauche @ image[i:i + 8, j:j + 8] @ droite
    return resultat


coefficients = par_blocs(A, C, C.T)


def compresser_cosinus(budget):
    """Garde les plus grands coefficients. Chacun coûte 2 nombres : sa valeur et sa position."""
    garder = budget // 2
    tries = np.sort(np.abs(coefficients).ravel())
    seuil = tries[-garder]
    retenus = np.where(np.abs(coefficients) >= seuil, coefficients, 0)
    return par_blocs(retenus, C.T, C)


rangs = [5, 10, 25, 57, 100, 125, 200]
ratios = [k * cout_couche / (m * n) for k in rangs]
par_svd = [erreur_predite(k) for k in rangs]
par_cosinus = [erreur(compresser_cosinus(k * cout_couche)) for k in rangs]
for r, a, b in zip(ratios, par_svd, par_cosinus):
    print(f"stockage {r:.2f}   SVD {a:.4f}   cosinus {b:.4f}   rapport {a / b:.1f}")

plt.semilogy(ratios, par_svd, "o-", label="SVD tronquée")
plt.semilogy(ratios, par_cosinus, "s-", label="cosinus par blocs")
plt.xlabel("nombres stockés / taille de l'image")
plt.ylabel("erreur relative (log)")
plt.title("À budget égal")
plt.legend()
enregistrer("svd_contre_cosinus")


titre("Exercice 5.1 : le rang ment, le spectre non")
# Le rang passe de 3 à 150 quand on ajoute un bruit. Que montre le spectre ?
generateur = np.random.default_rng(0)
B = generateur.normal(size=(200, 3)) @ generateur.normal(size=(3, 150))
bruit = generateur.normal(scale=0.5, size=(200, 150))
for nom, M in (("sans bruit", B), ("avec bruit", B + bruit)):
    s = np.linalg.svd(M, compute_uv=False)
    print(f"{nom} : {s[:6].round(2)}  rang calculé {np.linalg.matrix_rank(M)}")
s = np.linalg.svd(B + bruit, compute_uv=False)
print("rapports consécutifs :", (s[:6] / s[1:7]).round(2))


titre("Essai personnel : pourquoi 12,5, et jusqu'à quel bruit la structure reste-t-elle visible ?")
bord_unite = np.sqrt(200) + np.sqrt(150)
bruit_unite = bruit / 0.5
sigma3 = np.linalg.svd(B, compute_uv=False)[2]
print(f"bord prédit pour 0,5 : {0.5 * bord_unite:.2f} | mesuré {np.linalg.norm(bruit, 2):.2f}")
print(f"la 3e couche devrait se noyer vers un bruit de {sigma3 / bord_unite:.1f}")
print("bruit  s3      s4      s3/s4")
for echelle in (0.5, 1, 2, 4, 5.2, 8, 12):
    s = np.linalg.svd(B + echelle * bruit_unite, compute_uv=False)
    print(f"{echelle:4.1f} {s[2]:7.1f} {s[3]:7.1f}   {s[2] / s[3]:5.2f}")


titre("Exercice 6.1 : combien d'itérations faut-il vraiment ?")
# Faire varier le nombre d'itérations et mesurer l'écart relatif à S[0].
def puissance_iteree(M, iterations=100, graine=0):
    v = np.random.default_rng(graine).normal(size=M.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(iterations):
        v = M.T @ (M @ v)
        v /= np.linalg.norm(v)
    return np.linalg.norm(M @ v)


for iterations in (1, 2, 3, 5, 10, 50):
    ecart = abs(puissance_iteree(A, iterations) - S[0]) / S[0]
    print(f"{iterations:3d} itérations : écart relatif {ecart:.1e}")


def chronometrer(calcul, repetitions=5):
    durees = []
    for _ in range(repetitions):
        debut = time.perf_counter()
        calcul()
        durees.append(time.perf_counter() - debut)
    return 1000 * min(durees)


print(f"svd complète {chronometrer(lambda: np.linalg.svd(A, full_matrices=False)):.1f} ms"
      f" | 10 itérations {chronometrer(lambda: puissance_iteree(A, 10)):.1f} ms")


titre("Essai personnel : cette rapidité est-elle une propriété de la méthode, ou de cette image ?")
print(f"facteur prédit sur la photo : {(S[1] / S[0]) ** 4:.1e}")
ecarts = [abs(puissance_iteree(A, i) - S[0]) / S[0] for i in (2, 3)]
print(f"facteur mesuré sur la photo : {ecarts[1] / ecarts[0]:.1e}")

S_serre = S.copy()
S_serre[1] = 0.999 * S[0]
difficile = (U * S_serre) @ Vt
for iterations in (10, 50, 500, 3000):
    ecart = abs(puissance_iteree(difficile, iterations) - S[0]) / S[0]
    print(f"valeurs serrées, {iterations:4d} itérations : {ecart:.1e}")


titre("Exercice 6.2 : une couche de réseau de neurones")
# Une couche dense 768 × 768 : combien de paramètres, et combien en produit de rang 8 ?
entree = sortie = 768
rang = 8
plein, factorise = entree * sortie, rang * (entree + sortie)
print(f"plein {plein} | rang {rang} : {factorise} | ratio {factorise / plein:.4f}")
print("rang à partir duquel la factorisation ne gagne plus rien :", plein // (entree + sortie))

"""TP2. La marche aléatoire, du graphe au texte

Énoncé de Christophe Guyeux (CC BY-NC-SA 4.0) : https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/
Les réponses rédigées sont dans tp2_marche_aleatoire.txt, les graphiques dans figures/.
"""

import sys
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy  # utilisé en interne par networkx.pagerank

sys.stdout.reconfigure(encoding="utf-8")
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)


def titre(texte):
    print(f"\n=== {texte} ===")


def enregistrer(nom):
    """Enregistre le graphique courant au lieu d'ouvrir une fenêtre bloquante."""
    plt.tight_layout()
    plt.savefig(FIGURES / f"tp2_{nom}.png", dpi=110)
    plt.close()
    print(f"[graphique : figures/tp2_{nom}.png]")


PAGES = ["accueil", "cours", "tp", "exos", "biblio", "contact", "plan"]
LIENS = [
    ("accueil", "cours"), ("accueil", "tp"), ("accueil", "plan"),
    ("cours", "tp"), ("cours", "exos"),
    ("tp", "exos"), ("tp", "accueil"),
    ("exos", "tp"),
    ("biblio", "cours"), ("biblio", "accueil"),
    ("contact", "accueil"),
    ("plan", "accueil"), ("plan", "cours"), ("plan", "tp"),
    ("plan", "biblio"), ("plan", "contact"),
]
index = {nom: i for i, nom in enumerate(PAGES)}
N = len(PAGES)
A = np.zeros((N, N))
for depart, arrivee in LIENS:
    A[index[depart], index[arrivee]] = 1
print("liens sortants :", A.sum(axis=1).astype(int))
print("liens entrants :", A.sum(axis=0).astype(int))


titre("Exercice 1.1 : ce qui fait une matrice de transition")
# Pourquoi chaque ligne de P doit-elle sommer à 1 ? Et que vaut la somme d'une colonne ?
P = A / A.sum(axis=1, keepdims=True)
print("sommes par ligne   :", P.sum(axis=1))
print("sommes par colonne :", P.sum(axis=0).round(3))


titre("Exercice 2.1 : la marche oublie d'où elle vient")
# Comparer la loi au pas 30 en partant de contact, puis d'une loi uniforme.
contact = np.eye(N)[index["contact"]]
uniforme = np.ones(N) / N
P30 = np.linalg.matrix_power(P, 30)
print("depuis contact  :", (contact @ P30).round(4))
print("depuis uniforme :", (uniforme @ P30).round(4))
print(f"écart maximal   : {np.abs(contact @ P30 - uniforme @ P30).max():.2e}")


titre("Essai personnel : à quelle vitesse oublie-t-elle ?")
valeurs = np.linalg.eigvals(P)
valeurs = valeurs[np.argsort(-np.abs(valeurs))]
print("valeurs propres :", valeurs.round(3))
print(f"facteur prédit |lambda2| = {abs(valeurs[1]):.4f}")

ecarts = []
a, b = contact, uniforme
for _ in range(121):
    ecarts.append(np.abs(a - b).max())
    a, b = a @ P, b @ P
print(f"facteur mesuré (pas 20 à 100) = {(ecarts[100] / ecarts[20]) ** (1 / 80):.4f}")

pas = np.arange(121)
plt.semilogy(pas, ecarts, label="écart mesuré")
plt.semilogy(pas, ecarts[20] * abs(valeurs[1]) ** (pas - 20.0), "--", label="pente prédite par |λ₂|")
plt.xlabel("nombre de pas")
plt.ylabel("écart entre les deux marches (log)")
plt.legend()
enregistrer("oubli")


titre("Exercice 2.2 : le puits qui vide le site")
# La page contact perd ses liens sortants. Suivre la masse totale de probabilité.
A_puits = A.copy()
A_puits[index["contact"]] = 0


def normaliser_lignes(comptes):
    """Divise chaque ligne par sa somme ; une ligne vide reste nulle."""
    resultat = np.zeros_like(comptes)
    for i in range(len(comptes)):
        somme = comptes[i].sum()
        if somme > 0:
            resultat[i] = comptes[i] / somme
    return resultat


P_puits = normaliser_lignes(A_puits)
for pas in (0, 1, 5, 10, 30, 100):
    masse = (uniforme @ np.linalg.matrix_power(P_puits, pas)).sum()
    print(f"n={pas:4d} : masse = {masse:.6f}")


titre("Exercice 3.1 : compter les liens ne suffit pas")
# accueil et tp ont quatre liens entrants chacune. De combien PageRank les sépare-t-il, et
# pourquoi ?
def pagerank(P, amortissement=0.85, saut=None, iterations=5000, tolerance=1e-12):
    """r = d r P + (1 - d) saut. Renvoie (rangs, nombre d'itérations)."""
    n = len(P)
    saut = np.ones(n) / n if saut is None else saut
    v = np.ones(n) / n
    for numero in range(1, iterations + 1):
        suivant = amortissement * (v @ P) + (1 - amortissement) * saut
        if np.abs(suivant - v).max() < tolerance:
            return suivant, numero
        v = suivant
    return v, iterations


rangs, tours = pagerank(P)
print(f"{tours} itérations, somme {rangs.sum():.10f}")
for i in np.argsort(-rangs):
    print(f"  {PAGES[i]:8s} {rangs[i]:.4f}")

print("\nd'où vient le rang (part reçue de chaque page) :")
for nom in ("accueil", "tp"):
    recu = 0.85 * rangs * P[:, index[nom]]
    detail = ", ".join(f"{PAGES[i]} {recu[i]:.4f}" for i in np.argsort(-recu) if recu[i] > 0)
    print(f"  {nom:8s} : {detail}")

G = nx.DiGraph()
G.add_nodes_from(PAGES)
G.add_edges_from(LIENS)
reference = nx.pagerank(G, alpha=0.85, tol=1e-12)
print(f"\nécart maximal avec networkx : {max(abs(reference[p] - rangs[index[p]]) for p in PAGES):.1e}")


titre("Exercice 3.2 : à quoi sert l'amortissement")
# Faire varier d entre 0.5, 0.85 et 0.99 : nombre d'itérations et contraste du classement.
for d in (0.5, 0.85, 0.99):
    r, tours = pagerank(P, d)
    print(f"d={d:.2f} : {tours:3d} itérations, écart max-min {r.max() - r.min():.4f}, "
          f"vitesse prédite d|λ₂| = {d * abs(valeurs[1]):.3f}")


titre("Le piège signalé par l'énoncé : normaliser par colonnes")
P_colonnes = A / A.sum(axis=0, keepdims=True)
faux, _ = pagerank(P_colonnes)
print("lignes stochastiques :", np.allclose(P_colonnes.sum(axis=1), 1), "| somme du résultat :", round(faux.sum(), 4))
print("correct :", [PAGES[i] for i in np.argsort(-rangs)])
print("faux    :", [PAGES[i] for i in np.argsort(-faux)])


titre("Essai personnel : réparer le puits, et choisir où l'on saute")
G_puits = G.copy()
G_puits.remove_edge("contact", "accueil")
ref = np.array([nx.pagerank(G_puits, alpha=0.85, tol=1e-12)[p] for p in PAGES])

brut, _ = pagerank(P_puits)
P_repare = P_puits.copy()
P_repare[index["contact"]] = 1 / N
repare, _ = pagerank(P_repare)
print(f"ligne nulle laissée telle quelle : somme {brut.sum():.4f}, écart à networkx {np.abs(brut - ref).max():.1e}")
print(f"  ... puis renormalisé           : écart à networkx {np.abs(brut / brut.sum() - ref).max():.1e}")
print(f"puits renvoyé au hasard          : somme {repare.sum():.4f}, écart à networkx {np.abs(repare - ref).max():.1e}")

for nom in ("biblio", "exos"):
    r, _ = pagerank(P, saut=np.eye(N)[index[nom]])
    print(f"saut toujours vers {nom:6s} :", [f"{PAGES[i]} {r[i]:.3f}" for i in np.argsort(-r)[:4]])


titre("Exercice 4.1 : ce que la matrice a appris toute seule")
# Trois successeurs les plus probables de q, u et de l'espace ; nombre de cases non
# nulles.
CORPUS = """Maitre Corbeau, sur un arbre perche, tenait en son bec un fromage.
Maitre Renard, par l'odeur alleche, lui tint a peu pres ce langage :
He ! bonjour, Monsieur du Corbeau. Que vous etes joli ! que vous me semblez beau !
Sans mentir, si votre ramage se rapporte a votre plumage,
vous etes le Phenix des hotes de ces bois. A ces mots le Corbeau ne se sent pas de joie ;
et pour montrer sa belle voix, il ouvre un large bec, laisse tomber sa proie.
Le Renard s'en saisit, et dit : Mon bon Monsieur, apprenez que tout flatteur
vit aux depens de celui qui l'ecoute : cette lecon vaut bien un fromage, sans doute.
Le Corbeau, honteux et confus, jura, mais un peu tard, qu'on ne l'y prendrait plus.
La Cigale, ayant chante tout l'ete, se trouva fort depourvue quand la bise fut venue :
pas un seul petit morceau de mouche ou de vermisseau.
Elle alla crier famine chez la Fourmi sa voisine,
la priant de lui preter quelque grain pour subsister jusqu'a la saison nouvelle.
Je vous paierai, lui dit-elle, avant l'aout, foi d'animal, interet et principal.
La Fourmi n'est pas preteuse : c'est la son moindre defaut.
Que faisiez-vous au temps chaud ? dit-elle a cette emprunteuse.
Nuit et jour a tout venant je chantais, ne vous deplaise.
Vous chantiez ? j'en suis fort aise. Eh bien ! dansez maintenant."""


def nettoyer(texte):
    """Ne garde que les lettres a-z et des espaces simples."""
    propre = ""
    # NFD sépare chaque lettre de son accent ; l'accent (catégorie Mn) est ensuite ignoré.
    for c in unicodedata.normalize("NFD", texte.lower()):
        if "a" <= c <= "z":
            propre += c
        elif unicodedata.category(c) != "Mn":
            propre += " "
    return " ".join(propre.split())


propre = nettoyer(CORPUS)
alphabet = sorted(set(propre))
position = {c: i for i, c in enumerate(alphabet)}
K = len(alphabet)
comptes = np.zeros((K, K))
for avant, apres in zip(propre, propre[1:]):
    comptes[position[avant], position[apres]] += 1
M = normaliser_lignes(comptes)

print(f"{len(propre)} caractères, {K} symboles, {int(comptes.sum())} transitions")
print(f"cases non nulles : {np.count_nonzero(comptes)} sur {comptes.size}")
for lettre in ("q", "u", " "):
    ligne = M[position[lettre]]
    print(f"après {lettre!r} :", ", ".join(f"{alphabet[i]!r} {ligne[i]:.2f}" for i in np.argsort(-ligne)[:3]))

plt.figure(figsize=(6, 5))
plt.imshow(M, cmap="Blues")
plt.xticks(range(K), alphabet, fontsize=7)
plt.yticks(range(K), alphabet, fontsize=7)
plt.title("M[a, b] : probabilité que b suive a")
plt.colorbar()
enregistrer("bigrammes")


titre("Exercice 5.1 : ce que règle la température")
# Générer trois textes à graine identique, avec temperature 0.3, 1.0 et 3.0.
def generer(depart=" ", longueur=120, temperature=1.0, graine=0):
    tirage = np.random.default_rng(graine)
    sortie = [depart]
    for _ in range(longueur - 1):
        ligne = M[position[sortie[-1]]]
        poids = np.where(ligne > 0, ligne ** (1 / temperature), 0.0)
        sortie.append(alphabet[tirage.choice(K, p=poids / poids.sum())])
    return "".join(sortie)


for t in (0.3, 1.0, 3.0):
    print(f"T={t} : {generer(temperature=t)!r}")


titre("Exercice 5.2 : combien de bits le modèle fait-il gagner ?")
# Comparer l'incertitude uniforme, celle des fréquences, et l'entropie conditionnelle du
# modèle.
def entropie(p):
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


frequences = comptes.sum(axis=1) / comptes.sum()
marginale = entropie(frequences)
# Moyenne des entropies de chaque ligne, pondérée par la fréquence du caractère de départ.
conditionnelle = 0
for frequence, ligne in zip(frequences, M):
    conditionnelle += frequence * entropie(ligne)
for nom, bits in (("uniforme", np.log2(K)), ("fréquences", marginale), ("bigrammes", conditionnelle)):
    print(f"{nom:10s} : {bits:.4f} bits/caractère, perplexité {2**bits:5.2f}")


titre("Essai personnel : ce gain est-il réel, ou le modèle récite-t-il son corpus ?")
def bits_par_caractere(apprentissage, evaluation, contexte, alpha):
    """Coût moyen en bits d'un modèle à `contexte` caractères, lissé par alpha."""
    contextes = Counter()  # nombre de fois où chaque contexte apparaît
    suites = Counter()  # nombre de fois où il est suivi de tel caractère
    for i in range(contexte, len(apprentissage)):
        avant = apprentissage[i - contexte:i]
        contextes[avant] += 1
        suites[avant + apprentissage[i]] += 1
    cout = 0.0
    for i in range(contexte, len(evaluation)):
        avant = evaluation[i - contexte:i]
        proba = (suites[avant + evaluation[i]] + alpha) / (contextes[avant] + alpha * K)
        cout -= np.log2(proba)
    return cout / (len(evaluation) - contexte)


# Cinq découpages, pour ne pas dépendre d'un passage particulier.
taille = len(propre) // 5
morceaux = [propre[i * taille:(i + 1) * taille] for i in range(5)]


def bits_sur_texte_neuf(contexte, alpha):
    """Apprend sur quatre morceaux, évalue sur le cinquième ; moyenne des cinq cas."""
    resultats = []
    for i in range(5):
        autres = " ".join(morceaux[:i] + morceaux[i + 1:])
        resultats.append(bits_par_caractere(autres, morceaux[i], contexte, alpha))
    return np.mean(resultats)


print("contexte | sur l'apprentissage | sur du texte neuf (moyenne de 5 découpages)")
appris, neuf = [], []
for contexte in range(5):
    appris.append(bits_par_caractere(propre, propre, contexte, 1e-9))
    # On garde le meilleur lissage de chaque contexte, pour ne pas en favoriser un.
    lissages = [0.01, 0.03, 0.1, 0.3, 1.0]
    couts = [bits_sur_texte_neuf(contexte, alpha) for alpha in lissages]
    meilleur = lissages[np.argmin(couts)]
    neuf.append(min(couts))
    print(f"{contexte:8d} | {appris[-1]:19.3f} | {neuf[-1]:.3f} (alpha = {meilleur})")

plt.plot(range(5), appris, "o-", label="texte d'apprentissage")
plt.plot(range(5), neuf, "s-", label="texte jamais vu")
plt.axhline(np.log2(K), color="gray", ls=":", label="tirage uniforme")
plt.xticks(range(5))
plt.xlabel("caractères de contexte")
plt.ylabel("bits par caractère")
plt.legend()
enregistrer("contexte")

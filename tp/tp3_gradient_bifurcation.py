"""TP3. Dériver, descendre, diverger

Énoncé de Christophe Guyeux (CC BY-NC-SA 4.0) : https://cours.gclab.fr/modelisation/tp3-gradient-bifurcation/
Les réponses rédigées sont dans tp3_gradient_bifurcation.txt, les graphiques dans figures/.
"""

import cmath
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

sys.stdout.reconfigure(encoding="utf-8")
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)


def titre(texte):
    print(f"\n=== {texte} ===")


def enregistrer(nom):
    """Enregistre le graphique courant au lieu d'ouvrir une fenêtre bloquante."""
    plt.tight_layout()
    plt.savefig(FIGURES / f"tp3_{nom}.png", dpi=110)
    plt.close()
    print(f"[graphique : figures/tp3_{nom}.png]")


def f(x):
    return math.exp(math.sin(x))


x0 = 1.5
exacte = math.cos(x0) * math.exp(math.sin(x0))
print("dérivée exacte en 1.5 :", exacte)


titre("Exercice 1.1 : où se trouve le meilleur pas")
# Chercher le h qui minimise l'erreur de chaque formule et le comparer à sqrt(eps) et
# eps**(1/3).
def avant(h):
    return (f(x0 + h) - f(x0)) / h


def centree(h):
    return (f(x0 + h) - f(x0 - h)) / (2 * h)


def erreur_relative(estimation):
    return abs(estimation - exacte) / abs(exacte)


eps = np.finfo(float).eps
for nom, formule, exposants, theorie in (
    ("avant", avant, np.arange(6, 11, 0.05), math.sqrt(eps)),
    ("centrée", centree, np.arange(3, 9, 0.05), eps ** (1 / 3)),
):
    erreur, h = min((erreur_relative(formule(10.0**-k)), 10.0**-k) for k in exposants)
    print(f"{nom:8s} meilleur h = {h:.2e}, erreur {erreur:.1e} | ordre de grandeur théorique {theorie:.2e}")

pas = np.logspace(-16, -1, 400)
plt.loglog(pas, [erreur_relative(avant(h)) + 1e-17 for h in pas], label="avant")
plt.loglog(pas, [erreur_relative(centree(h)) + 1e-17 for h in pas], label="centrée")
plt.xlabel("pas h")
plt.ylabel("erreur relative")
plt.title("Troncature à droite, arrondi à gauche")
plt.legend()
enregistrer("pas_h")


titre("Essai personnel : une différence finie sans soustraction")
for h in (1e-4, 1e-8, 1e-20, 1e-200):
    complexe = cmath.exp(cmath.sin(complex(x0, h))).imag / h
    print(f"h={h:.0e} : erreur {erreur_relative(complexe):.1e}")


titre("Exercice 2.1 : à quel point est-ce exact ?")
# Comparer bit à bit la dérivée des nombres duaux à la dérivée analytique.
class Dual:
    """Nombre a + b·ε avec ε² = 0 : b porte la dérivée."""

    def __init__(self, valeur, derivee=0.0):
        self.valeur = valeur
        self.derivee = derivee

    @staticmethod
    def promouvoir(autre):
        return autre if isinstance(autre, Dual) else Dual(autre)

    def __add__(self, autre):
        autre = Dual.promouvoir(autre)
        return Dual(self.valeur + autre.valeur, self.derivee + autre.derivee)

    __radd__ = __add__

    def __sub__(self, autre):
        autre = Dual.promouvoir(autre)
        return Dual(self.valeur - autre.valeur, self.derivee - autre.derivee)

    def __rsub__(self, autre):
        return Dual.promouvoir(autre) - self

    def __mul__(self, autre):
        autre = Dual.promouvoir(autre)
        return Dual(self.valeur * autre.valeur,
                    self.derivee * autre.valeur + self.valeur * autre.derivee)

    __rmul__ = __mul__

    def __pow__(self, n):
        return Dual(self.valeur**n, n * self.valeur ** (n - 1) * self.derivee)

    def __repr__(self):
        return f"{self.valeur} + {self.derivee}·ε"


def sin(u):
    return Dual(math.sin(u.valeur), math.cos(u.valeur) * u.derivee)


def exp(u):
    return Dual(math.exp(u.valeur), math.exp(u.valeur) * u.derivee)


resultat = exp(sin(Dual(x0, 1.0)))
print("duale :", resultat.derivee, "| exacte :", exacte)
print("écart :", abs(resultat.derivee - exacte), "| identiques bit à bit :", resultat.derivee == exacte)


titre("Exercice 2.2 : la division manque")
# Ajouter __truediv__ et __rtruediv__, puis vérifier sur sin(x)/x en 2.
def diviser(u, v):
    u, v = Dual.promouvoir(u), Dual.promouvoir(v)
    return Dual(u.valeur / v.valeur,
                (u.derivee * v.valeur - u.valeur * v.derivee) / v.valeur**2)


Dual.__truediv__ = diviser
Dual.__rtruediv__ = lambda self, autre: diviser(autre, self)

x = Dual(2.0, 1.0)
t = sin(x) / x
analytique = math.cos(2.0) / 2.0 - math.sin(2.0) / 2.0**2
print("valeur :", t.valeur, "| dérivée :", t.derivee)
print("écart à la formule :", abs(t.derivee - analytique))
inverse = 1 / x
print("1/x en 2 :", inverse, "| attendu : 0.5 et -0.25")


titre("Exercice 3.1 : le gradient automatique contre le gradient à la main")
# Comparer les deux gradients de Rosenbrock en (-1.2, 1).
def gradient(fonction, point):
    """Une évaluation duale par variable."""
    resultat = []
    for i in range(len(point)):
        variables = [Dual(float(v), 0.0) for v in point]
        variables[i].derivee = 1.0  # on dérive par rapport à la variable i
        resultat.append(fonction(variables).derivee)
    return np.array(resultat)


def rosenbrock(v):
    x, y = v
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2


def gradient_a_la_main(v):
    x, y = v
    return np.array([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)])


depart = np.array([-1.2, 1.0])
print("automatique :", gradient(rosenbrock, depart))
print("à la main   :", gradient_a_la_main(depart))
print("écart       :", np.abs(gradient(rosenbrock, depart) - gradient_a_la_main(depart)))


titre("Exercice 3.2 : cinq mille itérations contre trente-deux")
# Confier le problème à scipy avec le gradient automatique, et comparer.
def descente(grad, depart, pas, iterations):
    v = np.array(depart, dtype=float)
    for _ in range(iterations):
        v = v - pas * grad(v)
    return v


for pas in (1e-4, 1e-3, 2e-3):
    fin = descente(lambda v: gradient(rosenbrock, v), depart, pas, 5000)
    print(f"pas {pas:g} : f = {rosenbrock(fin):.6f} en {fin.round(4)}")
with np.errstate(over="ignore", invalid="ignore"):
    print("pas 0.003 :", descente(gradient_a_la_main, depart, 3e-3, 5000))

bfgs = minimize(rosenbrock, depart, jac=lambda v: gradient(rosenbrock, v), method="BFGS")
print(f"BFGS : {bfgs.nit} itérations, {bfgs.nfev} évaluations, f = {bfgs.fun:.3e}")


titre("Essai personnel : le pas 2e-3 converge-t-il vraiment ?")
hessienne = np.array([[802.0, -400.0], [-400.0, 200.0]])  # dérivées secondes en (1, 1)
mu, L = np.linalg.eigvalsh(hessienne)
print(f"L = {L:.2f}, seuil 2/L = {2 / L:.7f}, conditionnement {L / mu:.0f}")

for pas in (1.99e-3, 2.0e-3):
    for iterations in (5000, 50_000, 200_000):
        fin = descente(gradient_a_la_main, depart, pas, iterations)
        print(f"pas {pas:.5f}, {iterations:6d} itérations : f = {rosenbrock(fin):.3e}")
    suivant = descente(gradient_a_la_main, fin, pas, 1)
    print("   deux points consécutifs :", fin.round(5), suivant.round(5))


titre("Exercice 4.1 : ce qui se passe exactement au seuil")
# Décrire le comportement juste en dessous, au seuil, et juste au-dessus, par la valeur de
# 1 - ηλ.
def descente_quadratique(c, pas, iterations=200):
    """Descente sur (x² + c y²)/2 depuis (1, 1) ; renvoie la norme finale."""
    v = np.array([1.0, 1.0])
    for _ in range(iterations):
        v = v - pas * np.array([1.0, c]) * v
    return np.linalg.norm(v)


for fraction in (0.5, 1.0, 1.9, 2.0, 2.05):
    print(f"η = {fraction:.2f}/L : facteur {1 - fraction:+.2f}, "
          f"norme {descente_quadratique(1.0, fraction):.3e}, "
          f"prédite {math.sqrt(2) * abs(1 - fraction) ** 200:.3e}")


titre("Exercice 4.2 : à partir de quand le conditionnement coûte-t-il")
# Mesurer la norme finale à η = 1,9/L pour κ = 1, 10, 30, 100, et l'expliquer par les deux
# facteurs.
print("  κ | norme finale | direction raide | direction molle")
for c in (1.0, 10.0, 19.0, 30.0, 100.0):
    eta = 1.9 / c
    print(f"{c:4.0f} | {descente_quadratique(c, eta):.3e}    | {1 - eta * c:+.4f}         | {1 - eta:+.4f}")


titre("Essai personnel : ajouter de l'inertie")
def iterations_necessaires(c, pas, inertie, cible=1e-8, maximum=200_000):
    courbures = np.array([1.0, c])
    v = precedent = np.array([1.0, 1.0])
    for numero in range(1, maximum):
        suivant = v - pas * courbures * v + inertie * (v - precedent)
        precedent = v
        v = suivant
        if np.linalg.norm(v) < cible:
            return numero


print("    κ | pas fixe optimal | avec inertie | rapport | √κ")
for c in (10, 100, 1000, 10_000):
    racine = math.sqrt(c)
    simple = iterations_necessaires(c, 2 / (c + 1), 0.0)
    lourde = iterations_necessaires(c, 4 / (racine + 1) ** 2, ((racine - 1) / (racine + 1)) ** 2)
    print(f"{c:5d} | {simple:16d} | {lourde:12d} | {simple / lourde:7.1f} | {racine:.0f}")


titre("Exercice 5.1 : localiser les bifurcations")
# Encadrer au centième les pas où l'on passe du point fixe au cycle de 2, puis de 4, puis
# à l'absence de répétition, et enfin à la divergence.
def iterer(eta, depart=0.37, transitoire=20_000, garder=200):
    """Valeurs visitées en régime établi, ou None si la suite diverge."""
    x = depart
    for _ in range(transitoire):
        x = (1 - eta) * x + eta * x * x
        if not abs(x) < 1e8:
            return None
    visitees = []
    for _ in range(garder):
        x = (1 - eta) * x + eta * x * x
        visitees.append(x)
    return np.array(visitees)


for eta in (1.99, 2.0, 2.01, 2.449, 2.45, 2.54, 2.55, 2.56, 2.569, 2.57, 3.0, 3.0001):
    valeurs = iterer(eta)
    if valeurs is None:
        print(f"η = {eta:6.4f} : diverge")
    else:
        print(f"η = {eta:6.4f} : {len(np.unique(valeurs.round(8))):3d} valeur(s), amplitude {np.ptp(valeurs):.1e}")

for depart_x in (0.37, 0.4, 0.41):
    print(f"η = 2.5, départ {depart_x} :", np.unique(iterer(2.5, depart_x).round(6)))


titre("Essai personnel : un détecteur de chaos qui ne compte pas les valeurs")
def lyapunov(eta, depart=0.37, transitoire=1000, iterations=4000):
    x, cumul = depart, 0.0
    for numero in range(transitoire + iterations):
        d = Dual(x, 1.0)
        d = (1 - eta) * d + eta * d * d
        if numero >= transitoire:
            cumul += math.log(abs(d.derivee) + 1e-300)
        x = d.valeur
    return cumul / iterations


for eta, commentaire in ((1.9, "converge"), (2.0, "pas encore arrivé"), (2.3, "cycle de 2"),
                         (2.5, "cycle de 4"), (2.57, "début du chaos"), (2.8, "chaos")):
    print(f"η = {eta:4.2f} : {lyapunov(eta):+.4f}   {commentaire}")

etas = np.linspace(1.5, 3.0, 1200)
x = np.full(etas.shape, 0.37)
points = []
for numero in range(1580):
    x = (1 - etas) * x + etas * x * x
    if numero >= 1500:
        points.append(x)
grille = np.linspace(1.5, 2.999, 250)
figure, (haut, bas) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
haut.plot(np.tile(etas, len(points)), np.concatenate(points), ",k", alpha=0.4)
haut.set_ylabel("valeurs visitées")
haut.set_title("Descente sur x²/2 - x³/3 : bifurcations et exposant de Lyapunov")
bas.plot(grille, [lyapunov(e, transitoire=500, iterations=1000) for e in grille], lw=1)
bas.axhline(0, color="gray", lw=1)
bas.set_ylim(-2, 1)
bas.set_xlabel("pas η")
bas.set_ylabel("exposant de Lyapunov")
enregistrer("bifurcation")


titre("Exercice 5.2 : ce n'est pas une coïncidence")
# Vérifier que x = A·u + 1, avec A = -(η+1)/η et r = η + 1, transforme la descente en
# suite logistique.
def ecarts_logistique(eta, iterations=50):
    r, a = eta + 1, -(eta + 1) / eta
    u, x = 0.37, a * 0.37 + 1
    ecarts = []
    for _ in range(iterations):
        u = r * u * (1 - u)
        x = (1 - eta) * x + eta * x * x
        ecarts.append(abs(x - (a * u + 1)))
    return np.array(ecarts)


for eta in (1.5, 2.3, 2.8):
    print(f"η = {eta} : écart maximal {ecarts_logistique(eta).max():.1e}")


titre("Essai personnel : prédire cet écart, et retrouver Feigenbaum")
ecarts = ecarts_logistique(2.8, 60)
pente = np.polyfit(np.arange(10, 60), np.log(ecarts[10:]), 1)[0]
print(f"croissance mesurée de l'écart : {pente:.2f} par pas | exposant de Lyapunov : {lyapunov(2.8):.2f}")


def retour(eta, periode):
    """Écart après `periode` pas en partant du minimum de l'application ; nul si le cycle y passe."""
    critique = (eta - 1) / (2 * eta)
    x = critique
    for _ in range(periode):
        x = (1 - eta) * x + eta * x * x
    return x - critique


def pas_superstable(periode, bas, haut):
    """Pas pour lequel le cycle passe par ce minimum, trouvé par dichotomie."""
    signe = retour(bas, periode)
    for _ in range(100):
        milieu = (bas + haut) / 2
        if retour(milieu, periode) * signe > 0:
            bas = milieu
        else:
            haut = milieu
    return (bas + haut) / 2


# Chaque pas est cherché près de l'endroit prévu par le rapport des deux écarts précédents.
seuils = [1.0, pas_superstable(2, 2.1, 2.4)]
rapport = 4.0
for rang in range(2, 9):
    saut = (seuils[-1] - seuils[-2]) / rapport
    seuils.append(pas_superstable(2**rang, seuils[-1] + 0.7 * saut, seuils[-1] + 1.3 * saut))
    rapport = (seuils[-2] - seuils[-3]) / (seuils[-1] - seuils[-2])
    print(f"période {2**rang:3d} : η = {seuils[-1]:.8f}   rapport des écarts {rapport:.4f}")

"""Chaque outil écrit à la main contre une référence ou une propriété exacte."""

import networkx as nx
import numpy as np
import pytest

from metagame import duaux
from metagame.duaux import Dual, evaluer, gradient
from metagame.dynamique import (
    exposant_de_lyapunov, facteur_anticipe, matrice_linearisee, pas_anticipe, pas_naif,
    population_suivante, pres_de_l_equilibre, pulsation_maximale, softmax, suivre,
)
from metagame.equilibre import (
    equilibre_exact, est_unique, exploitabilite, perte_carree, perte_softmax,
)
from metagame.jeu import combinaisons, matrice_de_gain, nommer
from metagame.marche import matrice_de_transition, pagerank, perplexite, simuler_un_joueur
from metagame.spectre import puissance_iteree_par_bloc, separer_hierarchie, tronquer
from metagame.types import table_des_types

PIERRE_FEUILLE_CISEAUX = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])


@pytest.fixture(scope="module")
def G():
    _, efficacite = table_des_types()
    return matrice_de_gain(efficacite)


def test_valeurs_singulieres_a_la_main(G):
    valeurs, _ = puissance_iteree_par_bloc(G, 6)
    reference = np.linalg.svd(G, compute_uv=False)
    assert np.allclose(valeurs, reference[:6], rtol=1e-10)


def test_eckart_young(G):
    U, S, Vt = np.linalg.svd(G)
    erreur = np.linalg.norm(G - tronquer(U, S, Vt, 6))
    assert erreur == pytest.approx(np.linalg.norm(S[6:]))


def test_valeurs_singulieres_par_paires(G):
    S = np.linalg.svd(G, compute_uv=False)
    assert np.allclose(S[0:20:2], S[1:20:2])


def test_hierarchie_et_cycles_orthogonaux(G):
    _, H, C = separer_hierarchie(G)
    assert np.sum(H * C) == pytest.approx(0, abs=1e-8)
    assert np.sum(H**2) + np.sum(C**2) == pytest.approx(np.sum(G**2))


@pytest.mark.parametrize("temperature", [0.01, 1.0, 3.0])
def test_transition_stochastique_meme_avec_un_puits(temperature):
    _, efficacite = table_des_types("gen1")
    G1 = matrice_de_gain(efficacite)
    assert G1.min(axis=1).max() == 0  # Eau/Dragon n'a aucun prédateur en génération 1
    P = matrice_de_transition(G1, temperature)
    assert np.allclose(P.sum(axis=1), 1)
    assert P.min() >= 0


def test_transition_va_vers_le_vainqueur():
    P = matrice_de_transition(PIERRE_FEUILLE_CISEAUX)
    assert P[0, 1] == 1  # la feuille bat la pierre : le joueur de pierre adopte la feuille


def test_pagerank_contre_networkx(G):
    P = matrice_de_transition(G)
    rangs, _ = pagerank(P)
    graphe = nx.from_numpy_array(P, create_using=nx.DiGraph)
    reference = nx.pagerank(graphe, alpha=0.85, tol=1e-13, max_iter=1000)
    assert np.allclose(rangs, list(reference.values()), atol=1e-11)


def test_simulation_d_un_joueur():
    # Un graphe à trois états, assez petit pour que 100 000 tours suffisent.
    P = np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.9, 0.1, 0.0]])
    rangs, _ = pagerank(P)
    assert np.allclose(simuler_un_joueur(P, 0.85, 100_000), rangs, atol=0.01)


def test_perplexite():
    assert perplexite(np.ones(8) / 8) == pytest.approx(8)
    assert perplexite(np.array([1.0, 0.0])) == pytest.approx(1)


def test_operations_duales():
    x = np.array([0.7, 1.3, 2.1])
    d = Dual(x, np.eye(3))
    # Chaque composante ne dépend que de sa variable : la dérivée est diagonale.
    assert np.allclose((d - 1.0).derivee, np.eye(3))
    assert np.allclose((d * 3.0).derivee, 3 * np.eye(3))
    assert np.allclose((d * d).derivee, np.diag(2 * x))
    assert np.allclose((d / (d * d)).derivee, np.diag(-1 / x**2))
    assert np.allclose(duaux.exp(d).derivee, np.diag(np.exp(x)))
    assert np.allclose(duaux.partie_positive(d - 1.0).derivee, np.diag([0, 1, 1]))
    assert np.allclose(duaux.somme(d * d).derivee, 2 * x)
    M = np.arange(6.0).reshape(2, 3)
    assert np.allclose(duaux.multiplier(M, d).derivee, M)


@pytest.mark.parametrize("perte", [perte_softmax, perte_carree])
def test_gradient_contre_differences_finies(G, perte):
    theta = 1 + 0.3 * np.random.default_rng(0).normal(size=len(G))
    _, automatique = gradient(theta, perte, G)
    h = 1e-6
    for i in range(0, len(G), 10):
        decalage = np.zeros(len(G))
        decalage[i] = h
        finie = (evaluer(theta + decalage, perte, G) - evaluer(theta - decalage, perte, G)) / (2 * h)
        assert automatique[i] == pytest.approx(finie, abs=1e-7)


def test_matrice_linearisee(G):
    # M e doit être le changement de G softmax(theta) pour un petit écart e.
    aleatoire = np.random.default_rng(1)
    theta, e = aleatoire.normal(size=len(G)), 1e-6 * aleatoire.normal(size=len(G))
    changement = G @ (softmax(theta + e) - softmax(theta - e)) / 2
    assert np.allclose(matrice_linearisee(G, softmax(theta)) @ e, changement, atol=1e-12)


def test_equilibre_de_pierre_feuille_ciseaux():
    assert np.allclose(equilibre_exact(PIERRE_FEUILLE_CISEAUX), 1 / 3)
    assert est_unique(PIERRE_FEUILLE_CISEAUX, np.ones(3) / 3)


def test_equilibre_non_unique_detecte():
    assert not est_unique(np.zeros((2, 2)), np.array([1.0, 0.0]))  # l'autre choix ne perd pas
    assert not est_unique(np.zeros((2, 2)), np.array([0.5, 0.5]))  # tout mélange convient


@pytest.mark.parametrize("epoque", ["gen1", "gen2-5", "gen6+"])
def test_equilibre_inexploitable(epoque):
    _, efficacite = table_des_types(epoque)
    G = matrice_de_gain(efficacite)
    p = equilibre_exact(G)
    assert p.min() >= 0
    assert p.sum() == pytest.approx(1)
    assert exploitabilite(G, p) < 1e-7


def test_generation_1_a_une_combinaison_imbattable():
    noms, efficacite = table_des_types("gen1")
    G1 = matrice_de_gain(efficacite)
    combos = [nommer(noms, c) for c in combinaisons(len(noms))]
    seule = np.zeros(len(G1))
    seule[combos.index("Eau/Dragon")] = 1
    assert exploitabilite(G1, seule) == 0  # la jouer seule est déjà un équilibre
    assert not est_unique(G1, seule)


def test_valeurs_propres_imaginaires(G):
    p = equilibre_exact(G)
    valeurs_propres = np.linalg.eigvals(matrice_linearisee(G, p))
    assert np.abs(valeurs_propres.real).max() < 1e-6


def test_seuil_theorique():
    assert facteur_anticipe(0.99, 1.0) < 1 < facteur_anticipe(1.01, 1.0)


def test_dynamiques_de_part_et_d_autre_du_seuil():
    p = np.ones(3) / 3
    seuil = 1 / pulsation_maximale(PIERRE_FEUILLE_CISEAUX, p)
    depart = np.array([1e-3, 0.0, 0.0])

    def distance_finale(pas, eta):
        trajet = suivre(pas, PIERRE_FEUILLE_CISEAUX, depart, eta, 3000)
        return np.abs(trajet[-1] - p).sum()

    distance_initiale = np.abs(softmax(depart) - p).sum()
    assert distance_finale(pas_anticipe, 0.98 * seuil) < 1e-3 * distance_initiale
    assert distance_finale(pas_anticipe, 1.02 * seuil) > 10 * distance_initiale
    assert distance_finale(pas_naif, 0.1 * seuil) > 10 * distance_initiale


def test_deux_ecritures_du_meme_pas(G):
    theta = np.random.default_rng(2).normal(size=len(G))
    assert np.allclose(population_suivante(G, softmax(theta), 2.0), softmax(pas_anticipe(G, theta, 2.0)))


def test_lyapunov_retrouve_le_facteur_theorique():
    # Sous le seuil, l'écart se contracte du facteur connu : l'exposant est son logarithme.
    p = np.ones(3) / 3
    omega = pulsation_maximale(PIERRE_FEUILLE_CISEAUX, p)
    eta = 0.5 / omega
    mesure = exposant_de_lyapunov(PIERRE_FEUILLE_CISEAUX, softmax(pres_de_l_equilibre(p)), eta, 100, 200)
    assert mesure == pytest.approx(np.log(facteur_anticipe(eta, omega)), abs=0.01)

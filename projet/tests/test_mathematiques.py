"""Chaque outil écrit à la main contre une référence ou une propriété exacte."""

import networkx as nx
import numpy as np
import pytest

from metagame import duaux
from metagame.duaux import Dual, derivee_directionnelle, gradient
from metagame.dynamique import (
    facteur_anticipe, jacobienne_des_gains, pas_anticipe, pas_naif, pulsations, softmax, suivre,
)
from metagame.equilibre import (
    equilibre_exact, equilibre_le_plus_varie, est_unique, exploitabilite, perte, perte_carree,
)
from metagame.jeu import matrice_de_gain
from metagame.marche import matrice_de_transition, pagerank, perplexite
from metagame.spectre import iteration_orthogonale, separer_hierarchie, tronquer
from metagame.types import table_des_types

PIERRE_FEUILLE_CISEAUX = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])


@pytest.fixture(scope="module")
def G():
    return matrice_de_gain(table_des_types()[1])


def test_svd_a_la_main(G):
    U, S, Vt, _ = iteration_orthogonale(G, 6)
    reference = np.linalg.svd(G, compute_uv=False)
    assert np.allclose(S, reference[:6], rtol=1e-10)
    # Eckart-Young : l'erreur de troncature est la norme des valeurs jetées.
    assert np.linalg.norm(G - tronquer(U, S, Vt, 6)) == pytest.approx(np.linalg.norm(reference[6:]), rel=1e-8)


def test_valeurs_singulieres_par_paires(G):
    S = np.linalg.svd(G, compute_uv=False)
    assert np.allclose(S[0:20:2], S[1:20:2])


def test_hierarchie_et_cycles_orthogonaux(G):
    _, H, C = separer_hierarchie(G)
    assert np.sum(H * C) == pytest.approx(0, abs=1e-8)
    assert np.sum(H**2) + np.sum(C**2) == pytest.approx(np.sum(G**2))


def test_transition_stochastique_meme_avec_un_puits():
    G1 = matrice_de_gain(table_des_types("gen1")[1])
    assert np.any(np.all(G1 >= 0, axis=1)), "Eau/Dragon n'a pas de prédateur en génération 1"
    for temperature in (0.01, 1.0, 3.0):
        P = matrice_de_transition(G1, temperature)
        assert np.allclose(P.sum(axis=1), 1) and P.min() >= 0


def test_transition_va_vers_le_vainqueur():
    P = matrice_de_transition(PIERRE_FEUILLE_CISEAUX)
    assert P[0, 1] == 1  # la feuille bat la pierre : le joueur de pierre adopte la feuille


def test_pagerank_contre_networkx(G):
    P = matrice_de_transition(G)
    reference = nx.pagerank(nx.from_numpy_array(P, create_using=nx.DiGraph), alpha=0.85, tol=1e-13, max_iter=1000)
    assert np.allclose(pagerank(P)[0], list(reference.values()), atol=1e-11)


def test_perplexite():
    assert perplexite(np.ones(8) / 8) == pytest.approx(8)
    assert perplexite(np.array([1.0, 0.0])) == pytest.approx(1)


def test_operations_duales():
    x = np.array([0.7, 1.3, 2.1])
    d = Dual(x, np.eye(3))
    cas = [
        (3 - d, -np.ones(3)), (d * d, 2 * x), (d / 2.0, np.full(3, 0.5)), (d / (d * d), -1 / x**2),
        (duaux.exp(-d), -np.exp(-x)), (duaux.partie_positive(d - 1.0), np.array([0.0, 1.0, 1.0])),
    ]
    for resultat, attendu in cas:
        assert np.allclose(resultat.derivee, np.diag(attendu))
    M = np.arange(6.0).reshape(2, 3)
    assert np.allclose((M @ d).derivee, M)


@pytest.mark.parametrize("fabrique", [perte, perte_carree])
def test_gradient_contre_differences_finies(G, fabrique):
    theta = 1 + 0.3 * np.random.default_rng(0).normal(size=len(G))
    _, automatique = gradient(fabrique(G), theta)
    h = 1e-6
    finies = [(fabrique(G)(theta + h * e) - fabrique(G)(theta - h * e)) / (2 * h) for e in np.eye(len(G))]
    assert np.allclose(automatique, finies, atol=1e-7)


def test_jacobienne_par_duaux(G):
    theta = np.random.default_rng(1).normal(size=len(G))
    direction = np.random.default_rng(2).normal(size=len(G))
    _, derivee = derivee_directionnelle(lambda t: G @ softmax(t), theta, direction)
    assert np.allclose(derivee, jacobienne_des_gains(G, softmax(theta)) @ direction)


def test_equilibre_de_pierre_feuille_ciseaux():
    assert np.allclose(equilibre_exact(PIERRE_FEUILLE_CISEAUX), 1 / 3)
    assert est_unique(PIERRE_FEUILLE_CISEAUX, np.ones(3) / 3)


@pytest.mark.parametrize("epoque", ["gen1", "gen2-5", "gen6+"])
def test_equilibre_inexploitable(epoque):
    G = matrice_de_gain(table_des_types(epoque)[1])
    premier, varie = equilibre_exact(G), equilibre_le_plus_varie(G)
    for p in (premier, varie):
        assert p.min() >= 0 and p.sum() == pytest.approx(1)
        assert exploitabilite(G, p) < 1e-7
    assert perplexite(varie) >= perplexite(premier) - 1e-6


def test_equilibre_non_unique_detecte():
    assert not est_unique(np.zeros((2, 2)), np.array([1.0, 0.0]))


def test_pulsations_sont_les_valeurs_propres(G):
    p = equilibre_exact(G)
    propres = np.linalg.eigvals(jacobienne_des_gains(G, p))
    assert pulsations(G, p)[0] == pytest.approx(np.abs(propres).max(), rel=1e-6)


def test_seuil_theorique():
    assert facteur_anticipe(0.99, 1.0) < 1 < facteur_anticipe(1.01, 1.0)


def test_dynamiques_de_part_et_d_autre_du_seuil():
    p = np.ones(3) / 3
    seuil = 1 / pulsations(PIERRE_FEUILLE_CISEAUX, p)[0]
    depart = np.array([1e-3, 0.0, 0.0])

    def distance(pas, eta, tours=3000):
        return np.abs(suivre(pas, PIERRE_FEUILLE_CISEAUX, depart, eta, tours)[-1] - p).sum()

    initiale = np.abs(softmax(depart) - p).sum()
    assert distance(pas_anticipe, 0.98 * seuil) < 1e-3 * initiale
    assert distance(pas_anticipe, 1.02 * seuil) > 10 * initiale
    assert distance(pas_naif, 0.1 * seuil) > 10 * initiale

# Modélisations mathématiques (R5.Real.12)

Rendu du module de Christophe Guyeux, BUT informatique 3e année.

- **Auteur** : Ethan Rietz
- **Groupe** : _à compléter_
- **Travail** : individuel _(à corriger si besoin)_

Le dépôt contient deux parties distinctes.

| Répertoire | Contenu |
|---|---|
| [`tp/`](tp) | Solutions des trois TP, un carnet par séance, déjà exécutés |
| [`projet/`](projet) | Projet personnel : *Existe-t-il un meilleur type Pokémon ?* ([présentation et résultats](projet/README.md)) |

## Les TP

Tous les exercices sont traités, avec une réponse rédigée. Les sections « Essai personnel » vont au-delà de l'énoncé.

| Carnet | Exercices | Essais personnels |
|---|---|---|
| [TP1](tp/tp1_matrice_svd.ipynb) | 1.1 à 6.2 | énergie d'une image centrée ; la SVD contre 401 concurrentes de même rang ; la SVD contre les cosinus de JPEG à budget égal ; bruit qui noie la structure ; cas où la puissance itérée est lente |
| [TP2](tp/tp2_marche_aleatoire.ipynb) | 1.1 à 5.2 | vitesse d'oubli prédite par la deuxième valeur propre ; puits réparé et comparé à networkx ; saut personnalisé ; modèles de langue mesurés sur du texte jamais vu |
| [TP3](tp/tp3_gradient_bifurcation.ipynb) | 1.1 à 5.2 | dérivée par pas complexe ; pourquoi le pas 2e-3 ne converge pas sur Rosenbrock ; inertie et conditionnement ; exposant de Lyapunov ; constante de Feigenbaum |

## Installation

Python 3.11 ou plus récent.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)      source .venv/bin/activate   (Linux, macOS)
pip install -r requirements.txt
```

- Ouvrir les TP : `jupyter notebook tp`
- Lancer le projet : `python projet/lancer_tout.py` (environ 40 secondes)
- Lancer les tests : `python -m pytest projet/tests`

## Usage de l'intelligence artificielle

L'assistant Claude Code (Anthropic) a été utilisé, et largement : il a rédigé le code, les carnets de TP, les commentaires et la documentation, et proposé le sujet du projet.

**Vérifications automatiques, faites par l'assistant :** les carnets et les études ont été exécutés de bout en bout ; les résultats des TP ont été comparés aux « résultats attendus » du site ; les outils écrits à la main sont testés contre numpy, scipy, networkx ou une propriété exacte ; la table des types est comparée à celle de PokeAPI.

**Vérifications faites par moi-même :** _à compléter avant l'envoi_

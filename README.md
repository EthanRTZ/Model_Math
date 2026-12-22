# Modélisations mathématiques (R5.Real.12)

Rendu du module de Christophe Guyeux, BUT informatique 3e année.

- **Auteur** : Ethan Rietz
- **Travail** : individuel

Le dépôt contient deux parties distinctes.

| Répertoire | Contenu |
|---|---|
| [`tp/`](tp) | Solutions des trois TP : pour chacun, un script `.py` et un `.txt` avec les réponses |
| [`projet/`](projet) | Projet personnel : *Existe-t-il un meilleur type Pokémon ?* ([présentation et résultats](projet/README.md)) |

## Les TP

Tous les exercices sont traités. Pour chaque TP :

- le fichier `.py` contient le code, à exécuter directement ;
- le fichier `.txt` reprend chaque question, les résultats affichés et la réponse rédigée ;
- les graphiques sont enregistrés dans [`tp/figures/`](tp/figures).

Les parties « Essai personnel » vont au-delà de l'énoncé.

| TP | Exercices | Essais personnels |
|---|---|---|
| TP1 : [code](tp/tp1_matrice_svd.py), [réponses](tp/tp1_matrice_svd.txt) | 1.1 à 6.2 | énergie d'une image centrée ; la SVD contre 401 concurrentes de même rang ; la SVD contre les cosinus de JPEG à budget égal ; bruit qui noie la structure ; cas où la puissance itérée est lente |
| TP2 : [code](tp/tp2_marche_aleatoire.py), [réponses](tp/tp2_marche_aleatoire.txt) | 1.1 à 5.2 | vitesse d'oubli prédite par la deuxième valeur propre ; puits réparé et comparé à networkx ; saut personnalisé ; modèles de langue mesurés sur du texte jamais vu |
| TP3 : [code](tp/tp3_gradient_bifurcation.py), [réponses](tp/tp3_gradient_bifurcation.txt) | 1.1 à 5.2 | dérivée par pas complexe ; pourquoi le pas 2e-3 ne converge pas sur Rosenbrock ; inertie et conditionnement ; exposant de Lyapunov ; constante de Feigenbaum |

## Installation

Python 3.11 ou plus récent.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)      source .venv/bin/activate   (Linux, macOS)
pip install -r requirements.txt
```

- Lancer un TP : `python tp/tp1_matrice_svd.py` (quelques secondes)
- Lancer le projet : `python projet/lancer_tout.py` (environ 30 secondes)
- Lancer les tests : `python -m pytest projet/tests`

## Usage de l'intelligence artificielle

J'ai réalisé ce travail assisté de Claude Code (Anthropic), en vérifiant étape par étape les réalisations et leur bon fonctionnement.

- **Pour quoi :** écrire le code, rédiger les réponses des TP et la documentation, proposer le sujet du projet.
- **Contrôles automatiques :** les scripts des TP et les études s'exécutent de bout en bout ; les résultats des TP sont comparés aux « résultats attendus » du site ; les outils écrits à la main sont testés contre numpy, scipy, networkx ou une propriété exacte ; la table des types est comparée à celle de PokeAPI.

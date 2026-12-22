# Existe-t-il un meilleur type Pokémon ?

Dans Pokémon, chaque attaque a un type (Feu, Eau...) et une table dit si elle est efficace contre le type d'en face. Tous les joueurs débattent du « meilleur type ». Ce projet prend la question au sérieux : **la table des types est une matrice, donc on peut la décomposer, y faire marcher des joueurs au hasard, et les faire apprendre.**

**Réponse courte : non.** Une hiérarchie des types n'explique que 7 % du jeu ; le reste est un enchevêtrement de cycles. L'équilibre mélange 19 combinaisons de types (mais en génération 1, il y avait bien un choix imbattable). Et une population qui apprend trop vite ne le trouve jamais : elle devient chaotique, au-delà d'un pas qu'on peut calculer à l'avance.

## Lancer

Après l'installation décrite dans le [README principal](../README.md) :

```
python projet/lancer_tout.py              les sept études, environ 30 s
python projet/etudes/etude4_chaos.py      une seule étude
python -m pytest projet/tests             les 36 tests, quelques secondes
```

Les nombres cités ci-dessous sont dans [`resultats/`](resultats), les images dans [`figures/`](figures). Aucun téléchargement n'est nécessaire.

## Le modèle

Un Pokémon a un ou deux types, soit 171 combinaisons avec les 18 types actuels. `D[i, j]` est le meilleur multiplicateur de dégâts que `i` inflige à `j` avec une attaque de l'un de ses types. Le gain est `G[i, j] = D[i, j] - D[j, i]` : positif si `i` a l'avantage. `G` est antisymétrique, puisque ce que l'un gagne, l'autre le perd. Tout le projet porte sur cette seule matrice.

| Module | Rôle | Séance |
|---|---|---|
| `metagame/types.py`, `jeu.py` | table des types à trois époques, matrice `G` | |
| `metagame/spectre.py` | valeurs singulières à la main, hiérarchie et cycles | TP1 |
| `metagame/marche.py` | matrice de transition, PageRank, perplexité, simulation | TP2 |
| `metagame/duaux.py` | nombres duaux vectoriels | TP3 |
| `metagame/dynamique.py` | apprentissage, seuil de pas, exposant de Lyapunov | TP3 |
| `metagame/equilibre.py` | équilibre exact, unicité, pertes à minimiser | TP3 |

## Étude 1. Des types forts, ou des cycles ?

On sépare `G` en deux morceaux orthogonaux : une hiérarchie (`force_i - force_j`) et le reste, purement cyclique.

- La hiérarchie porte **6,7 %** de l'énergie. C'est plus que le hasard (1,2 % en mélangeant les duels), donc elle existe, mais elle est minuscule.
- Classer les types par force prédit le bon vainqueur dans 62 % des duels. Une seule paire de valeurs singulières fait mieux : 76 %. Avec 14 couches sur 171, on atteint 99 %.
- Sol/Acier a le meilleur gain moyen, et 35 combinaisons le battent quand même.

![Premier plan cyclique](figures/1_plan_cyclique.png)

Les valeurs singulières vont **par paires**, parce que `G` est antisymétrique. Chaque paire définit un plan où le jeu est un pierre-feuille-ciseaux continu. Le premier retrouve seul Plante > Eau > Feu > Plante.

Conséquence pratique : la puissance itérée du TP1 converge vers la bonne valeur, mais le vecteur obtenu dépend du tirage initial, puisque toutes les directions du plan se valent. Il faut itérer sur un bloc de vecteurs.

Le rang algébrique est 170 ; le rang *effectif*, celui qui dépasse ce que donnent des duels mélangés, est 12, soit six plans.

![Spectre](figures/1_spectre.png)

## Étude 2. Et si chacun copie ce qui l'a battu ?

Un joueur battu adopte une combinaison qui le bat ; une fois sur sept environ, il change au hasard. C'est exactement PageRank, où « citer » veut dire « perdre contre ».

Trois calculs indépendants concordent : le nôtre, networkx (écart 6e-14), et un joueur simulé pendant 200 000 tours (écart égal au bruit d'échantillonnage).

La population reste très étalée : même la favorite, Eau/Sol, ne dépasse pas 1,1 %. La *température* du TP2 change cela. Quand chacun ne copie plus que son pire ennemi, la variété tombe de 164 à 97 combinaisons effectives, et la convergence ralentit comme le prédit la deuxième valeur propre.

![Convergence](figures/2_convergence.png)

Mais **imiter ne mène pas à l'équilibre**. À toutes les températures, un contre bien choisi gagne au moins 0,42 contre cette population. Copier le vainqueur d'hier, ce n'est pas répondre à la population d'aujourd'hui.

## Étude 3. L'équilibre, et une paramétrisation qui échoue

L'équilibre de Nash est la population contre laquelle aucune combinaison ne gagne. Il est ici unique et mélange 19 combinaisons.

![Équilibre](figures/3_equilibre.png)

- **Être fort en moyenne n'est pas être utile.** Sol/Fée a l'un des meilleurs gains moyens (+0,42) et n'est joué qu'à 0,3 % ; Spectre/Ténèbres, bien plus faible (+0,09), l'est à 6,6 %.
- Normal et Insecte n'y figurent pas, mais ce point dépend de la règle de gain (voir plus bas).

On cherche aussi cet équilibre par descente, avec des gradients calculés par nos nombres duaux (exacts à 5e-16 près, contre 6e-9 pour les différences finies).

**Ce qui n'a pas marché.** L'idée naturelle, `p = softmax(theta)`, plafonne. Avec le même optimiseur, 1000 appels et 10 départs différents, `p = theta² / somme(theta²)` donne une erreur médiane environ 230 fois plus faible (2,1e-5 contre 4,9e-3), et son pire départ bat le meilleur de softmax. L'explication : 152 combinaisons sur 171 doivent avoir une part *nulle*. Softmax ne l'atteint qu'à l'infini, et son gradient s'éteint en chemin ; le carré l'atteint en zéro.

## Étude 4. Le pas au-delà duquel on n'apprend plus

C'est le cœur du projet, et l'endroit où les TP1 et TP3 se rejoignent. Chaque combinaison a un score, la population joue `softmax(scores)`, et l'on compare deux façons d'apprendre :

- **naïve** : `theta <- theta + η G p`, on répond à la population actuelle ;
- **anticipée** (extragradient) : on répond à la population telle qu'elle sera au prochain pas.

Au TP3, la courbure est positive et le seuil est `η < 2/L`. Ici il n'y a pas de courbure : autour de l'équilibre, les valeurs propres sont *imaginaires pures*, `±iω`. La population ne descend pas, elle tourne. Un pas multiplie donc l'écart à l'équilibre par :

| Apprentissage | Facteur par pas | Conséquence |
|---|---|---|
| naïf | `√(1 + η²ω²)` | toujours > 1 : **aucun pas ne convient** |
| anticipé | `√((1 - η²ω²)² + η²ω²)` | < 1 si et seulement si `η < 1/ω` |

Le seuil est donc `η* = 1/ω₁`, où `±iω₁` est la plus grande valeur propre de `G (diag(p) - p pᵀ)`, qui décrit le jeu tout près de l'équilibre `p`.

**Prédit : 2,5579. Mesuré sur le jeu complet, non linéaire : entre 2,5557 et 2,5586.** La dichotomie part de l'intervalle [1 ; 4], sans utiliser la prédiction.

![Bifurcation](figures/4_bifurcation.png)

Au-delà, rien n'explose. La population tourne d'abord autour de l'équilibre de façon régulière, puis devient chaotique entre 1,08 et 1,12 η\*. La route diffère de celle du TP3 : pas de doublements de période, mais une rotation qui s'élargit puis se brise, comme on peut s'y attendre avec des valeurs propres complexes. L'exposant de Lyapunov se mesure en suivant deux populations distantes de 1e-8 et en notant de combien elles s'écartent à chaque pas.

**Une erreur instructive.** La première mesure du seuil donnait 3,30 au lieu de 2,56, et la deuxième 2,85. La prédiction était juste, c'est le détecteur qui était faux : il comparait l'agitation finale à celle du milieu du trajet, puis à celle des 300 premiers pas. Or, au-dessus du seuil, elle a déjà saturé à ces moments-là et ne « croît » plus. Il faut comparer aux 10 premiers pas. Le code tournait et affichait des nombres plausibles ; seul le désaccord avec la théorie l'a trahi.

## Étude 5. Les refontes du jeu ont-elles servi ?

La table a changé en générations 2 et 6. On mesure la variété à l'équilibre par la perplexité du TP2, c'est-à-dire le nombre effectif de combinaisons jouées.

![Époques](figures/5_epoques.png)

| | gen 1 | gen 2-5 | gen 6+ |
|---|---|---|---|
| gain par différence | 1 choix suffit | 13,5 | 15,7 |
| gain par logarithme | 1 choix suffit | 17,1 | 17,4 |

**En génération 1, un meilleur choix existait : Eau/Dragon.** Aucune combinaison ne le bat, donc le jouer seul est déjà un équilibre. Il en existe d'autres, mais rien n'oblige à varier. Depuis la génération 2, plus rien n'est imbattable, et l'équilibre, unique, oblige à mélanger. La refonte de la génération 6 ajoute encore un peu de variété.

On a aussi essayé les 972 façons de changer une seule case de la table actuelle (18 sont écartées, car elles créent plusieurs équilibres et la variété n'y est plus définie).

- La plus favorable rendrait Normal insensible à Sol : la variété passe à 20,5.
- Les pires rendent Sol ou Eau insensible à Plante : elle tombe à 6,0.

## Étude 7. Et si les doubles types n'existaient pas ?

On garde la même table, mais chaque Pokémon n'a plus qu'un type : 18 choix au lieu de 171.

![Sans doubles types](figures/7_sans_doubles_types.png)

- **Il n'y a toujours pas de meilleur type.** L'équilibre mélange 13 types sur 18, Eau en tête avec 16 %.
- **Cinq types disparaissent** : Normal, Combat, Psy, Insecte et Roche. Trois d'entre eux ne doivent leur place dans le vrai jeu qu'à un partenaire : Combat/Psy et Plante/Roche. Normal, lui, ne bat aucun type ; parmi les types encore joués, seul Acier le bat, et cela suffit à l'exclure.
- **Ce sont les doubles types qui créent la hiérarchie.** Avec eux, elle pèse cinq fois plus que dans des duels tirés au hasard (6,7 % contre 1,2 %). Sans eux, trois fois moins (3,5 % contre 11,4 %) : la table de base est plus proche d'un pur pierre-feuille-ciseaux que le hasard ne le serait.

Le piège ici était de comparer directement 6,7 % et 3,5 %. Le hasard seul donne environ 2/n de hiérarchie pour n choix, donc beaucoup plus dans un petit jeu ; chaque part doit être lue face à son propre hasard.

Le seuil de pas reste prévisible : 2,2570 prédit, entre 2,2568 et 2,2598 mesuré.

## Ce qui résiste, et ce qui ne résiste pas

Le choix `G = D - Dᵀ` est arbitraire. Les conclusions principales ont donc été recalculées avec une seconde règle, qui compare les logarithmes des dégâts (études 5, 6 et 7).

| Conclusion | Tient avec l'autre règle ? |
|---|---|
| la hiérarchie pèse peu | oui : 9 % au lieu de 7 % |
| le seuil `1/ω₁` est exact | oui : la mesure tombe à moins de 0,1 % de la prédiction dans les 4 cas testés (2 règles, gen 2-5 et gen 6+) |
| imiter le vainqueur ne mène pas à l'équilibre | oui : la population reste battable de 0,41 à 0,53 |
| Eau/Dragon est imbattable en génération 1, et plus rien ne l'est ensuite | oui |
| la génération 6 augmente la variété | oui, mais à peine |
| les pires modifications sont celles qui affaiblissent Plante | oui |
| les doubles types créent la hiérarchie | oui : 9,3 % contre 1,2 % au hasard avec eux, 5,8 % contre 11,6 % sans eux |
| sans doubles types, cinq types disparaissent | **en partie** : oui pour Normal, Combat, Psy et Insecte ; pas forcément pour Roche, et Poison et Ténèbres s'y ajoutent |
| Normal et Insecte sont absents de l'équilibre | **non** : avec les logarithmes, les 18 types y figurent |
| la Fée seule, ou l'affaiblissement de l'Acier seul, augmente la variété | **non** : elle la réduit, seule leur combinaison l'augmente |
| le palmarès des meilleures modifications | **en partie** : trois des six premières deviennent défavorables |

Autres limites :

- Le modèle ignore statistiques, talents, attaques hors type et équipes de six. Il parle de la *table des types*, pas du jeu compétitif réel.
- Les 171 combinaisons sont supposées disponibles à parts égales, même celles qu'aucun Pokémon ne porte.
- Le seuil `η*` décrit le voisinage de l'équilibre. Il ne dit pas combien de temps il faut pour y arriver de loin.

## Sources

- Table des types : règles du jeu, vérifiées contre [PokeAPI](https://pokeapi.co) (relevé dans `tests/table_pokeapi.txt`).
- Méthodes : TP du module, https://cours.gclab.fr/modelisation/
- L'usage de l'IA est décrit dans le [README principal](../README.md).

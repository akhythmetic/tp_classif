TP4 : les arbres de décision
================
2025-2026

- [Exercice 1](#exercice-1)

------------------------------------------------------------------------

## Exercice 1

**1)** On s’intéresse de nouveau aux données sur la prostate. Charger
les données

``` r
prostate <- read.csv(file = "../data/prostate.csv",
                     sep = ";",
                     dec = ".",
                     header = TRUE)
```

Indiquons à `R`quelles sont les variables qualitatives.

**Apprendre un arbre**

**2)** Construire un arbre `tree.fit` avec la fonction `rpart` de la
library `rpart`

``` r
library(rpart)
tree.fit <- rpart(
  lymph ~ age + acid + radio + gravite + taille,
  data = prostate,
  method = "class" # cet attribut indique qu'on veut un arbre
  # Impurté
  # parms = list(split = "gini") # Par defaut -> gini
)
```

On affiche ensuite l’arbre obtenu.

``` r
# affichage de l'arborescence
par(xpd=NA)#sinon le texte est parfois rogné
plot(tree.fit)
text(tree.fit, digits=3)
```

![](TP4-Arbres_files/figure-gfm/unnamed-chunk-4-1.png)<!-- -->

``` r
#on peut afficher de l'information sur les partitions de cet arbre :
print(tree.fit,digits=3)
```

    ## n= 53 
    ## 
    ## node), split, n, loss, yval, (yprob)
    ##       * denotes terminal node
    ## 
    ## 1) root 53 20 0 (0.623 0.377)  
    ##   2) acid< 0.665 28  4 0 (0.857 0.143) *
    ##   3) acid>=0.665 25  9 1 (0.360 0.640)  
    ##     6) radio=0 16  7 0 (0.562 0.438) *
    ##     7) radio=1 9  0 1 (0.000 1.000) *

    nœud 1) racine  [n, erreurs, classe prédite, (proportion de 0, proportion de 1)]
    │
    ├── nœud 2) décision : acid < seuil  [n, erreurs, classe prédite, (p0, p1)] *
    │
    └── nœud 3) décision : acid >= seuil  [n, erreurs, classe prédite, (p0, p1)]
        │
        ├── nœud 6) décision : radio = 0  [n, erreurs, classe prédite, (p0, p1)] *
        │
        └── nœud 7) décision : radio = 1  [n, erreurs, classe prédite, (p0, p1)] *
        
    * Les feuilles

Pour obtenir cet arbre, certains critères renseignés dans
`rpart.control`contrôlent la manière dont on construit l’arbre.

Parmi les critères que l’on peut fixer, il y a le critère `cp` : le
critère de complexité qui est relié au paramètre $\alpha$ du critère de
complexité vu en cours. Automatiquement, la fonction `rpart` teste
différentes valeurs pour ce paramètre par validation croisée (par défaut
: une CV 10-folds). Voir e.g. la dernière réponse de ce lien pour plus
de détails sur la manière dont cela est fait :
(<https://stackoverflow.com/questions/27862280/tree-sizes-given-by-cp-table-in-rpart>)\[<https://stackoverflow.com/questions/27862280/tree-sizes-given-by-cp-table-in-rpart>\]

``` r
?rpart.control
```

    ## démarrage du serveur d'aide httpd ... fini

``` r
#valeurs de l'accuracy (relative) xerror pour chaque valeur de CV
printcp(tree.fit)
```

    ## 
    ## Classification tree:
    ## rpart(formula = lymph ~ age + acid + radio + gravite + taille, 
    ##     data = prostate, method = "class")
    ## 
    ## Variables actually used in tree construction:
    ## [1] acid  radio
    ## 
    ## Root node error: 20/53 = 0.37736
    ## 
    ## n= 53 
    ## 
    ##     CP nsplit rel error xerror    xstd
    ## 1 0.35      0      1.00   1.00 0.17644
    ## 2 0.10      1      0.65   0.95 0.17456
    ## 3 0.01      2      0.55   0.75 0.16397

``` r
plotcp(tree.fit)
```

![](TP4-Arbres_files/figure-gfm/unnamed-chunk-5-1.png)<!-- -->

``` r
#on peut choisir la valeur de CV qui minimise l'erreur relative xerror et élager l'arbre en fonction 

#On récupère le cp qui minimise l'erreur de CV
bestcp <- tree.fit$cptable[which.min(tree.fit$cptable[,"xerror"]), "CP"]

# On élague l'arbre avec ce cp (ici, le cp optimal est déjà à 0.01)
pruned_fit <- prune(tree.fit, cp = bestcp)

# 5. Visualisation (optionnelle)
par(xpd=NA)#sinon le texte est parfois rogné
plot(pruned_fit)
text(tree.fit, digits=3)
```

![](TP4-Arbres_files/figure-gfm/unnamed-chunk-5-2.png)<!-- -->

- $R_\alpha(T) = R(T) + \alpha \, |T|$ **(tree score) = mesure d’erreur
  +** $\alpha$ **\* nombre de feuille**
- $cp = \frac{\alpha}{R(T_{\text{racine}})}$ **(version normaliser de
  alpha)**
- $R(T)$ **mesure d’erreur d’un arbre**
- `nsplit` **nombre de decision dans l’arbre**
- `rel error` **= erreurs / erreurs de la racine.**
- pruned = élagué

| Terme | Rôle |
|----|----|
| $\alpha$ (ou `cp`) | hyperparamètre qui pénalise les arbres **avec beaucoup de feuilles** |
| `xerror` | score CV (erreur de test moyenne) associé à chaque valeur de `cp` |
| Choix final | le `cp` qui minimise `xerror` (ou règle du 1-SE) |

**3)** Prédire la classe prédite sur le jeu de données
d’apprentissage/validation grâce à la fonction `predict`

``` r
predict(tree.fit, newdata=prostate, type = "class") 
```

    ##  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 
    ##  0  0  0  0  0  0  0  0  0  0  0  0  0  1  0  0  0  0  0  0  0  0  0  0  1  0 
    ## 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 
    ##  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  1  1  1  0  1  0  0  0  0  1  1 
    ## 53 
    ##  1 
    ## Levels: 0 1

``` r
#on peut aussi renvoyer la probabilité d'appartenir à la classe prédite
predict(tree.fit, newdata=prostate, type = "prob") 
```

    ##            0         1
    ## 1  0.8571429 0.1428571
    ## 2  0.8571429 0.1428571
    ## 3  0.8571429 0.1428571
    ## 4  0.8571429 0.1428571
    ## 5  0.8571429 0.1428571
    ## 6  0.8571429 0.1428571
    ## 7  0.8571429 0.1428571
    ## 8  0.8571429 0.1428571
    ## 9  0.8571429 0.1428571
    ## 10 0.8571429 0.1428571
    ## 11 0.8571429 0.1428571
    ## 12 0.5625000 0.4375000
    ## 13 0.8571429 0.1428571
    ## 14 0.0000000 1.0000000
    ## 15 0.8571429 0.1428571
    ## 16 0.8571429 0.1428571
    ## 17 0.8571429 0.1428571
    ## 18 0.5625000 0.4375000
    ## 19 0.5625000 0.4375000
    ## 20 0.5625000 0.4375000
    ## 21 0.8571429 0.1428571
    ## 22 0.5625000 0.4375000
    ## 23 0.5625000 0.4375000
    ## 24 0.5625000 0.4375000
    ## 25 0.0000000 1.0000000
    ## 26 0.5625000 0.4375000
    ## 27 0.8571429 0.1428571
    ## 28 0.8571429 0.1428571
    ## 29 0.8571429 0.1428571
    ## 30 0.8571429 0.1428571
    ## 31 0.8571429 0.1428571
    ## 32 0.8571429 0.1428571
    ## 33 0.8571429 0.1428571
    ## 34 0.8571429 0.1428571
    ## 35 0.8571429 0.1428571
    ## 36 0.8571429 0.1428571
    ## 37 0.8571429 0.1428571
    ## 38 0.5625000 0.4375000
    ## 39 0.5625000 0.4375000
    ## 40 0.5625000 0.4375000
    ## 41 0.8571429 0.1428571
    ## 42 0.0000000 1.0000000
    ## 43 0.0000000 1.0000000
    ## 44 0.0000000 1.0000000
    ## 45 0.5625000 0.4375000
    ## 46 0.0000000 1.0000000
    ## 47 0.5625000 0.4375000
    ## 48 0.5625000 0.4375000
    ## 49 0.5625000 0.4375000
    ## 50 0.5625000 0.4375000
    ## 51 0.0000000 1.0000000
    ## 52 0.0000000 1.0000000
    ## 53 0.0000000 1.0000000

``` r
# predict(..., type = "matrix") : une ligne par individu, avec les infos de sa feuille
# col 1 : classe prédite (numéro) | col 2-3 : effectifs de chaque classe dans la feuille
# col 4-5 : probabilités de chaque classe | dernière col : proportion des données d'apprentissage dans la feuille
predict(tree.fit, newdata=prostate,type = "matrix")
```

    ##    [,1] [,2] [,3]      [,4]      [,5]      [,6]
    ## 1     1   24    4 0.8571429 0.1428571 0.5283019
    ## 2     1   24    4 0.8571429 0.1428571 0.5283019
    ## 3     1   24    4 0.8571429 0.1428571 0.5283019
    ## 4     1   24    4 0.8571429 0.1428571 0.5283019
    ## 5     1   24    4 0.8571429 0.1428571 0.5283019
    ## 6     1   24    4 0.8571429 0.1428571 0.5283019
    ## 7     1   24    4 0.8571429 0.1428571 0.5283019
    ## 8     1   24    4 0.8571429 0.1428571 0.5283019
    ## 9     1   24    4 0.8571429 0.1428571 0.5283019
    ## 10    1   24    4 0.8571429 0.1428571 0.5283019
    ## 11    1   24    4 0.8571429 0.1428571 0.5283019
    ## 12    1    9    7 0.5625000 0.4375000 0.3018868
    ## 13    1   24    4 0.8571429 0.1428571 0.5283019
    ## 14    2    0    9 0.0000000 1.0000000 0.1698113
    ## 15    1   24    4 0.8571429 0.1428571 0.5283019
    ## 16    1   24    4 0.8571429 0.1428571 0.5283019
    ## 17    1   24    4 0.8571429 0.1428571 0.5283019
    ## 18    1    9    7 0.5625000 0.4375000 0.3018868
    ## 19    1    9    7 0.5625000 0.4375000 0.3018868
    ## 20    1    9    7 0.5625000 0.4375000 0.3018868
    ## 21    1   24    4 0.8571429 0.1428571 0.5283019
    ## 22    1    9    7 0.5625000 0.4375000 0.3018868
    ## 23    1    9    7 0.5625000 0.4375000 0.3018868
    ## 24    1    9    7 0.5625000 0.4375000 0.3018868
    ## 25    2    0    9 0.0000000 1.0000000 0.1698113
    ## 26    1    9    7 0.5625000 0.4375000 0.3018868
    ## 27    1   24    4 0.8571429 0.1428571 0.5283019
    ## 28    1   24    4 0.8571429 0.1428571 0.5283019
    ## 29    1   24    4 0.8571429 0.1428571 0.5283019
    ## 30    1   24    4 0.8571429 0.1428571 0.5283019
    ## 31    1   24    4 0.8571429 0.1428571 0.5283019
    ## 32    1   24    4 0.8571429 0.1428571 0.5283019
    ## 33    1   24    4 0.8571429 0.1428571 0.5283019
    ## 34    1   24    4 0.8571429 0.1428571 0.5283019
    ## 35    1   24    4 0.8571429 0.1428571 0.5283019
    ## 36    1   24    4 0.8571429 0.1428571 0.5283019
    ## 37    1   24    4 0.8571429 0.1428571 0.5283019
    ## 38    1    9    7 0.5625000 0.4375000 0.3018868
    ## 39    1    9    7 0.5625000 0.4375000 0.3018868
    ## 40    1    9    7 0.5625000 0.4375000 0.3018868
    ## 41    1   24    4 0.8571429 0.1428571 0.5283019
    ## 42    2    0    9 0.0000000 1.0000000 0.1698113
    ## 43    2    0    9 0.0000000 1.0000000 0.1698113
    ## 44    2    0    9 0.0000000 1.0000000 0.1698113
    ## 45    1    9    7 0.5625000 0.4375000 0.3018868
    ## 46    2    0    9 0.0000000 1.0000000 0.1698113
    ## 47    1    9    7 0.5625000 0.4375000 0.3018868
    ## 48    1    9    7 0.5625000 0.4375000 0.3018868
    ## 49    1    9    7 0.5625000 0.4375000 0.3018868
    ## 50    1    9    7 0.5625000 0.4375000 0.3018868
    ## 51    2    0    9 0.0000000 1.0000000 0.1698113
    ## 52    2    0    9 0.0000000 1.0000000 0.1698113
    ## 53    2    0    9 0.0000000 1.0000000 0.1698113

**4)** Donner la matrice de confusion du modèle final (calculé sur le
jeu de données d’apprentissage/validation). Dans l’idéal, il faudrait
regarder les performances du modèle sur un jeu de données test. Mais le
jeu de départ est assez petit (53 observations)

``` r
y_hat <- predict(tree.fit, newdata=prostate, type = "class") 
table(prédit = y_hat, réel = prostate$lymph)
```

    ##       réel
    ## prédit  0  1
    ##      0 33 11
    ##      1  0  9

**5)** Quel est le nombre de faux positifs ? faux négatifs ?

> `FP` = 0
>
> `FN` = 11

**6)** Calculer plusieurs métriques d’évaluation du modèle : l’accuracy,
la précision, le rappel

``` r
matrice_de_confusion <- table(prédit = y_hat, réel = prostate$lymph)
TN= matrice_de_confusion[1,1]
FN= matrice_de_confusion[1,2]
FP= matrice_de_confusion[2,1]
TP= matrice_de_confusion[2,2]

# ---- ACCURACY ----
accuracy <- (TP+TN)/sum(matrice_de_confusion)
accuracy
```

    ## [1] 0.7924528

``` r
# ---- PRECISION ----
precision <- TP/(TP+FP)
precision
```

    ## [1] 1

``` r
# ---- RAPPEL ----
rappel <- TP/(TP+FN)
rappel
```

    ## [1] 0.45

**7)** Installer le package ‘rpart.plot’ et exécuter le code ci-dessous.
Que signifie chaque information mentionnée sur les noeuds de l’arbre
représenté avec la fonction ‘rpart.plot()’ ?

``` r
library(rpart.plot)
```

    ## Warning: le package 'rpart.plot' a été compilé avec la version R 4.5.3

``` r
rpart.plot(tree.fit)
```

![](TP4-Arbres_files/figure-gfm/unnamed-chunk-14-1.png)<!-- -->

TP 3 : la régression logistique
================
2025-2026

- [Exercice 1 - Données sur la
  prostate](#exercice-1---données-sur-la-prostate)
  - [Graphiques pour variables explicatives
    quantitatives](#graphiques-pour-variables-explicatives-quantitatives)
  - [Variables explicatives
    qualitatives](#variables-explicatives-qualitatives)
  - [Modèle logistique](#modèle-logistique)
  - [Prédictions, matrice de
    confusion](#prédictions-matrice-de-confusion)
  - [Courbe ROC et AUC](#courbe-roc-et-auc)

------------------------------------------------------------------------

``` r
#install.packages("dplyr")
library(dplyr)
library(ggplot2)
```

# Exercice 1 - Données sur la prostate

Les données concernent 53 patients atteints du cancer de la prostate.
Pour ces patients, on veut prédire l’atteinte du système lymphatique
(`lymph`, codée 1 si le système lymphatique est atteint, 0 sinon). Cette
atteinte conditionne le traitement du cancer et sa mesure directe
nécessite une intervention chirurgicale. On essaie donc de voir s’il est
possible de la prédire à partir de données facilement mesurables. Ces
données sont extraites de Collet (1991), voir aussi
[wikistat](https://www.math.univ-toulouse.fr/~besse/Wikistat/pdf/tp_reg_logit.pdf).
Les variables explicatives considérées sont les suivantes :

- `age` : âge du patient,
- `acid` : niveau de “serum acid phosphatase”,
- `radio` : résultat d’une analyse radiographique (0 : négatif, 1 :
  positif),
- `taille`: taille de la tumeur (0 : petite, 1 : grande),
- `gravite` résultat de la biopsie (0 : moins sérieux, 1 : sérieux).

**1)** Charger et explorer les données “prostate” (fichier .csv
disponible sous Moodle).

``` r
prostate <- read.csv(file = "data/prostate.csv",
                     sep = ";",
                     dec = ".",
                     header = TRUE)
glimpse(prostate)
```

    ## Rows: 53
    ## Columns: 6
    ## $ age     <int> 66, 68, 66, 56, 58, 60, 65, 60, 50, 49, 61, 58, 51, 67, 67, 51…
    ## $ acid    <dbl> 0.48, 0.56, 0.50, 0.52, 0.50, 0.49, 0.46, 0.62, 0.56, 0.55, 0.…
    ## $ radio   <int> 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,…
    ## $ taille  <int> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,…
    ## $ gravite <int> 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0,…
    ## $ lymph   <int> 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,…

Nous indiquons à `R` quelles sont les variables explicatives

``` r
prostate = mutate(prostate, radio = as.factor(radio))
prostate = mutate(prostate, taille = as.factor(taille))
prostate = mutate(prostate, gravite = as.factor(gravite))
prostate = mutate(prostate, lymph = as.factor(lymph))
glimpse(prostate)
```

    ## Rows: 53
    ## Columns: 6
    ## $ age     <int> 66, 68, 66, 56, 58, 60, 65, 60, 50, 49, 61, 58, 51, 67, 67, 51…
    ## $ acid    <dbl> 0.48, 0.56, 0.50, 0.52, 0.50, 0.49, 0.46, 0.62, 0.56, 0.55, 0.…
    ## $ radio   <fct> 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,…
    ## $ taille  <fct> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,…
    ## $ gravite <fct> 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0,…
    ## $ lymph   <fct> 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,…

## Graphiques pour variables explicatives quantitatives

**2)** Visualiser le lien entre la **variable cible** `lymph` et les
**variables quantitatives** avec des boxplots et, pour chaque graphique,
commenter : les deux variables semblent-t-elles liées ou non ?

``` r
#lymph et age
ggplot(prostate, aes(lymph,age))+
  geom_boxplot(aes(fill = lymph))
```

![](TP3-RegLog_files/figure-gfm/unnamed-chunk-2-1.png)<!-- -->

> Le boxplot montre des distributions de l’âge très proches entre les
> deux modalités de `lymph` (médianes voisines, boîtes qui se
> chevauchent presque entièrement). Il n’y a pas de lien visible entre
> `age` et `lymph`.

``` r
#lymph et acid
ggplot(prostate, aes(lymph,acid))+
  geom_boxplot(aes(fill = lymph))
```

![](TP3-RegLog_files/figure-gfm/unnamed-chunk-3-1.png)<!-- -->

> Il semble qu’il y ait un plus grand niveau d’`acid` lorsque le systême
> **lymphatique** est atteint (`lymph = 1)`.

**3)** Visualisons la distribution de la variable `acid`

``` r
ggplot(prostate, aes(acid)) +
  geom_histogram()
```

![](TP3-RegLog_files/figure-gfm/unnamed-chunk-4-1.png)<!-- -->

La loi est très dissymétrique, on préférera la transformer (passage au
log)

``` r
ggplot(prostate, aes(log(acid))) + geom_histogram()
```

![](TP3-RegLog_files/figure-gfm/unnamed-chunk-5-1.png)<!-- -->

Vérifier le lien entre la variable cible et la variable `acid` après sa
transformation log et commenter.

``` r
#lymph et log(acid)
ggplot(prostate, aes(lymph,log(acid)))+
  geom_boxplot(aes(fill = lymph))
```

![](TP3-RegLog_files/figure-gfm/unnamed-chunk-6-1.png)<!-- -->

> Le lien entre `lymph` et `acid` est encore plus fort.

## Variables explicatives qualitatives

Pour chaque variable qualitative,

**3)** Donner le tableau de contingence entre la variable cible et la
variable qualitative (revient à regarder la distribution empirique
conjointe) à l’aide de la fonction `table`. Puis étudier ce lien à
l’aide d’un test du $\chi^2$ d’indépendance (fonction `chisq.test`)

``` r
# lymph et radio
table(prostate$lymph,prostate$radio)
```

    ##    
    ##      0  1
    ##   0 29  4
    ##   1  9 11

``` r
# chi^2
# H0 : les deux variables sont indépendantes.
# p-value < 0,05 : on rejette H0, il y a un lien significatif.
# p-value ≥ 0,05 : on ne rejette pas H0, pas de lien mis en évidence.
chisq.test(prostate$lymph,prostate$radio)
```

    ## 
    ##  Pearson's Chi-squared test with Yates' continuity correction
    ## 
    ## data:  prostate$lymph and prostate$radio
    ## X-squared = 9.269, df = 1, p-value = 0.002331

``` r
# lymph et taille
table(prostate$lymph,prostate$taille)
```

    ##    
    ##      0  1
    ##   0 21 12
    ##   1  5 15

``` r
# chi^2
chisq.test(prostate$lymph,prostate$taille)
```

    ## 
    ##  Pearson's Chi-squared test with Yates' continuity correction
    ## 
    ## data:  prostate$lymph and prostate$taille
    ## X-squared = 5.9727, df = 1, p-value = 0.01453

``` r
# lymph et gravite
table(prostate$lymph,prostate$gravite)
```

    ##    
    ##      0  1
    ##   0 24  9
    ##   1  9 11

``` r
# chi^2
chisq.test(prostate$lymph,prostate$gravite)
```

    ## 
    ##  Pearson's Chi-squared test with Yates' continuity correction
    ## 
    ## data:  prostate$lymph and prostate$gravite
    ## X-squared = 2.98, df = 1, p-value = 0.0843

**4)** Que concluez-vous ?

> Les p-values associées à `acid` et à `taille` sont inférieures à α =
> 0,05, on rejette donc H0.

## Modèle logistique

**Apprendre un modèle logistique**

**5)** Apprendre un modèle avec la fonction `glm()` en utilisant
l’ensemble des variables disponibles (2 quantitatives et 3
qualitatives).

``` r
# ---- Ajustement du modèle ----
fit_logistic <- glm(
  lymph ~ age + log(acid) + radio + gravite + taille,
  family = "binomial", # lymph binaire -> loi binomiale (lien logit)
  data = prostate
)
```

**6)** Analyser le résulat avec la fonction summary().

N.B. : La fonction summary() donne notamment les p-values des tests de
Wald univariés sur les coefficients (H0 : $\beta_j$ = 0).

``` r
# ---- Résumé et odds ratios ----
summary(fit_logistic)
```

    ## 
    ## Call:
    ## glm(formula = lymph ~ age + log(acid) + radio + gravite + taille, 
    ##     family = "binomial", data = prostate)
    ## 
    ## Coefficients:
    ##             Estimate Std. Error z value Pr(>|z|)  
    ## (Intercept)  2.39107    3.53460   0.676   0.4987  
    ## age         -0.06266    0.05903  -1.061   0.2885  
    ## log(acid)    2.58494    1.19679   2.160   0.0308 *
    ## radio1       2.04541    0.82969   2.465   0.0137 *
    ## gravite1     0.84018    0.78902   1.065   0.2869  
    ## taille1      1.55508    0.78099   1.991   0.0465 *
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## (Dispersion parameter for binomial family taken to be 1)
    ## 
    ##     Null deviance: 70.252  on 52  degrees of freedom
    ## Residual deviance: 46.611  on 47  degrees of freedom
    ## AIC: 58.611
    ## 
    ## Number of Fisher Scoring iterations: 5

**7)** Quel commentaire pouvez-vous faire ?

> D’après le test de Wald, au seuil de 5 %, les variables `log(acid)` (p
> = 0,031), `radio` (p = 0,014) et `taille` (p = 0,047) ont un effet
> **significatif** sur la présence d’une atteinte ganglionnaire. Les
> variables `age` (p = 0,289) et `gravite` (p = 0,287) ne sont **pas
> significatives**.

**8)** Avez-vous des propositions pour améliorer ce modèle ?

> tester les interactions entre les varibles ?

## Prédictions, matrice de confusion

**Prédictions**

**9)** Utiliser la fonction predict pour renvoyer, pour tous les
individus, la valeur de probabilité prédite avec le modèle
‘fit_logistic’ appris ci-dessus.

``` r
# ---- Prédictions : proba ----
# probabilités estimées P(lymph = 1), via la sigmoïde
# type sert à spécifier sous quelle unité doit etre la sortie de predict
# "response" correspond à une proba [0;1]
p_hat <- predict(fit_logistic, type = "response")
```

**10)** Renvoyer ensuite les étiquettes prédites par le classifieur
(vous choisirez le seuil $\alpha$)

``` r
# ---- Prédictions : class ----
alpha <- 0.5
y_hat <- ifelse(p_hat > alpha, 1, 0) # classes prédites
```

**Matrice de confusion**

**11)** Donner la matrice de confusion

``` r
# Matrice de confusion
#          réel
# prédit     0    1
#      0    VN   FN
#      1    FP   VP
table(prédit = y_hat, réel = prostate$lymph)
```

    ##       réel
    ## prédit  0  1
    ##      0 30  6
    ##      1  3 14

**12)** Quel est le taux de faux positifs ? faux négatifs ?

> `FP = 3`
>
> `FN = 6`

**13)** Faire varier le seuil $\alpha$ utilisé pour la prédiction.
Expliquer le comportement de la matrice de confusion en fontion de ce
seuil.

``` r
alpha_list <- seq(0,1,0.1)
# matrice des classes prédites (0/1) : une ligne par patient, une colonne par seuil
y_hat_mat <- sapply(
  alpha_list,
  function(alpha) ifelse(p_hat > alpha, 1, 0)
)
colnames(y_hat_mat) <- paste0("seuil_", alpha_list)
# Matrice de confusion par seuil
lapply(
  # setNames : donne à chaque seuil son propre nom, pour que lapply() nomme les tables de la liste
  setNames(colnames(y_hat_mat), colnames(y_hat_mat)),
  function(nom) {
    table(prédit = y_hat_mat[, nom], réel = prostate$lymph)
  }
)
```

    ## $seuil_0
    ##       réel
    ## prédit  0  1
    ##      1 33 20
    ## 
    ## $seuil_0.1
    ##       réel
    ## prédit  0  1
    ##      0 12  0
    ##      1 21 20
    ## 
    ## $seuil_0.2
    ##       réel
    ## prédit  0  1
    ##      0 19  3
    ##      1 14 17
    ## 
    ## $seuil_0.3
    ##       réel
    ## prédit  0  1
    ##      0 23  4
    ##      1 10 16
    ## 
    ## $seuil_0.4
    ##       réel
    ## prédit  0  1
    ##      0 25  6
    ##      1  8 14
    ## 
    ## $seuil_0.5
    ##       réel
    ## prédit  0  1
    ##      0 30  6
    ##      1  3 14
    ## 
    ## $seuil_0.6
    ##       réel
    ## prédit  0  1
    ##      0 32  9
    ##      1  1 11
    ## 
    ## $seuil_0.7
    ##       réel
    ## prédit  0  1
    ##      0 32 10
    ##      1  1 10
    ## 
    ## $seuil_0.8
    ##       réel
    ## prédit  0  1
    ##      0 32 11
    ##      1  1  9
    ## 
    ## $seuil_0.9
    ##       réel
    ## prédit  0  1
    ##      0 33 15
    ##      1  0  5
    ## 
    ## $seuil_1
    ##       réel
    ## prédit  0  1
    ##      0 33 20

> Plus le seuil est bas plus il y a de prédiction positif. Et plus le
> seuil est haut plus il y a de prédiction négatif.

## Courbe ROC et AUC

``` r
#install.packages("ROCR")
library(ROCR)
```

    ## Warning: le package 'ROCR' a été compilé avec la version R 4.5.3

**14)** Tracer la courbe ROC et calculer l’AUC. Vous pourrez vous aider
de l’exemple donné sur [ce
site](http://www.duclert.org/r-apprentissage/courbes-ROC-R.php).

``` r
# ---- ROC ----
pred <- prediction(p_hat, prostate$lymph)
perf <- performance(pred, "tpr", "fpr")
plot(perf, col = "blue", lwd = 2,
     main = "Courbe ROC - Modèle logistique")
abline(a = 0, b = 1, col = "red", lty = 2)
```

![](TP3-RegLog_files/figure-gfm/unnamed-chunk-20-1.png)<!-- -->

``` r
# ---- AUC ----
auc <- performance(pred, "auc")
auc@y.values[[1]]
```

    ## [1] 0.8651515

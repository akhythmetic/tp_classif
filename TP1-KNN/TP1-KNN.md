TP 1 - La main à la pâte avec les KNN
================
2025-2026

- [A – Le jeu de données Pima Indians
  Diabetes](#a--le-jeu-de-données-pima-indians-diabetes)

------------------------------------------------------------------------

    ## Warning: le package 'mlbench' a été compilé avec la version R 4.5.3

    ## Warning: le package 'caret' a été compilé avec la version R 4.5.3

## A – Le jeu de données Pima Indians Diabetes

On s’intéresse ici à un problème de classification binaire : on cherche
à prédire si une personne souffre ou non du diabète sur la base de
variables médicales

1)  Comprendre comment est construit le jeu de données
    `PimaIndiansDiabetes`. Vous pourrez notamment utiliser l’aide de
    `R`.

``` r
?SynthDiabetes2 #variable à expliquer : diabetes
```

    ## démarrage du serveur d'aide httpd ... fini

``` r
summary(SynthDiabetes2) 
```

    ##     pregnant         glucose         pressure         triceps     
    ##  Min.   : 0.000   Min.   : 57.0   Min.   : 24.00   Min.   : 7.00  
    ##  1st Qu.: 1.000   1st Qu.:101.0   1st Qu.: 64.00   1st Qu.:22.00  
    ##  Median : 3.000   Median :119.0   Median : 72.00   Median :30.00  
    ##  Mean   : 4.585   Mean   :125.3   Mean   : 72.59   Mean   :29.46  
    ##  3rd Qu.: 7.000   3rd Qu.:144.5   3rd Qu.: 80.00   3rd Qu.:36.00  
    ##  Max.   :13.000   Max.   :199.0   Max.   :108.00   Max.   :63.00  
    ##                   NA's   :5       NA's   :35       NA's   :251    
    ##     insulin         mass          pedigree           age        diabetes 
    ##  Min.   : 14   Min.   :18.20   Min.   :0.0780   Min.   :21.00   neg:488  
    ##  1st Qu.: 76   1st Qu.:27.80   1st Qu.:0.2430   1st Qu.:24.00   pos:280  
    ##  Median :125   Median :32.80   Median :0.3670   Median :28.00            
    ##  Mean   :159   Mean   :32.87   Mean   :0.4792   Mean   :33.05            
    ##  3rd Qu.:194   3rd Qu.:36.95   3rd Qu.:0.6450   3rd Qu.:41.00            
    ##  Max.   :846   Max.   :59.40   Max.   :2.4200   Max.   :81.00            
    ##  NA's   :405   NA's   :13

``` r
## missingness pattern
colSums(is.na(SynthDiabetes2))
```

    ## pregnant  glucose pressure  triceps  insulin     mass pedigree      age 
    ##        0        5       35      251      405       13        0        0 
    ## diabetes 
    ##        0

``` r
head(SynthDiabetes2)
```

    ##   pregnant glucose pressure triceps insulin mass pedigree age diabetes
    ## 1        0     194       50      45      NA 28.5    0.240  28      neg
    ## 2        8     129       84      NA      NA 27.6    0.828  44      pos
    ## 3        2     132       72      42      NA 38.2    0.696  26      neg
    ## 4        6     184       62      NA      NA 24.7    0.192  39      neg
    ## 5        4     108       58      32      NA 31.6    0.178  22      neg
    ## 6       10     117       80      13      NA 30.1    0.383  58      pos

``` r
dataset <- na.omit(SynthDiabetes2) # enleve les lignes où y a des valeurs manquantes
?nrow
## missingness pattern
colSums(is.na(dataset))
```

    ## pregnant  glucose pressure  triceps  insulin     mass pedigree      age 
    ##        0        0        0        0        0        0        0        0 
    ## diabetes 
    ##        0

2)  Afficher un graphique bivarié avec en abscisse la variable
    `glucose`et en ordonnée la variable `pressure`. Utiliser un couleur
    différente pour chaque classe de la variable `diabetes`

``` r
?ggplot
?scale_color_manual
?labs
?theme_minimal
ggplot(dataset, aes(glucose , pressure,color = diabetes))+ # ici il y a seulement les axes
  geom_point()+ # nuage de point
  scale_color_manual(values = c("pos"="red", "neg"= "blue"),
                      labels = c("Positif (Diabète)", "Négatif (Pas de diabète)"))+
  labs(title = "Positivité au diabète selon la glycémie et la pression artérielle",
       x="Glucose",
       y="Pression sanguine",
       color="Diabète")+ #ajout du titre et modification de la légende
  #theme_minimal() # thème épuré (alternatives : theme_bw, theme_classic)
  #theme_bw() # thème alternatif
  theme_classic() # thème alternatif
```

![](TP1-KNN_files/figure-gfm/unnamed-chunk-6-1.png)<!-- -->

3)  On sélectionne une partie du jeu de données et on applique un
    algorithme des $K$ plus proches voisins avec $K =5$.

Regarder ce que retourne `knn_pred`. Proposer une métrique pour évaluer
si l’algorithme a bien fonctionné.

``` r
set.seed(10)  # pour que le tirage de la commande suivante soit reproductible

# Partition
# Découpage stratifié (package caret) : sélectionne 70 % (p=0.7) des lignes pour l'entraînement
# en gardant la même proportion de diabétiques / non-diabétiques que dans le jeu complet.
# Index = numéros des lignes d'entraînement ; le reste (-Index) servira de test.
Index <- createDataPartition(dataset$diabetes, p = 0.7, list = FALSE)
data <- dataset[Index,]

x <- data[, -9] # la varible diabete sera dans y pas x
y <- data$diabetes

knn.pred <- knn(x,x, cl = y, k = 5)
?knn
head(knn.pred)
```

    ## [1] neg neg neg neg neg neg
    ## Levels: neg pos

``` r
head(x)
```

    ##    pregnant glucose pressure triceps insulin mass pedigree age
    ## 7         3     100       80      41      65 46.3    2.420  33
    ## 8         1      88       75      30      49 32.4    0.447  22
    ## 14        6     112       56      32      74 39.5    0.881  46
    ## 16        2     111       72      15      41 26.8    0.454  25
    ## 20        1      97       90      18      64 27.8    0.495  21
    ## 24        1      88       62      14      45 24.3    0.286  23

``` r
sum(knn.pred != y) # nombre d'erreur
```

    ## [1] 52

``` r
mean(knn.pred != y) # taux d'erreur
```

    ## [1] 0.2047244

4)  Sur le même jeu de données `data` appliquer un algorithme des KNN
    pour $K$ allant de 1 à 100 et afficher la valeur de la métrique pour
    chacune de ces valeurs

``` r
?plot
v <- 1:100
taux_erreur <- sapply(v, \(k) mean(knn(x, x, cl = y, k = k) != y))
plot(v, 100*taux_erreur, type = "p", pch=20, col="blue", 
     xlab="Nombre de voisins", ylab="Taux d'erreur (%)", main = "Taux d'erreur sur l'entrainement")
```

![](TP1-KNN_files/figure-gfm/unnamed-chunk-10-1.png)<!-- -->

``` r
summary(taux_erreur)
```

    ##    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    ##  0.0000  0.2205  0.2520  0.2474  0.2795  0.2953

5)  On considère maintenant le reste du jeu de données laissé de côté :
    prédire la variable `diabetes` à l’aide du meilleur modèle identifié
    à la question précédente et regarder ses performances. Commenter

``` r
data_test <- dataset[-Index,]
x_test <- data_test[, -9]
y_test <- data_test$diabetes

knn.pred_test <- knn(x,x_test, cl = y, k = 1)
mean(knn.pred_test != y_test)
```

    ## [1] 0.1851852

6)  Faire le même graphique que la question 4 sauf que, pour chaque $K$,
    la performance du modèle est évaluée sur l’échantillon
    supplémentaire comme dans la question précédente.

``` r
taux_erreur_test <- sapply(v, \(k) mean(knn(x, x_test, cl = y, k = k) != y_test))
plot(v, 100*taux_erreur_test, type = "p", pch=20, col="blue", 
     xlab="Nombre de voisins", ylab="Taux d'erreur (%)", main="Taux d'erreur sur le test")
```

![](TP1-KNN_files/figure-gfm/unnamed-chunk-13-1.png)<!-- -->

``` r
k_min <- which.min(taux_erreur_test)
k_min # k min
```

    ## [1] 8

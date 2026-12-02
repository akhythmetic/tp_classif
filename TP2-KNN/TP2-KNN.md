TP 2 : toujours plus de KNN
================
2025-2026

- [A – Le jeu de données IRIS](#a--le-jeu-de-données-iris)
  - [1) Exploration des données](#1-exploration-des-données)
- [B– Données de qualité de l’air](#b-données-de-qualité-de-lair)
- [C- **Complément – Importance de la standardisation des données pour
  l’algorithme des
  KNN**](#c--complément--importance-de-la-standardisation-des-données-pour-lalgorithme-des-knn)
  - [1. Génération des données](#1-génération-des-données)
  - [2. Standardisation](#2-standardisation)
  - [3. Grilles de points à classer](#3-grilles-de-points-à-classer)
  - [4. Prédictions k-NN](#4-prédictions-k-nn)
  - [5. Visualisations](#5-visualisations)
  - [6. Affichage](#6-affichage)
  - [7. Interprétation](#7-interprétation)

------------------------------------------------------------------------

## A – Le jeu de données IRIS

Le jeu de données IRIS regroupe 150 observations chacune appartenant à
une des trois espèces d’iris suivantes : iris setosa, iris virginica et
iris versicolor. Pour chaque observation, quatre caractéristiques ont
été mesurées : la longueur et la largeur des sépales et des pétales, en
centimètres. L’objectif est de mettre en place un algorithme des $K$
plus proches voisins permettant de prédire l’espèce d’une observation en
fonction de ces quatres caractéristiques.

    ## Warning: le package 'ggvis' a été compilé avec la version R 4.5.3

    ## Warning: le package 'caret' a été compilé avec la version R 4.5.3

### 1) Exploration des données

En vous appuyant sur les figures ci-dessous, répondez aux questions
suivantes :

- Est-ce un problème de régression ou de classification (supervisé) ?
  Pourquoi ?

  > Il s’agit d’un problème de classification supervisé car il y a un
  > nombre (fini) d’etiquete à prédire.

- Combien y a-t-il de classes ?

  > Il y a trois classes pour les trois éspeces d’*Iris*.

- Quelles classes semblent plus difficiles à séparer ?

  > Les classes *Versicolor* et *Virginica* semblent etre les plus
  > difficiles

![](TP2-KNN_files/figure-gfm/unnamed-chunk-2-1.png)<!-- -->

**On peut regarder à quoi ressemblent les données**

``` r
head(iris) #affiche les premières lignes du jeu de données
```

    ##   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
    ## 1          5.1         3.5          1.4         0.2  setosa
    ## 2          4.9         3.0          1.4         0.2  setosa
    ## 3          4.7         3.2          1.3         0.2  setosa
    ## 4          4.6         3.1          1.5         0.2  setosa
    ## 5          5.0         3.6          1.4         0.2  setosa
    ## 6          5.4         3.9          1.7         0.4  setosa

``` r
str(iris) #Quelles sont les différentes variables ?
```

    ## 'data.frame':    150 obs. of  5 variables:
    ##  $ Sepal.Length: num  5.1 4.9 4.7 4.6 5 5.4 4.6 5 4.4 4.9 ...
    ##  $ Sepal.Width : num  3.5 3 3.2 3.1 3.6 3.9 3.4 3.4 2.9 3.1 ...
    ##  $ Petal.Length: num  1.4 1.4 1.3 1.5 1.4 1.7 1.4 1.5 1.4 1.5 ...
    ##  $ Petal.Width : num  0.2 0.2 0.2 0.2 0.2 0.4 0.3 0.2 0.2 0.1 ...
    ##  $ Species     : Factor w/ 3 levels "setosa","versicolor",..: 1 1 1 1 1 1 1 1 1 1 ...

``` r
summary(iris) #résumé plus complet des données
```

    ##   Sepal.Length    Sepal.Width     Petal.Length    Petal.Width   
    ##  Min.   :4.300   Min.   :2.000   Min.   :1.000   Min.   :0.100  
    ##  1st Qu.:5.100   1st Qu.:2.800   1st Qu.:1.600   1st Qu.:0.300  
    ##  Median :5.800   Median :3.000   Median :4.350   Median :1.300  
    ##  Mean   :5.843   Mean   :3.057   Mean   :3.758   Mean   :1.199  
    ##  3rd Qu.:6.400   3rd Qu.:3.300   3rd Qu.:5.100   3rd Qu.:1.800  
    ##  Max.   :7.900   Max.   :4.400   Max.   :6.900   Max.   :2.500  
    ##        Species  
    ##  setosa    :50  
    ##  versicolor:50  
    ##  virginica :50  
    ##                 
    ##                 
    ## 

<br />

- Quelle est la taille du jeu de données ?

  > Il y a 150 observations.

- Calculez avec la fonction *table* le nombre d’individus dans chaque
  espèce, et avec *prop.table* leurs proportions

``` r
table(iris$Species)
```

    ## 
    ##     setosa versicolor  virginica 
    ##         50         50         50

``` r
  ?prop.table()
```

    ## démarrage du serveur d'aide httpd ... fini

``` r
  proportions(table(iris$Species))
```

    ## 
    ##     setosa versicolor  virginica 
    ##  0.3333333  0.3333333  0.3333333

<br />

- Est-ce intéressant de standardiser les données ? Pourquoi ?

  > Il est important de standardiser les données pour eviter que les
  > variables avec une plus grande plages de valeurs ne prennent pas
  > trop d’importances par rapport aux autres.

- Créez une fonction *stdize* qui normalise un vecteur de données (avec
  la méthode de normalisation min-max :
  <https://en.wikipedia.org/wiki/Feature_scaling>) puis normalisez vos
  données avec cette fonction et la fonction *apply*

``` r
  stdize <- function(x){
    # Role : standardise les données d'une df numerique par la fonction min max
    # Entrée : df numerique
    # Sortie : df numerique
    minimum <- min(x)
    maximum <- max(x)
    x_st <- (x-minimum)/(maximum-minimum)
    return(x_st)
  }
```

``` r
  # masque df pour savoir quel colonne est numerique
  iris_num <- iris[, sapply(iris, is.numeric)] 
  # le 2 pour lui demander d'appliquer la fonction par colonne. (2 = code colonne)
  iris_st <- as.data.frame(apply(iris_num, 2, stdize)) 
  iris_st$Species <- iris$Species
```

``` r
  dim(iris_st)
```

    ## [1] 150   5

``` r
  str(iris_st)
```

    ## 'data.frame':    150 obs. of  5 variables:
    ##  $ Sepal.Length: num  0.2222 0.1667 0.1111 0.0833 0.1944 ...
    ##  $ Sepal.Width : num  0.625 0.417 0.5 0.458 0.667 ...
    ##  $ Petal.Length: num  0.0678 0.0678 0.0508 0.0847 0.0678 ...
    ##  $ Petal.Width : num  0.0417 0.0417 0.0417 0.0417 0.0417 ...
    ##  $ Species     : Factor w/ 3 levels "setosa","versicolor",..: 1 1 1 1 1 1 1 1 1 1 ...

``` r
  pairs(iris_st[1:4], main = "Données Iris_st -- 3 espèces", pch = 21, bg = c("blue","orange", "green3")[iris_st$Species], lower.panel=NULL, labels=c("Sepal.Length","Sepal.Width","Petal.Length","Petal.Width"), font.labels=0.5, cex.labels=2) 
  legend(0.08, 0.43, as.vector(unique(iris_st$Species)),  fill=c("blue","orange", "green3"))
```

![](TP2-KNN_files/figure-gfm/unnamed-chunk-11-1.png)<!-- -->

<br />

- Créez un jeu d’apprentissage et de validation (le jeu de validation
  pourra représenter par exemple 1/3 du jeu de données) puis calculez un
  KNN pour K=1 avec la fonction *knn*. La fonction *knn* va entraîner le
  modèle sur les données d’apprentissage (dans le cas des KNN, apprendre
  revient “juste” à connaître les données d’apprentissage) puis, avec ce
  modèle entraîné, prédisez l’espèce d’iris pour les données de
  validation.

``` r
  set.seed(10)  # pour que le tirage de la commande suivante soit reproductible

  # Partition
  # Découpage stratifié (package caret) : sélectionne (p=2/3) des lignes pour l'entraînement
  # en gardant la même proportion de chaque classe
  # Index = numéros des lignes d'entraînement ; le reste (-Index) servira de test.
  appr.ind <- createDataPartition(iris_st$Species, p = 2/3, list = FALSE)
  n_obs <- nrow(iris_st)
  # les indices qui ne sont pas dans l’apprentissage seront dans la validation
  val.ind <- setdiff(1:n_obs,appr.ind)
  table(iris_st[appr.ind,5])
```

    ## 
    ##     setosa versicolor  virginica 
    ##         34         34         34

> Meme proportion que dans le jeu original.

``` r
  #réalisation de la prédiction
  knn.pred<-knn(iris_st[appr.ind,-5],iris_st[val.ind,-5],iris_st[appr.ind,5],1)
  mean(knn.pred != iris_st[val.ind,5]) # taut d'erreur
```

    ## [1] 0.0625

- Calculez ensuite la matrice de confusion (grâce à la fonction *table*
  et le taux d’erreur (i.e. le nombre d’observations du jeu de données
  de validation mal classées) associés

``` r
  # matrice de confusion
  table(iris_st[val.ind,5],knn.pred)
```

    ##             knn.pred
    ##              setosa versicolor virginica
    ##   setosa         16          0         0
    ##   versicolor      0         15         1
    ##   virginica       0          2        14

<br /> Parfois on donne plutôt le taux d’observations bien classées
plutôt que le taux d’erreur (correspond à *l’accuracy* en anglais.
Attention *l’accuracy* est donc différente de *la précision* qui est la
proportion de prédictions correctes parmi les prédictions positives dans
le cas d’une classification binaire). Le taux de biens classés
correspond donc à *1-taux d’erreur*. Donner l’accuracy sous forme d’un
pourcentage.

``` r
mean(knn.pred == iris_st[val.ind,5]) # Accuracy
```

    ## [1] 0.9375

<br />

- Sans coder, quel serait le score de votre 1NN sur le jeu
  d’apprentissage ?

  > Le taux d’erreur du 1-NN sur le jeu d’apprentissage est de 0 %
  > (précision de 100 %), car le plus proche voisin de chaque
  > observation est elle-même, puisqu’elle appartient au jeu
  > d’apprentissage.

- Tester pour K égal à la taille du jeu d’apprentissage.
  Qu’observez-vous (quelles sont les classes prédites et l’acccuracy) ?

  \#13

``` r
n_appr <- nrow(appr.ind)
k <- n_appr
knn.pred.n_appr<-knn(iris_st[appr.ind,-5],iris_st[val.ind,-5],iris_st[appr.ind,5],k)
table(iris_st[val.ind,5],knn.pred.n_appr) 
```

    ##             knn.pred.n_appr
    ##              setosa versicolor virginica
    ##   setosa          8          6         2
    ##   versicolor      4          7         5
    ##   virginica       7          7         2

> \#13
>
> Avec k = n, les k voisins sont tous les individus d’apprentissage. Les
> classes étant équilibrées, il n’y a pas de classe majoritaire : en cas
> d’égalité, `knn()` choisit une classe au hasard pour chaque individu.
> On obtient donc des prédictions de plusieurs classes, avec un taux
> d’erreur d’environ 2/3.

<br />

- Tester maintenant pour d’autres valeurs de K. Afficher ensuite, pour
  chaque valeur de $K$, l’accuracy obtenue et commenter.

``` r
n_obs_appr <- nrow(appr.ind)
k_all <- 1:n_obs_appr
#ici \(k) represente une fonction de parametre k donc pas de rapport avec la variable k en memoire
knn.val_all <- sapply(k_all, \(k) knn(iris_st[appr.ind,-5],iris_st[val.ind,-5],iris_st[appr.ind,5],k)) 
accuracy <- colMeans(knn.val_all==iris_st[val.ind,5])
```

``` r
plot(k_all, 100*accuracy, type = "b", pch=16, col="dodgerblue", cex=1,
     xlab="Nombre de voisins", ylab="Accuracy (%)", main = "Accuracy sur le jeu de validation")
```

![](TP2-KNN_files/figure-gfm/unnamed-chunk-18-1.png)<!-- -->

> On observe qu’il ya du bruit lorsque k se rapproche du nombre
> d’observation du jeu d’entrainement ce qui randomise le classement.

- Calculer maintenant le score F1 (en macro-average) et afficher la
  valeur du score pour chaque valeur de $K$. Les deux indicateurs
  (F1-score et accuracy) ont-ils un comportement différent ? Vous
  pourrez utiliser la fonction `confusionMatrix` qui vous permettra de
  récupérer certains scores de performance du modèle à l’aide de la
  commande `cm$byClass`, (avec `cm` l’objet qui a permis de stocker le
  résultat de la fonction `confusionMatrix`)

``` r
# PRISE EN MAIN DU F1 AVEC UN K FIXE
bonne_reponses <- iris_st[val.ind, 5]
pred.20nn <- knn.val_all[, 20]
list_class <- levels(bonne_reponses)
p <- factor(pred.20nn, levels = list_class) # Conversion du texte en classe

tab <- table(Prediction = p, Reference = bonne_reponses) # Matrice de confusion

precision <- diag(tab) / rowSums(tab) # Ligne (moins diagonale) = FP
rappel    <- diag(tab) / colSums(tab) # Col (moins diag) = FN

F1 <- 2 * precision * rappel / (precision + rappel) # Formule sur le notion
```

``` r
# APPLICATION A TOUS LES K
f1_k <- sapply(k_all, function(j) {
  # Prédictions de la colonne j, mises en facteur avec les 3 niveaux.
  p <- factor(knn.val_all[, j], levels = levels(bonne_reponses)) 
  cm <- confusionMatrix(p, bonne_reponses, mode = "prec_recall")
  mean(cm$byClass[, "F1"], na.rm = TRUE)
})
```

``` r
plot(k_all, f1_k, type = "p", pch = 16, col = "dodgerblue",
     xlab = "Nombre de voisins", ylab = "F1 macro", main = "F1 vs K")
```

![](TP2-KNN_files/figure-gfm/unnamed-chunk-21-1.png)<!-- -->

``` r
which.max(f1_k)
```

    ## [1] 2

- Récupérer les valeurs de K pour lesquelles l’accuracy a été maximale

``` r
k_max.acc <- which(accuracy == max(accuracy))
k_max.acc
```

    ##  [1]  2  6  7 10 13 14 18 19 20 21 22 23 24 25 26 27 28 29 30

**\#17**

<br />

Cette procédure nous permet d’obtenir la (ou les) valeur(s) de K pour
lesquelles les performances sont les meilleures. Cependant, ces
performances ont été évaluées avec un seul découpage en un jeu
d’apprentissage et un jeu de validation : le risque est d’avoir créer,
par hasard, des jeux de données qui ne sont pas représentatifs. L’idée
est donc de reproduire plusieurs fois la procédure
apprentissage/validation qu’on vient de faire (=faire des itérations).
On va le faire pour quelques valeurs de K. L’intérêt est ensuite, pour
chaque valeur de K, de regarder comment se comporte le taux d’erreur ou
l’accuracy en fonction des itérations.

``` r
Npop <- n_obs # 150
taille.val <- round(Npop / 3)  # 50 : un tiers pour la validation
```

``` r
vK = c(1:10) #différentes valeurs de K considérées
imax=100 #nombre de fois où on réitère la procédure apprentissage/validation
cpt = 1#utile si on prend pour vK des valeurs discontinues qui ne commencent pas par 1
err.at<-matrix(0,imax,length(vK)) #on va stocker les taux d'erreur pour chaque K et chaque itération
for(K in vK){
for(i in 1:imax){
val.ind<-sample(1:Npop,taille.val)
appr.ind<-setdiff(1:Npop,val.ind)
knn.pred<-knn(iris[appr.ind,-5],iris[val.ind,-5],iris[appr.ind,5],k=K)
err.at[i,cpt]<-mean(iris[val.ind,5]!=knn.pred)}
cpt = cpt + 1
}
boxplot(err.at, names = vK)

#Pour chaque K, on regarde la moyenne des erreurs faites sur les imax itérations
apply(err.at,2,mean)
```

<br />

On peut aussi reproduire plusieurs fois la procédure
apprentissage/validation en faisant de la validation croisée. La
différence avec ce que nous venons de faire est qu’une observation, dans
tous les cas, ne se retrouvera exactement qu’une seule fois dans le jeu
de données de validation. C’est ce que nous allons faire dans l’exercice
suivant

## B– Données de qualité de l’air

Le jeu de données de cet exercice regroupe des mesures faites à New-York
entre Mai et Septembre 1973 sur la qualité de l’air. Les détails à
propos de cette base de données peuvent être trouvés ici :
<https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/airquality.html>

Regardons un peu les données.

    ## 'data.frame':    153 obs. of  6 variables:
    ##  $ Ozone  : int  41 36 12 18 NA 28 23 19 8 NA ...
    ##  $ Solar.R: int  190 118 149 313 NA NA 299 99 19 194 ...
    ##  $ Wind   : num  7.4 8 12.6 11.5 14.3 14.9 8.6 13.8 20.1 8.6 ...
    ##  $ Temp   : int  67 72 74 62 56 66 65 59 61 69 ...
    ##  $ Month  : int  5 5 5 5 5 5 5 5 5 5 ...
    ##  $ Day    : int  1 2 3 4 5 6 7 8 9 10 ...

    ##      Ozone           Solar.R           Wind             Temp      
    ##  Min.   :  1.00   Min.   :  7.0   Min.   : 1.700   Min.   :56.00  
    ##  1st Qu.: 18.00   1st Qu.:115.8   1st Qu.: 7.400   1st Qu.:72.00  
    ##  Median : 31.50   Median :205.0   Median : 9.700   Median :79.00  
    ##  Mean   : 42.13   Mean   :185.9   Mean   : 9.958   Mean   :77.88  
    ##  3rd Qu.: 63.25   3rd Qu.:258.8   3rd Qu.:11.500   3rd Qu.:85.00  
    ##  Max.   :168.00   Max.   :334.0   Max.   :20.700   Max.   :97.00  
    ##  NA's   :37       NA's   :7                                       
    ##      Month            Day      
    ##  Min.   :5.000   Min.   : 1.0  
    ##  1st Qu.:6.000   1st Qu.: 8.0  
    ##  Median :7.000   Median :16.0  
    ##  Mean   :6.993   Mean   :15.8  
    ##  3rd Qu.:8.000   3rd Qu.:23.0  
    ##  Max.   :9.000   Max.   :31.0  
    ## 

<br /> L’objectif de l’exercice est de prédire le mois auquel a été fait
une mesure. La variable *Jour* ne nous intéresse donc pas. On remarque
aussi qu’il y a des données manquantes dans certains des variables
explicatives/des prédicteurs (la variable *Ozone* et *Solar.R*). On
décide ici d’imputer ces données manquantes (on pourrait aussi
n’utiliser que les observations pour lesquelles il n’y a pas de données
manquantes mais ça excluerait pas mal d’observations). On va donc faire
un pré-traitement des données.

D’abord on enlève la variable *Jour*

``` r
airquality$Day<- NULL
head(airquality)
```

    ##   Ozone Solar.R Wind Temp Month
    ## 1    41     190  7.4   67     5
    ## 2    36     118  8.0   72     5
    ## 3    12     149 12.6   74     5
    ## 4    18     313 11.5   62     5
    ## 5    NA      NA 14.3   56     5
    ## 6    28      NA 14.9   66     5

<br />

Ensuite on impute les données manquantes. En particulier, chaque donnée
manquante d’une variable est remplacée par la moyenne des données
observées le même mois (imputation par la moyenne mensuelle). C’est une
manière de faire qui est discutable et il y a plein d’autres méthodes
pour imputer les données manquantes. Puisque ce n’est ps l’objet de
l’exercice, on utilise une procédure d’imputation simple.

``` r
# Imputation des NA de la variable Ozone par la moyenne mensuelle
for (i in 1:nrow(airquality)){
  if(is.na(airquality[i,"Ozone"])){
    airquality[i,"Ozone"]<- mean(airquality[which(airquality[,"Month"]==airquality[i,"Month"]),"Ozone"],na.rm = TRUE)
  }

# Imputation des NA de la variable Solar.R par la moyenne mensuelle
    if(is.na(airquality[i,"Solar.R"])){
    airquality[i,"Solar.R"]<- mean(airquality[which(airquality[,"Month"]==airquality[i,"Month"]),"Solar.R"],na.rm = TRUE)
  }
}
```

<br />

- Utilisez la fonction *train* du package *caret* pour

  - normaliser les données
  - tester différentes valeurs de K et trouver le K optimal qui optimise
    le taux d’erreur moyen obtenu par validation croisée de type
    *M-fold* où $M=20$.

Des informations sur le package caret :
<http://topepo.github.io/caret/index.html>

``` r
#  VARIABLE : Méthodes de normalisation (centrer puis réduire), à passer à l'argument preProcess de train
pre_process <- c("center", "scale")

mfold <- 20 # Nombre de plis de la validation croisée

# trainControl : fonction de caret qui crée un objet de réglages lisible par train.
# Ici : validation croisée (method = "cv") à 20 plis (number = mfold)
fitControl <- trainControl(method = "cv", number = mfold)

# expand.grid : crée la grille des valeurs de l'hyperparamètre k (nombre de voisins) à tester.
# La colonne doit s'appeler k, comme le paramètre de la méthode "knn"
knnGrid <- expand.grid(k = c(1:20))

# Transformer Month en facteur pour que train fasse de la classification
# et non de la régression (sinon Month serait traitée comme un entier)
airquality$Month <- as.factor(airquality$Month)

knnFit <- train(Month~.,
                data=airquality,
                method="knn",
                trControl = fitControl,
                tuneGrid = knnGrid,
                metric = "Accuracy",
                preProcess = pre_process
                )
```

<br />

On peut maintenant regarder quels sont les résultats (en terme
d’Accuracy) pour les différentes valeurs de K testées par validation
croisée \`M-fold. Pour cela, utilisez la fonction *plot* du package
*caret* et retournez le K optimal. Les performances du modèle choisi
vous semblent-telles correctes ?

``` r
plot(knnFit)
```

![](TP2-KNN_files/figure-gfm/unnamed-chunk-30-1.png)<!-- -->

> Le meilleur `k` d’après le graph serait egale à 12.

``` r
knnFit$bestTune                  # K optimal
```

    ##     k
    ## 16 16

``` r
max(knnFit$results$Accuracy)     # accuracy correspondante
```

    ## [1] 0.4755159

<br /> Comme vu dans le cours, on pourrait également séparer notre jeu
de données en un jeu d’apprentissage-validation sur lequel on
entraînerait les différents modèles et on choisirait la valeur de K
optimal à l’aide de la validation croisée et un jeu de test sur lequel
on évaluerait les performances du modèle sélectionné final.

Faite-le en divisant d’abord le jeu de données (vous pourrez utiliser la
fonction `createDataPartition` du package `caret` et prendre $75$% des
données dans le jeu d’apprentissage/validation)), puis entrainez et
sélectionnez le modèle optimal avec le jeu d’apprentissage-validation.
Enfin testez le modèle sélectionner.

``` r
# Partition
airquality$Month <- as.factor(airquality$Month)
ind_train_airquality <- createDataPartition(airquality$Month,p = 0.75, list = FALSE)
airquality_training <- airquality[ind_train_airquality,]
airquality_testing <- airquality[-ind_train_airquality,]

# Train avec CARET
pre_process_2 <- c("center", "scale")
mfold_2 <- 20
fitControl_2 <- trainControl(method = "cv", number = mfold_2)
knnGrid_2 <- expand.grid(k = c(1:20))

knnFit_2 <- train(Month~.,
                data=airquality_training,
                method="knn",
                trControl = fitControl_2,
                tuneGrid = knnGrid_2,
                metric = "Accuracy",
                preProcess = pre_process_2
)
```

``` r
airquality_prediction <- predict(knnFit_2, newdata = airquality_testing)
confusionMatrix(airquality_prediction, airquality_testing$Month )
```

    ## Confusion Matrix and Statistics
    ## 
    ##           Reference
    ## Prediction 5 6 7 8 9
    ##          5 5 0 0 0 0
    ##          6 1 4 2 3 2
    ##          7 0 2 3 3 1
    ##          8 0 0 1 1 2
    ##          9 1 1 1 0 2
    ## 
    ## Overall Statistics
    ##                                           
    ##                Accuracy : 0.4286          
    ##                  95% CI : (0.2632, 0.6065)
    ##     No Information Rate : 0.2             
    ##     P-Value [Acc > NIR] : 0.001752        
    ##                                           
    ##                   Kappa : 0.2857          
    ##                                           
    ##  Mcnemar's Test P-Value : NA              
    ## 
    ## Statistics by Class:
    ## 
    ##                      Class: 5 Class: 6 Class: 7 Class: 8 Class: 9
    ## Sensitivity            0.7143   0.5714  0.42857  0.14286  0.28571
    ## Specificity            1.0000   0.7143  0.78571  0.89286  0.89286
    ## Pos Pred Value         1.0000   0.3333  0.33333  0.25000  0.40000
    ## Neg Pred Value         0.9333   0.8696  0.84615  0.80645  0.83333
    ## Prevalence             0.2000   0.2000  0.20000  0.20000  0.20000
    ## Detection Rate         0.1429   0.1143  0.08571  0.02857  0.05714
    ## Detection Prevalence   0.1429   0.3429  0.25714  0.11429  0.14286
    ## Balanced Accuracy      0.8571   0.6429  0.60714  0.51786  0.58929

## C- **Complément – Importance de la standardisation des données pour l’algorithme des KNN**

``` r
library(class)
library(ggplot2)
library(dplyr)
```

    ## 
    ## Attachement du package : 'dplyr'

    ## Les objets suivants sont masqués depuis 'package:stats':
    ## 
    ##     filter, lag

    ## Les objets suivants sont masqués depuis 'package:base':
    ## 
    ##     intersect, setdiff, setequal, union

``` r
library(patchwork)
```

    ## Warning: le package 'patchwork' a été compilé avec la version R 4.5.3

``` r
set.seed(123)
```

### 1. Génération des données

Posez `n <- 200` (n doit être pair). Simulez deux classes de `n`
observations chacune, avec deux variables `x1` et `x2` :

- Classe A : `x1` suit une loi normale de moyenne 2 et d’écart-type 2.
  `x2` est un mélange de deux moitiés : la première normale (moyenne
  200, écart-type 70), la seconde normale (moyenne 800, écart-type 50).

- Classe B : `x1` suit une loi normale de moyenne 8 et d’écart-type 2.
  `x2` est un mélange de deux moitiés : la première normale (moyenne
  200, écart-type 50), la seconde normale (moyenne 800, écart-type 70).

Ajoutez une colonne `class` (facteur, valeurs `"A"` et `"B"`), puis
regroupez les deux classes dans un seul data frame `data` (fonction
`rbind`).

``` r
n <- 200
classe_A <- data.frame(
  x1 = rnorm(n, mean = 2, sd = 2),
  x2 = c(rnorm(n/2, mean = 200, sd = 70), rnorm(n/2, mean = 800, sd = 50)),
  # étiquette "A" sous forme de facteur, répétée sur toutes les lignes
  class = factor("A")
)
classe_B <- data.frame(
  x1 = rnorm(n, mean = 8, sd = 2),
  x2 = c(rnorm(n/2, mean = 200, sd = 50), rnorm(n/2, mean = 800, sd = 70)),
  # étiquette "B" sous forme de facteur, répétée sur toutes les lignes
  class = factor("B")
)

# colle les lignes de classe_B sous celles de classe_A
data <- rbind(classe_A, classe_B)
```

``` r
# VERIFICATION
dim(data)            # attendu : 400 lignes, 3 colonnes
```

    ## [1] 400   3

``` r
table(data$class)    # attendu : 200 A et 200 B
```

    ## 
    ##   A   B 
    ## 200 200

``` r
str(data)            # class doit être un Factor avec 2 niveaux
```

    ## 'data.frame':    400 obs. of  3 variables:
    ##  $ x1   : num  0.879 1.54 5.117 2.141 2.259 ...
    ##  $ x2   : num  354 292 181 238 171 ...
    ##  $ class: Factor w/ 2 levels "A","B": 1 1 1 1 1 1 1 1 1 1 ...

### 2. Standardisation

Créez `data_scaled`, copie de `data` dans laquelle `x1` et `x2` sont
centrées et réduites (fonction `scale`).

``` r
data_scaled <- data
data_scaled[, c("x1", "x2")] <- scale(data[, c("x1", "x2")])
```

``` r
# VERIFICATION
colMeans(data_scaled[, c("x1", "x2")])       # proche de 0
```

    ##            x1            x2 
    ## -9.001914e-17 -6.813994e-17

``` r
apply(data_scaled[, c("x1", "x2")], 2, sd)   # 1 pour chaque colonne
```

    ## x1 x2 
    ##  1  1

``` r
str(data_scaled)                              # class toujours Factor
```

    ## 'data.frame':    400 obs. of  3 variables:
    ##  $ x1   : num  -1.1539 -0.97 0.0262 -0.8025 -0.7698 ...
    ##  $ x2   : num  -0.48 -0.682 -1.041 -0.857 -1.075 ...
    ##  $ class: Factor w/ 2 levels "A","B": 1 1 1 1 1 1 1 1 1 1 ...

### 3. Grilles de points à classer

Pour voir la **frontière de décision** d’un k-NN, il faut savoir quelle
classe le modèle donnerait à *n’importe quel point* du plan (`x1`,
`x2`), pas seulement à tes 400 observations. On ne peut pas tester tous
les points du plan (il y en a une infinité), alors on en teste un
**quadrillage régulier** : 100 valeurs de `x1` × 100 valeurs de `x2`,
soit 10 000 points. Chaque point sera classé A ou B par `knn`, puis
colorié : c’est ce qui dessine les zones de décision.

- Construisez une grille `grid` de 100 × 100 points couvrant le domaine
  des données : `x1` de min − 1 à max + 1, `x2` de min − 50 à max + 50
  (fonctions `seq` et `expand.grid`).

- Construisez `grid_scaled`, la même grille exprimée dans l’espace
  standardisé.

``` r
x1_range <- seq( # fabrique une suite de valeurs régulièrement espacées.
  min(data$x1) - 1,
  max(data$x1) + 1,
  length.out = 100
  )
x2_range <- seq( # fabrique une suite de valeurs régulièrement espacées.
  min(data$x2) - 50,
  max(data$x2) + 50,
  length.out = 100
)

# expand.grid : croise des vecteurs pour obtenir toutes les combinaisons (ici 100 x 100 = 10 000 points)
# Dans notre contexte, elle sert à construire le quadrillage de points à classer, pour tracer la frontière de décision
grid <- expand.grid(x1 = x1_range, x2 = x2_range)
```

``` r
# VERIFICATION
dim(grid)        # attendu : 10000 lignes, 2 colonnes
```

    ## [1] 10000     2

``` r
range(grid$x2)   # doit englober range(data$x2)
```

    ## [1]   19.91502 1038.41998

``` r
# Grille standardisée
grid_scaled <- grid
grid_scaled[,c("x1","x2")] <- scale(grid[,c("x1","x2")])
```

``` r
# VERIFICATION
dim(grid_scaled)               # 10000 lignes, 2 colonnes
```

    ## [1] 10000     2

``` r
colMeans(grid_scaled)          # proche de 0 pour x1 et x2
```

    ##            x1            x2 
    ## -6.855627e-17 -1.865175e-16

### 4. Prédictions k-NN

Avec la fonction `knn` du package `class` et `k = 5`, classez chaque
point de la grille :

- une première fois à partir des données **non standardisées** ;

- une seconde fois à partir des données **standardisées**.

Stockez les deux prédictions dans les grilles (`pred_raw` et
`pred_scaled`).

``` r
# KNN SUR DATA BRUT
k <- 5

knn_brut <- knn(
  train = data[, c("x1", "x2")],   # uniquement les variables numériques
  test = grid[, c("x1", "x2")],    # les 10 000 points à classer
  cl    = data$class,              # la classe de chaque ligne de train
  k = k
)

grid$pred_raw <- knn_brut
grid_scaled$pred_raw <- knn_brut
```

``` r
# VERIFICATION

length(knn_brut)         # attendu : 10000
```

    ## [1] 10000

``` r
table(knn_brut)          # nombre de points classés A et B
```

    ## knn_brut
    ##    A    B 
    ## 4843 5157

``` r
dim(grid)                # attendu : 10000 lignes, 3 colonnes
```

    ## [1] 10000     3

``` r
# KNN SUR DATA STANDARDISEE
k <- 5

knn_scaled <- knn(
  train = data_scaled[, c("x1", "x2")],   # uniquement les variables numériques
  test = grid_scaled[, c("x1", "x2")],    # les 10 000 points à classer
  cl    = data_scaled$class,              # la classe de chaque ligne de train
  k = k
)

grid$pred_scaled <- knn_scaled
grid_scaled$pred_scaled <- knn_scaled
```

``` r
# VERIFICATION

length(knn_scaled)                # attendu : 10000
```

    ## [1] 10000

``` r
table(knn_scaled)                 # nombre de points classés A et B
```

    ## knn_scaled
    ##    A    B 
    ## 5010 4990

``` r
dim(grid)                         # attendu : 10000 lignes, 4 colonnes
```

    ## [1] 10000     4

``` r
dim(grid_scaled)                  # attendu : 10000 lignes, 4 colonnes
```

    ## [1] 10000     4

``` r
table(knn_brut, knn_scaled)       # compare les deux prédictions point par point
```

    ##         knn_scaled
    ## knn_brut    A    B
    ##        A 3276 1567
    ##        B 1734 3423

### 5. Visualisations

Avec `ggplot2` (`geom_tile` pour les régions de décision, `geom_point`
pour les observations), produisez quatre graphiques :

1)  sans standardisation, dans l’échelle originale ;
2)  sans standardisation, dans l’échelle standardisée ;
3)  avec standardisation, dans l’échelle originale ;
4)  avec standardisation, dans l’échelle standardisée.

> | Graphique | Grille        | `fill`        | Points            |
> |-----------|---------------|---------------|-------------------|
> | \(a\)     | `grid`        | `pred_raw`    | `data`            |
> | \(b\)     | `grid_scaled` | `pred_raw`    | **`data_scaled`** |
> | \(c\)     | `grid`        | `pred_scaled` | **`data`**        |
> | \(d\)     | `grid_scaled` | `pred_scaled` | `data_scaled`     |

``` r
# (a) sans standardisation, dans l'échelle originale
fig_a <- ggplot() +
  # geom_tile : colorie chaque point du quadrillage selon la classe prédite (zones de décision)
  # alpha : transparence, pour voir les points au-dessus des tuiles
  geom_tile(data = grid, aes(x = x1, y = x2, fill = pred_raw), alpha = 0.3) +
  # geom_point : nuage des 400 observations, colorées par leur vraie classe
  geom_point( data = data, aes(x = x1, y = x2, color  = class), size = 2) +
  labs(title="KNN sans standardisation (échelle originale)") +
  theme_minimal()

# (b) Sans standardisation, dans l'espace standardisé
fig_b <- ggplot() +
  geom_tile(data = grid_scaled, aes(x = x1, y = x2, fill = pred_raw), alpha = 0.3) +
  geom_point(data = data_scaled, aes(x = x1, y = x2, color = class), size = 2) +
  labs(title="KNN sans standardisation (échelle standardisée)") +
  theme_minimal()

# (c) Avec standardisation, dans l'espace original
fig_c <- ggplot() +
  geom_tile(data = grid, aes(x = x1, y = x2, fill = pred_scaled), alpha = 0.3) +
  geom_point(data = data, aes(x = x1, y = x2, color = class), size = 2) +
  labs(title="KNN avec standardisation (échelle originale)") +
  theme_minimal()

# (d) Avec standardisation, dans l'espace standardisé
fig_d <- ggplot() +
  geom_tile(data = grid_scaled, aes(x = x1, y = x2, fill = pred_scaled), alpha = 0.3) +
  geom_point(data = data_scaled, aes(x = x1, y = x2, color = class), size = 2) +
  labs(title="KNN avec standardisation (échelle standardisée)") +
  theme_minimal()
```

### 6. Affichage

Avec `patchwork`, affichez côte à côte (a) et (c), puis (b) et (d).

``` r
(fig_a|fig_c)
```

![](TP2-KNN_files/figure-gfm/unnamed-chunk-49-1.png)<!-- -->

``` r
(fig_b|fig_d)
```

![](TP2-KNN_files/figure-gfm/unnamed-chunk-50-1.png)<!-- -->

### 7. Interprétation

> Le k-NN cherche les voisins en calculant des distances, donc la
> variable qui a l’échelle la plus grande domine le calcul, même si elle
> est inutile. Les unités de mesure (mètres, euros, etc.) décident alors
> à la place des données. Standardiser met toutes les variables à la
> même échelle, pour que chacune contribue à la distance de façon
> comparable. Sans cette étape, le résultat dépend de choix arbitraires
> d’unités.

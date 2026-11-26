# TP3 — Classification et filtrage bayésiens, étude de DiffWave

## Question 1 — Affichage des deux classes pour $M=2$ et $P=2$

### Première étape : déterminer et représenter les points non bruités

Les deux classes sont définies par le **symbole émis à l'instant $n$** : la classe $E^+$ correspond à $d(n)=+1$, et la classe $E^-$ à $d(n)=-1$. On commence avec les coefficients $c(0)=1$ et $c(1)=0{,}5$ donnés dans l'énoncé.

- $M=2$ : le canal combine **deux symboles émis** pour produire chaque échantillon reçu.
- $P=2$ : on utilise **deux échantillons reçus**, $x(n)$ et $x(n-1)$, comme coordonnées de chaque point.

#### 1. Construire la matrice de convolution $CC$

**Expression générale.** Pour un canal à $M$ coefficients, en l'absence de bruit, le $r$-ième décalage de l'échantillon reçu s'écrit :

$$
x(n-r)=\sum_{k=0}^{M-1}c(k)\,d(n-r-k),\qquad r=0,\ldots,P-1.
$$

On regroupe les $P$ échantillons reçus dans le vecteur $\mathbf{x}(n)$ et les $M+P-1$ symboles nécessaires dans le vecteur $\mathbf{D}(n)$ :

$$
\mathbf{x}(n)=\begin{bmatrix}x(n)\\\vdots\\x(n-P+1)\end{bmatrix},
\qquad
\mathbf{D}(n)=\begin{bmatrix}d(n)\\\vdots\\d(n-M-P+2)\end{bmatrix},
\qquad
\mathbf{x}(n)=CC\,\mathbf{D}(n).
$$

La matrice $CC$ comporte $P$ lignes et $M+P-1$ colonnes. Sa première ligne contient les coefficients du canal, puis des zéros. Pour chaque ligne suivante, on décale les coefficients d'une colonne vers la droite, car on remonte d'un instant dans la suite des symboles émis. Dans GNU Octave, on construira ainsi la matrice à partir de $c$ et de $P$.

Pour $M=2$ et $P=2$, la matrice a **deux lignes** et $M+P-1=2+2-1=3$ **colonnes**. Dans l'ordre, ces colonnes correspondent à $d(n)$, $d(n-1)$ et $d(n-2)$.

- Pour $x(n)$, seuls $d(n)$ et $d(n-1)$ interviennent : la première ligne est $[c(0),\ c(1),\ 0]$.
- Pour $x(n-1)$, seuls $d(n-1)$ et $d(n-2)$ interviennent : la seconde ligne est $[0,\ c(0),\ c(1)]$.

En remplaçant $c(0)$ par $1$ et $c(1)$ par $0{,}5$, on obtient :

$$
CC=
\begin{bmatrix}c(0)&c(1)&0\\0&c(0)&c(1)\end{bmatrix}
=
\begin{bmatrix}1&0{,}5&0\\0&1&0{,}5\end{bmatrix}.
$$

#### 2. Déterminer les points non bruités des deux classes

Pour construire les points de $E^+$, on fixe le premier symbole du motif à $+1$ et on énumère toutes les combinaisons de valeurs $\{-1,+1\}$ pour les $M+P-2$ symboles précédents. Pour $E^-$, on fait la même chose en fixant le premier symbole à $-1$. On note $\mathbf{D}_i^+$ et $\mathbf{D}_i^-$ les motifs ainsi obtenus. Le $i$-ème point non bruité de chaque classe se calcule par :

$$
\mathbf{C}_i^+=CC\,\mathbf{D}_i^+,
\qquad
\mathbf{C}_i^-=CC\,\mathbf{D}_i^-,
\qquad i=1,\ldots,2^{M+P-2}.
$$

Autrement dit, **chaque ligne de $CC$ donne une coordonnée du point**. La classe est déterminée par le premier symbole du motif, et non par les coordonnées calculées.

**Calcul Octave.** Le même bloc construit les références pour n'importe quels $c$ et $P$ : chaque colonne de `motifs` correspond à un mot binaire, reconverti en une suite de symboles $\pm1$.

```matlab
c = [1, 0.5];  P = 2;
M = numel (c);  L = M + P - 1;
CC = zeros (P, L);
for r = 1:P
  CC(r, r:r+M-1) = c;
endfor
motifs = 2 * (dec2bin (0:2^L-1, L).' - '0') - 1;
references = CC * motifs;
ref_plus = (motifs(1, :) == 1);
```

##### Pour $M=P=2$, $c(0)=1$ et $c(1)=0{,}5$

On multiplie la matrice $CC$ obtenue à l'étape 1 par un motif de trois symboles. Chaque ligne donne une coordonnée :

$$
\begin{bmatrix}x(n)\\x(n-1)\end{bmatrix}
=
CC\,
\begin{bmatrix}d(n)\\d(n-1)\\d(n-2)\end{bmatrix}
=
\begin{bmatrix}d(n)+0{,}5\,d(n-1)\\d(n-1)+0{,}5\,d(n-2)\end{bmatrix}.
$$

Par exemple, pour $(d(n),d(n-1),d(n-2))=(+1,-1,+1)$, la première coordonnée est $1+0{,}5\times(-1)=0{,}5$ et la seconde est $-1+0{,}5\times(+1)=-0{,}5$. Le point obtenu est donc $(0{,}5\,;\,-0{,}5)$ et il appartient à $E^+$ puisque $d(n)=+1$.

Pour chaque valeur de $d(n)$, on essaie les quatre couples possibles $(d(n-1),d(n-2))$. Le tableau détaille les deux calculs pour chaque motif :

| Classe | Motif $(d(n),d(n-1),d(n-2))$ | Calcul de $x(n)$  | Calcul de $x(n-1)$ | Point $(x(n)\,;\,x(n-1))$ |
|:------:|:----------------------------:|:-----------------:|:------------------:|:-------------------------:|
| $E^+$  | $(+1,+1,+1)$                 | $1+0{,}5=1{,}5$   | $1+0{,}5=1{,}5$    | $(1{,}5\,;\,1{,}5)$       |
| $E^+$  | $(+1,+1,-1)$                 | $1+0{,}5=1{,}5$   | $1-0{,}5=0{,}5$    | $(1{,}5\,;\,0{,}5)$       |
| $E^+$  | $(+1,-1,+1)$                 | $1-0{,}5=0{,}5$   | $-1+0{,}5=-0{,}5$  | $(0{,}5\,;\,-0{,}5)$      |
| $E^+$  | $(+1,-1,-1)$                 | $1-0{,}5=0{,}5$   | $-1-0{,}5=-1{,}5$  | $(0{,}5\,;\,-1{,}5)$      |
| $E^-$  | $(-1,+1,+1)$                 | $-1+0{,}5=-0{,}5$ | $1+0{,}5=1{,}5$    | $(-0{,}5\,;\,1{,}5)$      |
| $E^-$  | $(-1,+1,-1)$                 | $-1+0{,}5=-0{,}5$ | $1-0{,}5=0{,}5$    | $(-0{,}5\,;\,0{,}5)$      |
| $E^-$  | $(-1,-1,+1)$                 | $-1-0{,}5=-1{,}5$ | $-1+0{,}5=-0{,}5$  | $(-1{,}5\,;\,-0{,}5)$     |
| $E^-$  | $(-1,-1,-1)$                 | $-1-0{,}5=-1{,}5$ | $-1-0{,}5=-1{,}5$  | $(-1{,}5\,;\,-1{,}5)$     |

#### 3. Représenter les deux classes

Comme demandé dans l'énoncé, le symbole `+` représente les points de $E^+$ et le symbole `o` ceux de $E^-$. L'abscisse est $x(n)$ et l'ordonnée est $x(n-1)$.

![Points non bruités des deux classes pour M=2, P=2 et c=[1 ; 0,5]](../figures/q1_classes_v2.png)                                                                                                           *—Figure 1 —*

### Deuxième étape : superposer les observations bruitées

#### 4. Simuler le bruit et former les points d'observation

**Modèle général.** On ajoute un bruit blanc gaussien $v(n)$, de moyenne nulle et de variance $\sigma_v^2$, à la sortie du canal. En notant $z(n)$ une suite d'échantillons indépendants de loi $\mathcal{N}(0,1)$, on obtient :

$$
v(n)=\sqrt{\sigma_v^2}\,z(n),
\qquad
x(n)=\sum_{k=0}^{M-1}c(k)\,d(n-k)+v(n).
$$

On regroupe ensuite les $P$ derniers échantillons de **cette même suite reçue** dans le vecteur d'observation. En notation matricielle :

$$
\mathbf{x}(n)=CC\,\mathbf{D}(n)+\begin{bmatrix}v(n)\\\vdots\\v(n-P+1)\end{bmatrix}.
$$

**Application numérique.** Pour $M=P=2$, $c(0)=1$ et $c(1)=0{,}5$, les deux coordonnées d'un point bruité sont :

$$
\begin{aligned}
x(n)   &= d(n)+0{,}5\,d(n-1)+v(n),\\
x(n-1) &= d(n-1)+0{,}5\,d(n-2)+v(n-1).
\end{aligned}
$$

On simule $N=1\,000$ observations dans GNU Octave pour chacune des quatre variances : $0{,}01$, $0{,}05$, $0{,}25$ et $0{,}50$. On conserve la même suite de symboles et le même bruit normalisé $z(n)$ : seule l'amplitude du bruit change. Chaque observation est colorée selon la valeur **réellement émise** de $d(n)$, et non selon une décision du récepteur.

**Code GNU Octave utilisé — simulation et construction des observations :**

```matlab
c = [1, 0.5];
P = 2;
N = 1000;
variances = [0.01, 0.05, 0.25, 0.50];

c = c(:).';
M = numel (c);
L = M + P - 1;
rng (17, "twister");

% L-1 symboles supplémentaires pour obtenir N fenêtres sans remplissage par zéro.
d = 2 * randi ([0, 1], 1, N+L-1) - 1;
x_sans_bruit = filter (c, 1, d);
z = randn (size (d));
indices = (L:L+N-1) - (0:P-1).';
etiquettes = d(L:end);
plus = (etiquettes == 1);
moins = ~plus;

nuages = cell (size (variances));
for k = 1:numel (variances)
  % Même séquence et même bruit normalisé : seule l'amplitude du bruit varie.
  x = x_sans_bruit + sqrt (variances(k)) * z;
  nuages{k} = x(indices);
end
```

![Observations bruitées superposées aux points de référence pour les variances 0,01, 0,05, 0,25 et 0,50](../figures/q1_observations_bruitees_comparaison.png)

*Figure 2 — Les `+` et les cercles représentent les références sans bruit. Les petits points bleus et orange représentent respectivement les observations bruitées de $E^+$ et $E^-$. Les quatre graphiques sont à la même échelle.*

#### 5. Comparer les quatre niveaux de bruit

Pour vérifier la séparabilité des points simulés, on cherche une droite $\mathbf{w}^{\mathsf T}\mathbf{x}+b=0$ qui place toutes les observations du bon côté. Cela revient à chercher une marge $t>0$ telle que, pour chaque observation :

$$
d(n)\bigl(\mathbf{w}^{\mathsf T}\mathbf{x}(n)+b\bigr)\ge t.
$$

Dans Octave, on maximise $t$ en bornant les coefficients de $\mathbf{w}$ entre $-1$ et $1$. Cette borne fixe une échelle sans exclure de droite séparatrice : on peut toujours multiplier ses coefficients et son biais par un même facteur positif. Si la meilleure marge vaut zéro à la précision numérique, aucune droite ne sépare strictement les deux classes de l'échantillon.

| Variance $\sigma_v^2$ | Marge maximale | Observation                                                                                  |
|:---------------------:|:--------------:| -------------------------------------------------------------------------------------------- |
| $0{,}01$              | $0{,}451161$   | Les nuages restent proches de leurs références. Une droite sépare les deux classes simulées. |
| $0{,}05$              | $0{,}072312$   | Les nuages s'étalent. Une droite les sépare encore, mais la marge est plus faible.           |
| $0{,}25$              | $0$            | Les nuages s'étalent et se chevauchent. Aucune droite ne sépare tous les points simulés.     |
| $0{,}50$              | $0$            | La dispersion et le chevauchement sont plus marqués. Les classes restent non séparables.     |

La séparabilité observée à faible bruit concerne **ces 1 000 observations**, pas toutes les observations possibles : même avec une faible variance, un bruit gaussien peut produire des écarts importants.

### Troisième étape : calculer les probabilités des deux classes

#### 6. Expressions générales de $P_+$ et $P_-$

Pour une observation reçue $\mathbf{x}(n)$, on cherche la probabilité que le symbole émis ait été $+1$ ou $-1$ **sachant ce qu'on a reçu** :

$$
\mathbf{P}(n)=\begin{bmatrix}P_+(n)\\P_-(n)\end{bmatrix},
\qquad
P_+(n)=\Pr\bigl(d(n)=+1\mid \mathbf{x}(n)\bigr),
\qquad
P_-(n)=\Pr\bigl(d(n)=-1\mid \mathbf{x}(n)\bigr).
$$

Si le motif émis était $\mathbf{D}_i^\pm$, le point reçu serait le point de référence $\mathbf{C}_i^\pm$ auquel on ajoute du bruit. Avec un bruit blanc gaussien de variance $\sigma_v^2$, la densité de l'observation pour ce motif est :

$$
p\bigl(\mathbf{x}(n)\mid \mathbf{D}_i^\pm\bigr)
=\frac{1}{(2\pi\sigma_v^2)^{P/2}}
\exp\!\left(-\frac{\|\mathbf{x}(n)-\mathbf{C}_i^\pm\|^2}{2\sigma_v^2}\right).
$$

Plus l'observation est proche d'une référence, plus ce motif contribue au score de sa classe. Comme les symboles sont indépendants et équiprobables, tous les motifs ont le même poids *a priori*. Le facteur gaussien devant l'exponentielle est également le même pour tous les motifs. Ces deux facteurs s'annulent dans la normalisation de Bayes. Avec $K=2^{M+P-2}$ motifs par classe, on peut donc écrire :

$$
S_\pm(n)=\sum_{i=1}^{K}
\exp\!\left(-\frac{\|\mathbf{x}(n)-\mathbf{C}_i^\pm\|^2}{2\sigma_v^2}\right),
$$

$$
P_+(n)=\frac{S_+(n)}{S_+(n)+S_-(n)},
\qquad
P_-(n)=\frac{S_-(n)}{S_+(n)+S_-(n)}.
$$

Ici, $P_+(n)$ est la probabilité que le symbole émis soit $+1$ (classe $E^+$), sachant qu'on a reçu $\mathbf{x}(n)$, et $P_-(n)$ est la probabilité que le symbole émis soit $-1$ (classe $E^-$), sachant qu'on a reçu la même observation.

On additionne donc les contributions de **tous les motifs** de chaque classe, pas seulement celle du point le plus proche. Les deux probabilités vérifient $P_+(n)+P_-(n)=1$.

#### 7. Application numérique

Pour notre canal $c=[1\,;\,0{,}5]$ avec $M=P=2$, prenons la 491ᵉ observation du panneau de la figure 2 où $\sigma_v^2=0{,}25$. Ses coordonnées sont $\mathbf{x}(n)\approx[-0{,}356193\,;\,-0{,}572945]^\mathsf{T}$. Pour la référence $(0{,}5\,;\,-0{,}5)$ de la classe $E^+$, le carré de la distance vaut :

$$
(-0{,}356193-0{,}5)^2+(-0{,}572945-(-0{,}5))^2\approx 0{,}738388.
$$

En répétant ce calcul pour les huit références, dans l'ordre du tableau de l'étape 2, on obtient :

| Classe | Carrés des distances aux quatre références                | Score $S_\pm$ |
|:------:|:--------------------------------------------------------- | -------------:|
| $E^+$  | $7{,}742554$ ; $4{,}596665$ ; $0{,}738388$ ; $1{,}592499$ | $0{,}269853$  |
| $E^-$  | $4{,}317781$ ; $1{,}171891$ ; $1{,}313614$ ; $2{,}167725$ | $0{,}181516$  |

Pour obtenir les scores du tableau, on applique $\exp(-\text{distance}^2/0{,}5)$ à chaque référence, car $2\sigma_v^2=0{,}5$, puis on additionne les quatre contributions de chaque classe. Par exemple, la référence à une distance au carré d'environ $0{,}738388$ contribue pour $\exp(-0{,}738388/0{,}5)\approx 0{,}228373$. Après normalisation :

$$
P_+(n)\approx\frac{0{,}269853}{0{,}269853+0{,}181516}\approx 0{,}597854,
\qquad
P_-(n)\approx 0{,}402146.
$$

Pour cette observation, le modèle favorise légèrement le symbole $+1$ : il lui attribue une probabilité d'environ $59{,}8\,\%$.

**Code GNU Octave utilisé — calcul des probabilités :** `X` contient une observation par colonne et `ref_plus` repère les références de $E^+$. Avant l'exponentielle, on soustrait à chaque distance au carré la plus petite distance au carré de la même colonne. Cela multiplie tous les poids d'une observation par le même facteur et ne change pas les probabilités. Le poids le plus grand vaut alors $1$, même lorsque la variance est très faible.

```matlab
function P_post = posterieurs_map (X, references, ref_plus, variance)
  % Distances au carré : ligne i = motif i, colonne n = observation n.
  D2 = zeros (size (references, 2), size (X, 2));
  for i = 1:size (references, 2)
    D2(i, :) = sum ((X - references(:, i)).^2, 1);
  end

  % On retire la plus petite distance de chaque colonne avant l'exponentielle.
  poids = exp (-(D2 - min (D2, [], 1)) / (2 * variance));
  scores = [sum(poids(ref_plus, :), 1); sum(poids(~ref_plus, :), 1)];
  P_post = scores ./ sum (scores, 1);
endfunction
```

Pour chaque panneau de la figure 2, on applique ce calcul aux $1\,000$ observations. La matrice `P_post` conserve une observation par colonne, avec $P_+$ sur la première ligne et $P_-$ sur la seconde.

#### 8. Représenter $P_+$ dans le plan des observations

La carte reprend les mêmes observations et les mêmes axes que la figure 2. Chaque pastille est colorée d'après le $P_+$ calculé à ses coordonnées exactes, et non d'après la classe réellement émise. Le fond est obtenu en appliquant la même formule sur une grille régulière du plan $(x(n),x(n-1))$ ; il ne s'agit pas d'une interpolation entre les observations.

![Carte de P+ pour les quatre variances de la figure 2, avec les observations bruitées superposées](../figures/q1_carte_pplus.png)

*Figure 3 — Échelle commune : rouge pour $P_+$ proche de $0$, blanc pour $P_+\approx 0{,}5$, bleu pour $P_+$ proche de $1$. Les `+` et les cercles indiquent les références sans bruit de $E^+$ et $E^-$, respectivement.*

À faible variance, le passage du rouge au bleu est abrupt. Quand la variance augmente, la zone claire s'élargit : sur une plus grande partie du plan, les deux symboles ont des probabilités comparables.

### Quatrième étape : prendre une décision MAP et mesurer le TEB

#### 9. Règle de décision MAP

Pour chaque observation $\mathbf{x}(n)$, la règle MAP (*maximum a posteriori*) estime le symbole émis en choisissant celui qui a la plus grande probabilité a posteriori :

$$
\widehat d_{\mathrm{MAP}}(n)=
\begin{cases}
+1 & \text{si } P_+(n)\ge P_-(n),\\
-1 & \text{si } P_+(n)< P_-(n).
\end{cases}
$$

Puisque $P_+(n)+P_-(n)=1$, cela revient à comparer $P_+(n)$ au seuil $0{,}5$. Si l'on choisit $+1$, la probabilité de se tromper est $P_-(n)$ ; si l'on choisit $-1$, c'est $P_+(n)$. La règle MAP choisit donc l'option qui minimise la probabilité d'erreur pour cette observation. En cas d'égalité, les deux choix ont le même risque ; on retient $+1$ par convention.

Pour la 491ᵉ observation étudiée plus haut, $P_+(n)\approx 0{,}597854>0{,}5$, donc le MAP décide $+1$. Or le symbole effectivement émis était $-1$ : ce point compte comme une erreur. Un symbole peut être le plus probable selon le modèle sans être celui qui a réellement été émis.

#### 10. Taux d'erreur binaire sur les observations simulées

On compare chaque décision $\widehat d_{\mathrm{MAP}}(n)$ au symbole émis $d(n)$ pour la même observation. Le taux d'erreur binaire (TEB) est la proportion de décisions incorrectes :

$$
\mathrm{TEB}_{\mathrm{MAP}}=
\frac{1}{N}\sum_{n\,\text{observé}}\mathbf{1}\!\left[\widehat d_{\mathrm{MAP}}(n)\ne d(n)\right],
$$

où l'indicateur vaut $1$ en cas d'erreur et $0$ sinon. On effectue ce calcul séparément pour les $N=1\,000$ observations de chaque panneau de la figure 2.

| Variance du bruit $\sigma_v^2$ | Décisions incorrectes | TEB du MAP    |
|:------------------------------:| ---------------------:| -------------:|
| $0{,}01$                       | $0/1\,000$            | $0{,}00\,\%$  |
| $0{,}05$                       | $0/1\,000$            | $0{,}00\,\%$  |
| $0{,}25$                       | $38/1\,000$           | $3{,}80\,\%$  |
| $0{,}50$                       | $102/1\,000$          | $10{,}20\,\%$ |

Par exemple, à la variance $0{,}25$, les $38$ décisions incorrectes donnent $38/1\,000=0{,}038$, soit $3{,}80\,\%$. Le TEB mesuré augmente aux deux variances les plus élevées, où les nuages des deux classes se chevauchent. Aux deux faibles variances, $0\,\%$ signifie seulement qu'aucune erreur n'a été observée dans cet échantillon, pas que la probabilité d'erreur est nulle.

**Code utilisé** : `etiquettes` contient les symboles réellement émis. Ils ne servent pas à prendre la décision MAP, mais seulement à vérifier si elle est correcte.

```matlab
% Une décision MAP par observation, puis un TEB par variance.
decisions_map = cell (size (variances));
nb_erreurs_map = zeros (size (variances));
teb_map = zeros (size (variances));
for k = 1:numel (variances)
  P_post = posterieurs_map (nuages{k}, references, ref_plus, variances(k));
  decisions_map{k} = 2 * (P_post(1, :) >= P_post(2, :)) - 1;
  nb_erreurs_map(k) = nnz (decisions_map{k} ~= etiquettes);
  teb_map(k) = nb_erreurs_map(k) / numel (etiquettes);
  fprintf ("Variance = %.2f | MAP : %d/%d erreurs | TEB = %.2f %%\n", ...
           variances(k), nb_erreurs_map(k), numel (etiquettes), 100*teb_map(k));
end
```

### Cinquième étape : tracer la frontière de décision bayésienne

#### 11. Chercher les points où les deux probabilités sont égales

La décision MAP dépend du signe de l'écart $\Delta(\mathbf{x})=P_+(\mathbf{x})-P_-(\mathbf{x})$. La frontière sépare les régions où le modèle favorise respectivement $E^+$ et $E^-$ :

$$
\mathcal{F}_{\mathrm{MAP}}=
\left\{\mathbf{x}\;\middle|\;\Delta(\mathbf{x})=0\right\}
=\left\{\mathbf{x}\;\middle|\;P_+(\mathbf{x})=P_-(\mathbf{x})=0{,}5\right\}.
$$

Pour chaque variance, on réutilise la grille de calcul de la figure 3 : $641\times641$ points, régulièrement espacés entre $-4$ et $4$ sur chaque axe. Comme la grille ne tombe pas nécessairement sur la frontière, on retient les points vérifiant $|\Delta|<\varepsilon$. Avec $\varepsilon=0{,}10$, cela revient à retenir les points où $0{,}45<P_+<0{,}55$. La bande grise montre cette **zone de quasi-égalité** ; le trait noir fournit une estimation plus précise de la frontière en interpolant le niveau $\Delta=0$ entre les points voisins de la grille. La tolérance sert uniquement au tracé et ne change ni la décision MAP ni le TEB.

**Calcul Octave pour une variance.** On évalue les probabilités sur la grille, puis on calcule l'écart à partir de $P_+$, puisque $P_-=1-P_+$.

```matlab
variance = 0.05;
axe = linspace (-4, 4, 641);
[G1, G2] = meshgrid (axe, axe);
P_grille = posterieurs_map ([G1(:).'; G2(:).'], references, ref_plus, variance);
ecart = reshape (2 * P_grille(1, :) - 1, size (G1));
quasi_egalite = abs (ecart) < 0.10;
regions = 1 + 2 * (ecart >= 0);
regions(quasi_egalite) = 2;
% Niveau zéro de l'écart : frontière de décision.
frontiere = contourc (axe, axe, ecart, [0, 0]);
```

![Frontière bayésienne et zones de quasi-égalité pour les quatre variances de la figure 2](../figures/q1_frontieres_bayesiennes.png)

*Figure 4 — En noir : frontière estimée. En gris : zone de quasi-égalité. Les fonds rose et bleu clair indiquent les régions de décision $E^-$ et $E^+$ hors de la bande grise. Les pastilles sont colorées selon le symbole réellement émis. Les cercles et les `+` indiquent les références sans bruit.*

La frontière **n'est pas une droite** : elle est presque verticale aux extrémités du tracé, mais oblique près de l'origine. Lorsque le bruit augmente, les coudes s'arrondissent et la bande grise s'élargit. Aux variances $0{,}25$ et $0{,}50$, certaines pastilles se trouvent du côté opposé à celui de leur classe réelle : ce sont les erreurs MAP mesurées à l'étape précédente.

#### 12. Agrandissement central des quatre cas

Pour comparer l'épaisseur de la bande grise, on affiche la même fenêtre autour de l'origine dans les quatre cas : de $-0{,}4$ à $0{,}4$ sur chaque axe. On recalcule $P_+$ sur une grille locale de $1\,001\times1\,001$ points pour mieux distinguer la bande aux faibles variances. La tolérance reste $\varepsilon=0{,}10$.

![Agrandissements centraux de la bande de quasi-égalité pour les quatre variances](../figures/q1_frontieres_zoom_central.png)

*Figure 5 — Zone grise : $0{,}45<P_+<0{,}55$. Le trait noir et les marqueurs de la figure 4 ne sont pas reportés dans ces vues pour ne pas masquer la bande.*

Sur la coupe horizontale $x(n-1)=0$, la largeur de la bande passe d'environ $0{,}004$ à la variance $0{,}01$ à $0{,}162$ à la variance $0{,}50$. Comme le seuil et l'échelle restent les mêmes, l'élargissement traduit bien une zone d'incertitude plus étendue, et non un effet d'affichage.

### Sixième étape : comparer le filtre de Wiener au classifieur MAP

#### 13. Calculer les coefficients et la droite de décision de Wiener

Le filtre de Wiener estime le symbole courant $d(n)$ par une combinaison linéaire des échantillons reçus : $y(n)=\mathbf{w}^{\mathsf T}\mathbf{x}(n)$. Il choisit les coefficients $\mathbf{w}$ qui minimisent l'erreur quadratique moyenne $\mathbb{E}[(d(n)-y(n))^2]$. En annulant la dérivée de ce critère par rapport à $\mathbf{w}$, on obtient :

$$
R_x\,\mathbf{w}_{\mathrm{opt}}=\mathbf{p}_{xd},
\qquad R_x=\mathbb{E}[\mathbf{x}(n)\mathbf{x}(n)^{\mathsf T}],
\qquad \mathbf{p}_{xd}=\mathbb{E}[\mathbf{x}(n)d(n)].
$$

Les symboles sont indépendants, centrés et de variance $1$, et le bruit blanc est indépendant des symboles. Ainsi, $R_x=CC\,CC^{\mathsf T}+\sigma_v^2 I_P$. Comme $d(n)$ est le premier symbole du motif, $\mathbf{p}_{xd}$ est la première colonne de $CC$. Après le filtrage, on décide $+1$ si $y(n)\ge 0$ et $-1$ sinon. La frontière est donc l'ensemble des points où $\mathbf{w}_{\mathrm{opt}}^{\mathsf T}\mathbf{x}=0$ : c'est une droite passant par l'origine pour $P=2$.

**Application numérique.** Pour le canal $c=[1\,;\,0{,}5]$ et la variance $\sigma_v^2=0{,}25$ :

$$
\begin{bmatrix}1{,}50 & 0{,}50\\0{,}50 & 1{,}50\end{bmatrix}
\mathbf{w}_{\mathrm{opt}}=\begin{bmatrix}1\\0\end{bmatrix}
\quad\Longrightarrow\quad
\mathbf{w}_{\mathrm{opt}}=\begin{bmatrix}0{,}75\\-0{,}25\end{bmatrix}.
$$

Le score vaut donc $y(n)=0{,}75\,x(n)-0{,}25\,x(n-1)$ et la droite de décision est $x(n)=x(n-1)/3$ pour cette variance.

**Code utilisé**  : l'opérateur `\` résout le système sans calculer explicitement l'inverse de $R_x$. Chaque colonne de `X` contient une observation.

```matlab
  R_x = CC * CC.' + variances(k) * eye (P);
  w = R_x \ CC(:, 1);
  poids_wiener(:, k) = w;
  scores = w.' * X;
  decisions_wiener{k} = 2 * (scores >= 0) - 1;
  erreurs_wiener(k) = nnz (decisions_wiener{k} ~= etiquettes);
```

#### 14. Comparer les frontières et les taux d'erreur

Pour chacune des six variances, les deux méthodes sont testées sur les mêmes $1\,000$ observations. Les quatre premiers cas reprennent les observations de la figure 2 ; pour les deux derniers, on garde le même canal, les mêmes symboles et le même bruit normalisé, dont on augmente l'amplitude. La frontière de Wiener est une droite, alors que la frontière MAP change de direction selon la position dans le plan.

![Comparaison des frontières de Wiener et du MAP pour les six variances](../figures/q1_comparaison_wiener_map_6_variances.png)

*Figure 6 — La droite de Wiener est en vert pointillé et la frontière MAP en noir. Les observations sont colorées selon le symbole réellement émis. La dernière rangée utilise une échelle plus large pour afficher tous les points.*

| Variance du bruit $\sigma_v^2$ | Erreurs MAP sur $1\,000$ | TEB du MAP    | Erreurs Wiener sur $1\,000$ | TEB de Wiener |
|:------------------------------:| ------------------------:| -------------:| ---------------------------:| -------------:|
| $0{,}01$                       | $0$                      | $0{,}00\,\%$  | $0$                         | $0{,}00\,\%$  |
| $0{,}05$                       | $0$                      | $0{,}00\,\%$  | $0$                         | $0{,}00\,\%$  |
| $0{,}25$                       | $38$                     | $3{,}80\,\%$  | $43$                        | $4{,}30\,\%$  |
| $0{,}50$                       | $102$                    | $10{,}20\,\%$ | $98$                        | $9{,}80\,\%$  |
| $0{,}75$                       | $147$                    | $14{,}70\,\%$ | $146$                       | $14{,}60\,\%$ |
| $1{,}00$                       | $174$                    | $17{,}40\,\%$ | $185$                       | $18{,}50\,\%$ |

Aux deux plus faibles variances, aucune erreur n'est observée. Ensuite, les deux classes se recouvrent davantage à mesure que la variance augmente, et le TEB monte pour les deux méthodes. À $0{,}25$, le MAP fait cinq erreurs de moins ; à $0{,}50$ et à $0{,}75$, Wiener en fait respectivement quatre et une de moins. À $1{,}00$, le MAP fait onze erreurs de moins que Wiener, soit un écart de $1{,}10$ point de pourcentage sur cet échantillon.

Le fait que Wiener fasse légèrement moins d'erreurs dans deux simulations ne contredit pas l'optimalité du MAP : pour le modèle considéré, le MAP minimise la probabilité d'erreur en moyenne, pas nécessairement le nombre d'erreurs sur un échantillon particulier. Wiener, lui, minimise l'erreur quadratique du score avant la décision binaire.

### Septième étape : construire une droite à marge maximale et la comparer à Wiener

#### 15. Chercher la bande vide la plus large entre les classes

On place deux droites d'appui parallèles : l'une touche le point de $E^+$ le plus proche de $E^-$ dans la direction choisie, l'autre touche le point de $E^-$ le plus proche de $E^+$. Si une bande vide subsiste entre les deux, la droite au milieu sépare les classes. Notre méthode consiste à tourner les deux droites ensemble pour rendre cette bande aussi large que possible.

Pour une normale unitaire $\mathbf{w}(\theta)=[\cos\theta,\;\sin\theta]^{\mathsf T}$, on projette chaque observation $\mathbf{x}(n)$ sur cette normale. Les deux droites d'appui ont pour coordonnées projetées $a_+$ et $a_-$ :

$$
a_+(\theta)=\min_{n:\,d(n)=+1}\mathbf{w}(\theta)^{\mathsf T}\mathbf{x}(n),
\qquad
a_-(\theta)=\max_{n:\,d(n)=-1}\mathbf{w}(\theta)^{\mathsf T}\mathbf{x}(n).
$$

Si $g(\theta)=a_+(\theta)-a_-(\theta)>0$, la bande sépare les deux classes. Pour cette orientation, on maximise la distance au point le plus proche en plaçant la droite à égale distance des deux appuis. On obtient alors le seuil $\tau=(a_++a_-)/2$ et la marge perpendiculaire $\gamma=g/2$. La droite de décision est $\mathbf{w}^{\mathsf T}\mathbf{x}=\tau$ ; on décide $+1$ si la projection atteint ou dépasse $\tau$, et $-1$ sinon. Contrairement à la droite de Wiener, cette droite n'est pas contrainte de passer par l'origine.

**Code utilisé.** On parcourt un tour complet par pas de $0{,}1^\circ$, puis on affine autour du meilleur angle de la grille avec `fminbnd`, en minimisant l'opposé de l'écart.

```matlab
X_plus = X(:, plus);
X_moins = X(:, !plus);
projeter = @(theta, points) [cos(theta), sin(theta)] * points;
ecart = @(theta) min (projeter (theta, X_plus)) - max (projeter (theta, X_moins));
pas = pi / 1800;
angles = (0:3599) * pas;
[~, k] = max (arrayfun (ecart, angles));
theta = fminbnd (@(a) -ecart (a), angles(k)-pas, angles(k)+pas, ...
                optimset ("TolX", 1e-12));
if ecart (angles(k)) > ecart (theta)
  theta = angles(k);
endif
w_marge = [cos(theta); sin(theta)];
a_plus = min (w_marge.' * X_plus);
a_moins = max (w_marge.' * X_moins);
seuil = (a_plus + a_moins) / 2;
```

#### 16. Comparer la droite proposée à Wiener

On reprend uniquement la variance $\sigma_v^2=0{,}05$ et les $1\,000$ observations correspondantes de la figure 2. Pour le canal $c=[1\,;\,0{,}5]$, les deux coordonnées sont $x(n)=d(n)+0{,}5d(n-1)+v(n)$ et $x(n-1)=d(n-1)+0{,}5d(n-2)+v(n-1)$. C'est toujours le symbole courant $d(n)$ qui donne l'étiquette de la fenêtre.

On obtient $\mathbf{w}=[0{,}860921\,;\,-0{,}508739]$ et $\tau=-0{,}018346$. La bande a une largeur de $0{,}124510$ : la marge de notre droite vaut donc $0{,}062255$. Pour appliquer la même mesure à Wiener, on normalise son vecteur $\mathbf{w}_\mathrm{W}$ à la norme $1$ et on garde son seuil nul. Pour les deux droites, la marge est le minimum de la distance signée $d(n)(\mathbf{w}^{\mathsf T}\mathbf{x}(n)-\tau)$ sur le nuage.

![Droites de décision proposées et de Wiener, avec un zoom sur la bande séparatrice](../figures/q1_comparaison_separateur_marge.png)

*Figure 7 — À gauche, le nuage de la figure 2 à la variance $0{,}05$ et les deux droites. À droite, le zoom est tourné pour mettre la droite proposée à l'horizontale. Les deux limites pointillées de la bande grisée sont les droites d'appui ; les points qu'elles touchent sont entourés.*

| Mesure sur les $1\,000$ observations | Droite proposée | Wiener       |
|:------------------------------------ | ---------------:| ------------:|
| Distance au point le plus proche     | $0{,}062255$    | $0{,}007000$ |
| Erreurs de décision                  | $0$             | $0$          |

Les deux droites séparent le nuage, mais la plus petite distance à notre droite est environ $8{,}9$ fois celle de Wiener. La marge donne ici une comparaison que le nombre d'erreurs sur ce nuage ne montre pas.

**Vérification complémentaire du TEB.** Sans réajuster les droites ni changer la variance, on les teste sur le même million d'observations indépendantes. Pour chaque essai, on tire de nouveau le triplet $(d(n),d(n-1),d(n-2))$ et les deux composantes de bruit. Notre droite commet $2\,651$ erreurs, soit un TEB de $0{,}2651\,\%$, contre $484$ erreurs et un TEB de $0{,}0484\,\%$ pour Wiener.

**Bilan.** Notre droite est meilleure selon la marge géométrique sur le nuage séparable, mais Wiener donne un TEB plus faible sur les données nouvelles. La méthode maximise l'écart entre les points les plus proches dans un échantillon fini ; elle ne cherche pas à minimiser la probabilité d'erreur avec du bruit gaussien.

### Huitième étape : construire une droite qui minimise le TEB théorique

#### 17. Calculer la probabilité d'erreur d'une droite

La méthode géométrique dépend des points extrêmes du nuage. Cette fois, on utilise les références non bruitées et le modèle du bruit pour calculer la probabilité qu'une nouvelle observation tombe du mauvais côté de la droite. Les $1\,000$ observations ne servent pas à choisir cette droite.

**Expression générale.** Pour la droite $\mathbf{w}^{\mathsf T}\mathbf{x}=\tau$, la décision est $+1$ si $\mathbf{w}^{\mathsf T}\mathbf{x}-\tau\geq 0$, et $-1$ sinon. Soient $\mathbf{C}_i$ le point non bruité du motif $i$ et $s_i=d(n)\in\{-1,+1\}$ son étiquette. Le bruit projeté sur $\mathbf{w}$ a pour variance $\sigma_v^2\lVert\mathbf{w}\rVert^2$, car les composantes du bruit blanc gaussien sont indépendantes. Une erreur se produit lorsque le score signé $s_i(\mathbf{w}^{\mathsf T}\mathbf{x}-\tau)$ est négatif. La moyenne de ce score, connaissant le motif, est $s_i(\mathbf{w}^{\mathsf T}\mathbf{C}_i-\tau)$. On obtient ainsi :

$$
P(\text{erreur}\mid i)=Q\!\left(\frac{s_i(\mathbf{w}^{\mathsf T}\mathbf{C}_i-\tau)}{\sigma_v\,\lVert\mathbf{w}\rVert}\right),
\qquad
\mathrm{TEB}_{\mathrm{th}}(\mathbf{w},\tau)=\frac{1}{2^{M+P-1}}\sum_i P(\text{erreur}\mid i),
$$

où $Q(t)=P(Z>t)=\tfrac{1}{2}\operatorname{erfc}(t/\sqrt{2})$ pour $Z\sim\mathcal{N}(0,1)$. La moyenne est uniforme parce que les motifs de symboles sont équiprobables.

**Application au canal $c=[1\,;\,0{,}5]$.** Les deux classes ont des références symétriques par rapport à l'origine. On se limite donc ici, comme pour Wiener, aux droites de seuil nul, $x(n)=\alpha x(n-1)$. Avec $\mathbf{w}=[1\,;\,-\alpha]$, le score avant la décision devient :

$$
x(n)-\alpha x(n-1)=d(n)+(0{,}5-\alpha)d(n-1)-0{,}5\alpha d(n-2)
+\underbrace{v(n)-\alpha v(n-1)}_{\text{variance }\sigma_v^2(1+\alpha^2)}.
$$

Pour chacun des huit triplets $(d(n),d(n-1),d(n-2))$, on calcule la partie non bruitée de ce score, on la multiplie par $d(n)$, puis on applique la formule de probabilité d'erreur. La variance du bruit après projection dépend elle aussi de $\alpha$ ; il ne suffit donc pas d'annuler le coefficient de $d(n-1)$ pour minimiser le TEB.

#### 18. Trouver la pente optimale et comparer les trois droites

On écrit $\alpha=\tan\theta$ pour couvrir toutes les pentes avec des angles entre $-90^\circ$ et $90^\circ$. On balaie cet intervalle par pas de $0{,}1^\circ$, puis on affine autour du meilleur angle avec `fminbnd`. On évalue aussi explicitement la pente de Wiener : elle fait partie des candidates et fournit la valeur de référence à battre.

**Code GNU Octave — calcul du TEB et recherche de la pente :**

```matlab
teb_theorique = @(w, tau) mean (0.5 * erfc ( ...
  classes .* (w.' * references - tau) / (sqrt (2 * variance) * norm (w))));
normale = @(a) [cos(a); -sin(a)];
risque = @(a) teb_theorique (normale (a), 0);
angles_teb = linspace (-pi/2, pi/2, 1801);
[~, k] = min (arrayfun (risque, angles_teb));
theta_affine = fminbnd (risque, angles_teb(k-1), angles_teb(k+1), ...
                        optimset ("TolX", 1e-12));
theta_wiener = atan2 (-w_wiener(2), w_wiener(1));
candidats = [angles_teb(k), theta_affine, theta_wiener];
[~, k] = min (arrayfun (risque, candidats));
alpha_teb = tan (candidats(k));
```

À $\sigma_v^2=0{,}05$, le minimum numérique est atteint pour $\alpha\simeq 0{,}425012$, contre $0{,}384615$ pour Wiener. La nouvelle droite est donc **$x(n)=0{,}425012\,x(n-1)$**.

![TEB théorique en fonction de la pente, avec la valeur de Wiener et le minimum](../figures/q1_optimisation_teb_theorique.png)

*Figure 8 — Zoom sur le TEB théorique autour de son minimum. La courbe ne concerne que les droites de seuil nul. Pour évaluer le TEB de la droite géométrique, on conserve son seuil non nul et on applique la formule générale.*

Les trois droites séparent sans erreur les $1\,000$ observations du nuage initial. On les compare ensuite sur exactement les mêmes $1\,000\,000$ observations indépendantes qu'à l'étape précédente, sans modifier les droites après le test.

| Mesure à $\sigma_v^2=0{,}05$     | Droite géométrique | Wiener          | Droite à TEB minimal |
|:-------------------------------- | ------------------:| ---------------:| --------------------:|
| Marge sur le nuage initial       | $0{,}062255$       | $0{,}007000$    | $0{,}014742$         |
| TEB théorique                    | $0{,}26019\,\%$    | $0{,}04974\,\%$ | $0{,}04688\,\%$      |
| Erreurs sur $1\,000\,000$ essais | $2\,651$           | $484$           | $438$                |
| TEB mesuré sur ces essais        | $0{,}2651\,\%$     | $0{,}0484\,\%$  | $0{,}0438\,\%$       |

**Bilan.** La droite géométrique garde la plus grande marge sur le nuage initial. La droite théorique, en revanche, abaisse le TEB prédit de Wiener d'environ $5{,}8\,\%$ en relatif, soit $0{,}00286$ point de pourcentage. Sur le même test indépendant, elle fait aussi $46$ erreurs de moins. Maximiser la marge sur un nuage et minimiser le TEB sous le modèle gaussien sont donc deux objectifs distincts.

![Les trois droites de décision sur le nuage initial, avec un zoom pour distinguer leurs pentes](../figures/q1_comparaison_trois_droites.png)

*Figure 9 — Droites géométrique, de Wiener et à TEB théorique minimal sur les mêmes $1\,000$ observations à $\sigma_v^2=0{,}05$. Le zoom à droite montre que la droite à TEB minimal reste proche de celle de Wiener.*

### Neuvième étape : faire varier le canal et le bruit ($M=P=2$)

#### 19. Observer la disposition des classes et mesurer leur séparabilité

On garde $c(0)=1$ et on essaie quatre valeurs de $c(1)$ différentes de celle du canal initial : $0{,}2$, $2$, $1{,}2$ et $-1$. Pour chaque canal, on compare les variances $\sigma_v^2\in\{0{,}05;\,0{,}25;\,0{,}50;\,1{,}00\}$. Les nuages de $1\,000$ observations utilisent les mêmes symboles et le même bruit normalisé : seuls le canal et l'amplitude du bruit changent.

On reprend l'écart signé de l'étape 15 : $g_{\max}=\max_{\theta}(a_+(\theta)-a_-(\theta))$. Un écart strictement positif indique que les points considérés sont linéairement séparables ; s'il est négatif, les projections des deux classes se recouvrent quelle que soit l'orientation. Pour les références non bruitées, les deux classes sont symétriques par rapport à l'origine. Pour une normale unitaire $\mathbf w=[w_1\,;\,w_2]$, l'écart s'écrit alors :

$$
g_0(\mathbf w)=2\bigl(w_1-|c(1)w_1+w_2|-|c(1)w_2|\bigr).
$$

En effet, dans $E^+$, le score vaut $w_1+(c(1)w_1+w_2)d(n-1)+c(1)w_2d(n-2)$. On peut choisir les signes de $d(n-1)$ et de $d(n-2)$ indépendamment pour obtenir sa valeur minimale ; la symétrie donne ensuite l'appui de $E^-$. On maximise l'écart sur les références puis sur le nuage bruité, avec le balayage angulaire et l'affinage de l'étape 15.

Dans les figures 10 à 13, les observations sont représentées par des points, les références non bruitées par des cercles et la frontière MAP $P(E^+\mid\mathbf x)=0{,}5$ par un trait noir. Le trait vert correspond à Wiener et le trait orange à la droite à TEB théorique minimal. Les panneaux utilisent la même échelle. Les valeurs de $g_{\max}$ sont mesurées sur les nuages affichés ; les TEB sont mesurés sur **un million de fenêtres indépendantes** par couple canal–variance, communes aux trois méthodes. On recalcule les deux droites pour chaque couple. La droite géométrique de l'étape 15 n'est pas tracée ici : sa construction suppose une bande vide, qui n'existe pas dans la plupart des cas étudiés.

##### Canal $\mathbf c=[1\,;\,0{,}2]$ — faible interférence

![Nuages et frontières du canal [1 ; 0,2] aux quatre variances](../figures/q1_geometrie_canal_1_0p2_4_variances.png)

*Figure 10 — Canal à faible interférence aux quatre variances de bruit.*

| $\sigma_v^2$ | $g_{\max}$ du nuage | TEB MAP (%) | TEB Wiener (%) | TEB de la droite théorique (%) |
| ------------:| -------------------:| -----------:| --------------:| ------------------------------:|
| $0{,}05$     | $+0{,}621594$       | 0,0005      | 0,0004         | 0,0004                         |
| $0{,}25$     | $-1{,}034238$       | 2,3329      | 2,4393         | 2,4399                         |
| $0{,}50$     | $-2{,}207088$       | 8,0538      | 8,1400         | 8,1403                         |
| $1{,}00$     | $-3{,}898972$       | 16,0796     | 16,0986        | 16,0992                        |

Les références sont bien séparées ($g_{\max}=1{,}882715$). Le nuage reste séparable à $0{,}05$, mais plus à $0{,}25$. Les trois méthodes restent proches sur toute la plage : à $0{,}05$, l'écart apparent entre MAP et les droites ne représente qu'une erreur sur un million (cinq contre quatre).

##### Canal $\mathbf c=[1\,;\,2]$ — quatre colonnes de classes alternées

![Nuages et frontières du canal [1 ; 2] aux quatre variances](../figures/q1_geometrie_canal_1_2_4_variances.png)

*Figure 11 — Pour le canal $[1\,;\,2]$, la frontière MAP forme un zigzag net à faible bruit, puis ses angles s'arrondissent à mesure que la variance augmente.*

| $\sigma_v^2$ | $g_{\max}$ du nuage | TEB MAP (%) | TEB Wiener (%) | TEB de la droite théorique (%) |
| ------------:| -------------------:| -----------:| --------------:| ------------------------------:|
| $0{,}05$     | $-3{,}207856$       | 0,0005      | 30,4704        | 25,0499                        |
| $0{,}25$     | $-4{,}748300$       | 2,4285      | 34,7834        | 27,3512                        |
| $0{,}50$     | $-5{,}933129$       | 9,5101      | 35,5973        | 30,2901                        |
| $1{,}00$     | $-7{,}408133$       | 21,0891     | 35,6546        | 32,8875                        |

Sans bruit, les coordonnées sont $(d(n)+2d(n-1),\ d(n-1)+2d(n-2))$. Les quatre centres de $E^+$ se trouvent dans les colonnes $x(n)=-1$ et $3$, et ceux de $E^-$ dans les colonnes $-3$ et $1$. Sur la ligne $x(n-1)=1$, par exemple, les centres en $x(n)=-3$, $-1$ et $1$ sont de classes $E^-$, $E^+$ et $E^-$ : une seule droite ne peut pas produire ces deux changements de classe le long d'une ligne. Cela explique pourquoi il n'y a pas de séparation linéaire, même sans bruit ($g_{\max}=-2$), alors que les huit centres sont distincts. À $0{,}05$, le MAP s'intercale entre les groupes et ne fait que cinq erreurs sur un million, contre environ $25\,\%$ pour la droite optimisée et $30\,\%$ pour Wiener. À $1{,}00$, les groupes se recouvrent davantage, mais le MAP garde un avantage net sur les deux droites.

##### Canal $\mathbf c=[1\,;\,1{,}2]$ — classes entrecroisées

![Nuages et frontières du canal [1 ; 1,2] aux quatre variances](../figures/q1_geometrie_canal_1_1p2_4_variances.png)

*Figure 12 — Canal dont le coefficient retardé domine, aux quatre variances de bruit.*

| $\sigma_v^2$ | $g_{\max}$ du nuage | TEB MAP (%) | TEB Wiener (%) | TEB de la droite théorique (%) |
| ------------:| -------------------:| -----------:| --------------:| ------------------------------:|
| $0{,}05$     | $-1{,}574090$       | 2,5930      | 22,1274        | 22,0096                        |
| $0{,}25$     | $-3{,}051217$       | 10,2319     | 19,8182        | 19,5973                        |
| $0{,}50$     | $-4{,}056550$       | 17,9166     | 21,7948        | 21,5256                        |
| $1{,}00$     | $-5{,}461962$       | 24,3575     | 25,0557        | 24,8705                        |

Même les références ne sont pas linéairement séparables ($g_{\max}=-0{,}400000$). À faible bruit, le MAP peut passer entre les références centrales de classes opposées $(-0{,}2\,;\,0{,}2)$ et $(0{,}2\,;\,-0{,}2)$, tout en classant les groupes éloignés. C'est à $0{,}05$ que l'avantage est le plus net : $2{,}59\,\%$ contre environ $22\,\%$ pour les deux droites. À $1{,}00$, les groupes se mélangent et cet avantage est bien plus faible.

##### Canal $\mathbf c=[1\,;\,-1]$ — une référence commune aux deux classes

![Nuages et frontières du canal [1 ; -1] aux quatre variances, avec la référence commune à l'origine](../figures/q1_geometrie_canal_1_-1_4_variances.png)

*Figure 13 — Le losange à l'origine indique la référence commune aux deux classes.*

| $\sigma_v^2$ | $g_{\max}$ du nuage | TEB MAP (%) | TEB Wiener (%) | TEB de la droite théorique (%) |
| ------------:| -------------------:| -----------:| --------------:| ------------------------------:|
| $0{,}05$     | $-1{,}135393$       | 12,5821     | 12,5666        | 12,5656                        |
| $0{,}25$     | $-2{,}539980$       | 13,7661     | 14,3845        | 14,3559                        |
| $0{,}50$     | $-3{,}586358$       | 16,9257     | 17,7473        | 17,6773                        |
| $1{,}00$     | $-5{,}063374$       | 21,9627     | 22,4127        | 22,3406                        |

Ici, sans bruit, $(x(n),x(n-1))=(d(n)-d(n-1),\ d(n-1)-d(n-2))$. Les triplets $(+1,+1,+1)$ et $(-1,-1,-1)$ donnent tous deux $(0,0)$, bien que $d(n)$ soit opposé. Les classes n'ont donc aucune marge positive, même sans bruit ($g_{\max}=0$). Avec le bruit, les deux triplets produisent encore exactement la même distribution d'observations. Ils représentent $2/8$ des cas et sont impossibles à départager : la moitié de ces cas sera mal classée en moyenne. Le TEB de toute méthode fondée sur ces deux échantillons est donc **au moins $1/8=12{,}5\,\%$**. Le MAP mesuré à $0{,}05$ est déjà proche de ce plancher, contrairement au canal $[1\,;\,1{,}2]$, dont les références centrales restent distinctes.

#### 20. Comparer les TEB à RSB égal

**Expression générale.** Le RSB est défini par rapport à l'échantillon reçu $x(n)$ :

$$
\mathrm{RSB}_{\mathrm{dB}}=10\log_{10}\!\left(\frac{\mathbf c^{\mathsf T}R_d\,\mathbf c}{\sigma_v^2}\right).
$$

Ici $R_d=I_M$, car les symboles émis sont indépendants, équiprobables et de variance $1$. La puissance du signal non bruité vaut donc $\sum_{k=0}^{M-1}c(k)^2$, soit $1+c(1)^2$ pour nos canaux. On fixe les mêmes RSB, de $0$ à $12\,\mathrm{dB}$ par pas de $2\,\mathrm{dB}$, puis on déduit la variance de bruit propre à chaque canal :

```matlab
rsb_db = 0:2:12;
variances_rsb = sum (c.^2) * 10.^(-rsb_db/10);
```

À chaque couple canal–RSB, on suit le même protocole que pour les variances fixées : recalcul des droites et mesure des erreurs des trois méthodes sur les mêmes $1\,000\,000$ fenêtres indépendantes. L'angle de la droite théorique est déterminé par la formule gaussienne, pas par les fenêtres de test.

![Courbes de TEB en fonction du RSB pour MAP, Wiener et la droite théorique sur quatre canaux](../figures/q1_teb_rsb_4_canaux_avec_1_2.png)

*Figure 14 — TEB mesuré en fonction du RSB, avec la même échelle logarithmique dans les quatre panneaux. Les courbes de Wiener et de la droite théorique sont souvent presque superposées.*

| Canal $\mathbf c$ | MAP à $12\,\mathrm{dB}$ | Wiener à $12\,\mathrm{dB}$ | Droite théorique à $12\,\mathrm{dB}$ |
|:----------------- | -----------------------:| --------------------------:| ------------------------------------:|
| $[1\,;\,0{,}2]$   | $0{,}0044\,\%$          | $0{,}0056\,\%$             | $0{,}0056\,\%$                       |
| $[1\,;\,2]$       | $4{,}1648\,\%$          | $35{,}1635\,\%$            | $28{,}2962\,\%$                      |
| $[1\,;\,1{,}2]$   | $6{,}6699\,\%$          | $19{,}5985\,\%$            | $19{,}5065\,\%$                      |
| $[1\,;\,-1]$      | $12{,}7105\,\%$         | $12{,}8669\,\%$            | $12{,}8553\,\%$                      |

Avec $c(1)=1{,}2$, l'avantage de la frontière non linéaire augmente avec le RSB sur la plage testée : à $12\,\mathrm{dB}$, les deux droites restent près de $20\,\%$, contre $6{,}67\,\%$ pour le MAP. L'avantage est encore plus marqué avec $c(1)=2$ : la droite optimisée améliore Wiener de près de $7$ points, mais reste à plus de $24$ points du MAP. Avec $c(1)=-1$, le TEB tend plutôt à se rapprocher du plancher de $12{,}5\,\%$ expliqué ci-dessus.

#### 21. Tracer le TEB en fonction de la variance du bruit

La figure 15 reprend les TEB des quatre tableaux de l'étape 19. Cette fois, l'abscisse est la **variance de bruit** : à une même abscisse les canaux reçoivent le même niveau de bruit, mais pas nécessairement le même RSB, puisque leur puissance de signal diffère.

![TEB en fonction de la variance du bruit, un panneau par canal](../figures/q1_teb_variance_4_canaux_avec_1_2.png)

*Figure 15 — TEB mesuré aux variances $0{,}05$, $0{,}25$, $0{,}50$ et $1{,}00$. L'axe du TEB est logarithmique et commun aux quatre panneaux.*

Le TEB mesuré du MAP augmente avec la variance dans les quatre cas. Pour le canal $[1\,;\,1{,}2]$, le TEB des deux droites baisse d'abord légèrement entre $0{,}05$ et $0{,}25$, avant de remonter. Une droite classe déjà mal certaines références de ce canal : ajouter du bruit peut faire franchir la droite à une partie des observations issues de ces références, cette fois dans le bon sens. Enfin, quelques écarts minimes entre les méthodes s'inversent dans les essais finis : cela ne remet pas en cause l'optimalité moyenne du MAP, ni le fait que la droite théorique n'a pas un TEB prédit supérieur à celui de Wiener.

### Dixième étape : passer à trois coefficients et trois observations ($M=P=3$)

#### 22. Construire les références et visualiser les classes en 3D

**Expression générale.** Avec $M$ coefficients et $P$ échantillons reçus, la fenêtre dépend de $L=M+P-1$ symboles. On écrit $\mathbf x(n)=C\mathbf d_L(n)+\mathbf v_P(n)$ : la ligne $r$ de $C$ contient les coefficients du canal décalés de $r-1$ colonnes. Les $2^L$ mots binaires sont équiprobables et forment autant de motifs de référence, répartis en deux classes par le signe de $d(n)$.

**Application.** On prend $\mathbf c=[1\,;\,0{,}5\,;\,0{,}2]$ et $M=P=3$. On observe $\mathbf x(n)=[x(n),x(n-1),x(n-2)]^{\mathsf T}$ et les cinq symboles concernés sont $d(n)$, $d(n-1)$, $d(n-2)$, $d(n-3)$ et $d(n-4)$ :

$$
C=\begin{bmatrix}
1 & 0{,}5 & 0{,}2 & 0 & 0\\
0 & 1 & 0{,}5 & 0{,}2 & 0\\
0 & 0 & 1 & 0{,}5 & 0{,}2
\end{bmatrix}.
$$

On obtient $32$ points de référence distincts, $16$ par classe. Sans bruit, $x(n)\ge 1-0{,}5-0{,}2=0{,}3$ pour $E^+$ et $x(n)\le -0{,}3$ pour $E^-$. Le plan $x(n)=0$ sépare donc déjà les références.

![Deux vues des 32 centres de classe en 3D, sans points bruités](../figures/q1_canal_3d_1_0p5_0p2_centres.png)

*Figure 16 — Les $32$ centres sans bruit, vus sous deux angles. Chaque point correspond à un des mots binaires de longueur $5$ : $16$ centres bleus dans $E^+$ et $16$ rouges dans $E^-$. Aucun point bruité n'est tracé ici.*

Pour les nuages bruités, on reprend le critère de l'étape 19 : on cherche la normale unitaire qui maximise l'écart signé entre les projections des deux classes. En 3D, on balaie l'azimut et l'élévation puis on affine numériquement. Lorsqu'on ne trouve pas d'écart positif, on vérifie directement que les enveloppes convexes des deux classes se coupent : un point commun interdit une séparation stricte par un plan.

![Nuages tridimensionnels du canal à trois coefficients aux quatre variances](../figures/q1_canal_3d_1_0p5_0p2_classes.png)

*Figure 17 — $1\,000$ observations par variance, avec les mêmes symboles, le même bruit normalisé et le même repère dans les quatre panneaux. Les cercles montrent les références non bruitées.*

L'écart maximal estimé vaut $1{,}635167$ pour les références et $0{,}447219$ pour le nuage à $0{,}05$. À partir de $0{,}25$, les enveloppes des deux classes se coupent dans les trois nuages testés (tableau de l'étape 24). La séparation observée à $0{,}05$ concerne le nuage fini, pas l'ensemble des observations possibles sous bruit gaussien.

#### 23. Comparer la surface MAP et les deux plans de décision

Le MAP compare les probabilités a posteriori calculées à partir des $32$ références en dimension 3. La normale du plan de Wiener reste donnée par $\mathbf w_{\mathrm W}=(CC^{\mathsf T}+\sigma_v^2 I_P)^{-1}C_{:,1}$. Pour le plan optimisé à seuil nul, on généralise l'étape 17 : on ajuste les deux angles d'une normale unitaire pour minimiser le TEB théorique gaussien sur les $32$ motifs. Le calcul ne fait intervenir aucune fenêtre de test. On retient aussi la normale de Wiener parmi les candidats, ce qui garantit de ne pas dégrader le TEB **théorique** de ce dernier ; la recherche numérique n'est pas une preuve d'optimalité globale.

![Comparaison de la surface MAP, du plan de Wiener et du plan optimisé en 3D](../figures/q1_canal_3d_1_0p5_0p2_decisions.png)

*Figure 18 — Les trois surfaces à $\sigma_v^2=0{,}05$, représentées par leurs intersections avec des plans $x(n-2)$ constant. Les lignes de coupe rendent le nuage visible et permettent de voir où la frontière MAP s'écarte d'un plan.*

La surface MAP se courbe entre certains groupes, tandis que les deux plans ont des orientations très proches. À cette variance, le TEB théorique passe de $0{,}00526429\,\%$ pour Wiener à $0{,}00524692\,\%$ pour le plan optimisé. Le gain théorique est faible et les deux plans font le même nombre d'erreurs sur le test indépendant ($49$ chacun).

#### 24. Mesurer le TEB en fonction de la variance et du RSB

Comme dans l'étude en 2D, on mesure le TEB sur $1\,000\,000$ fenêtres indépendantes par condition, communes aux trois méthodes. Pour le balayage de $0$ à $12\,\mathrm{dB}$, la puissance du signal reçu non bruité vaut $1^2+0{,}5^2+0{,}2^2=1{,}29$ ; on pose donc $\sigma_v^2=1{,}29\,10^{-\mathrm{RSB}_{\mathrm{dB}}/10}$ à chaque point de la courbe.

| $\sigma_v^2$ | $g_{\max}$ estimé sur le nuage | TEB MAP (%) | TEB Wiener (%) | TEB du plan optimisé (%) |
| ------------:| ------------------------------:| -----------:| --------------:| ------------------------:|
| $0{,}05$     | $+0{,}447219$                  | 0,0008      | 0,0049         | 0,0049                   |
| $0{,}25$     | $-1{,}116588$                  | 2,9022      | 3,5051         | 3,5039                   |
| $0{,}50$     | $-2{,}287425$                  | 9,2079      | 9,6405         | 9,6385                   |
| $1{,}00$     | $-3{,}931622$                  | 17,2765     | 17,3896        | 17,3888                  |

![TEB en fonction de la variance et du RSB pour le canal à trois coefficients](../figures/q1_canal_3d_1_0p5_0p2_teb.png)

*Figure 19 — TEB mesuré pour les trois méthodes en fonction de la variance (à gauche) et du RSB (à droite). Les deux panneaux utilisent la même échelle logarithmique du TEB.*

À variance $0{,}05$, le MAP fait $8$ erreurs sur un million, contre $49$ pour chacune des deux décisions linéaires. À $12\,\mathrm{dB}$, le TEB du MAP vaut $0{,}0331\,\%$, contre $0{,}1021\,\%$ pour Wiener et $0{,}1020\,\%$ pour le plan optimisé. Quand le bruit augmente, les trois méthodes se rapprochent. Sur ce canal, le principal gain vient donc de la frontière non linéaire du MAP, plutôt que de la légère correction de l'orientation du plan de Wiener.

### Onzième étape : visualiser les classes au-delà de trois dimensions ($M=P=4$)

#### 25. Construire les observations 4D et les projeter avec t-SNE

**Expression générale.** Comme à l'étape 22, une fenêtre de $P$ observations dépend de $L=M+P-1$ symboles. Pour une variance donnée, t-SNE associe à chaque observation $\mathbf x_i\in\mathbb R^P$ un point $\mathbf y_i\in\mathbb R^2$ en cherchant à préserver les voisinages proches. L'algorithme reçoit les observations seules ; la classe $E^+$ ou $E^-$ est utilisée ensuite, uniquement pour colorer les points.

**Application.** On choisit $\mathbf c=[1\,;\,0{,}4\,;\,-0{,}3\,;\,0{,}2]$ et $P=4$. Chaque observation $[x(n),x(n-1),x(n-2),x(n-3)]^{\mathsf T}$ dépend de sept symboles : $d(n)$, $d(n-1)$, $d(n-2)$, $d(n-3)$, $d(n-4)$, $d(n-5)$ et $d(n-6)$. On obtient $2^7=128$ références distinctes, $64$ par classe. Sans bruit, la contribution des trois symboles passés à $x(n)$ a une valeur absolue d'au plus $0{,}4+0{,}3+0{,}2=0{,}9$. Ainsi, $x(n)\ge 0{,}1$ pour $E^+$ et $x(n)\le -0{,}1$ pour $E^-$ : l'hyperplan $x(n)=0$ sépare les références dans l'espace d'origine.

On simule $1\,000$ fenêtres aux variances $0{,}05$, $0{,}25$, $0{,}50$ et $1{,}00$, en reprenant la même suite de symboles et le même bruit gaussien normalisé à chaque variance. Chaque projection est calculée séparément sur les quatre coordonnées brutes, qui ont la même unité. On utilise une perplexité de $30$, une initialisation par ACP, une graine de $17$ et un maximum de $1\,000$ itérations.

![Projections t-SNE en 2D des observations 4D aux quatre variances de bruit](../figures/q1_canal_4d_1_0p4_-0p3_0p2_tsne.png)

*Figure 20 — Visualisation des mêmes fenêtres pour quatre niveaux de bruit. Les couleurs indiquent la valeur réelle de $d(n)$. Les coordonnées t-SNE n'ont pas d'unité physique et ne sont pas comparables entre panneaux.*

#### 26. Interpréter le mélange des classes

À $0{,}05$, la projection montre de petits groupes presque tous d'une seule couleur. À $0{,}25$, des points de l'autre classe apparaissent plus souvent en bordure des groupes. À $0{,}50$ et surtout à $1{,}00$, les deux couleurs se côtoient plus souvent, même si certaines zones restent dominées par une classe.

Pour vérifier cette tendance sans dépendre de la projection, on calcule, pour chaque observation, la fraction de ses **dix plus proches voisins en 4D** appartenant à la même classe, puis on moyenne ces fractions. L'observation elle-même est exclue de ses voisins.

| $\sigma_v^2$ | Voisins de même classe en 4D (%) |
| ------------:| --------------------------------:|
| $0{,}05$     | 99,34                            |
| $0{,}25$     | 92,03                            |
| $0{,}50$     | 81,65                            |
| $1{,}00$     | 71,18                            |

La baisse confirme que les voisinages deviennent moins homogènes sur les nuages simulés. Ce pourcentage n'est pas un TEB. Les groupes et les espaces visibles dans le plan t-SNE ne prouvent ni ne réfutent la séparabilité linéaire des nuages en 4D. Aucun classifieur n'est entraîné ni évalué sur la projection.

**Extrait Octave — construction des quatre nuages.** Le filtre produit le signal reçu sans bruit, puis `indices` rassemble les quatre échantillons successifs de chaque observation. Les symboles et le bruit normalisé sont tirés une seule fois, en dehors de la boucle.

```matlab
c = [1, 0.4, -0.3, 0.2];
P = 4;  N = 1000;
L = numel (c) + P - 1;
variances = [0.05, 0.25, 0.50, 1.00];

rng (17, "twister");
d = 2 * randi ([0, 1], 1, N+L-1) - 1;
z = randn (size (d));
x0 = filter (c, 1, d);
indices = (L:L+N-1) - (0:P-1).';
plus = (d(L:end) == 1);  % Classe réelle de chaque fenêtre.

nuages = zeros (P, N, numel (variances));
for j = 1:numel (variances)
  x = x0 + sqrt (variances(j)) * z;
  nuages(:, :, j) = x(indices);
endfor
save ("-mat7-binary", "donnees_4d.mat", "nuages", "plus", "variances");
```

**Calcul Python — projection et contrôle en 4D.** On lit les données produites par le bloc Octave. Pour chaque variance, `X` contient une observation 4D par ligne. La projection `Y` est calculée sans les classes et le contrôle des voisinages utilise les coordonnées de `X`, pas celles de `Y`.

```python
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

D = loadmat("donnees_4d.mat")
plus = D["plus"].ravel().astype(bool)
couleurs = np.where(plus, "#2676a7", "#c34c43")
_, axes = plt.subplots(2, 2)
for ax, v, X in zip(axes.flat, D["variances"].ravel(), D["nuages"].transpose(2, 1, 0)):
    Y = TSNE(n_components=2, perplexity=30, init="pca", random_state=17,
             learning_rate="auto", max_iter=1000, n_jobs=1).fit_transform(X)
    voisins = NearestNeighbors(n_neighbors=10).fit(X).kneighbors(return_distance=False)
    meme_classe = np.mean(plus[voisins] == plus[:, None])
    print(f"Variance {v:.2f} : {100*meme_classe:.2f} % de voisins de même classe")
    ax.scatter(Y[:, 0], Y[:, 1], c=couleurs, s=8)
    ax.set_title(f"Variance {v:.2f}")

plt.show()
```

## Question 2 — Étude de l’architecture DiffWave pour la parole

DiffWave synthétise une forme d’onde en partant d’un bruit blanc. Dans son emploi comme **vocodeur**, on lui donne aussi un spectrogramme mel : celui-ci indique quelles bandes de fréquences doivent être présentes et à quels instants, sans fixer la phase de l’onde. Le rôle du réseau est de prédire, à chaque étape, une composante de bruit ; c’est la succession des corrections qui produit la parole. Cette distinction est importante pour le TP : retirer le bruit introduit par le générateur et retirer un bruit de fond déjà présent dans le spectrogramme sont deux tâches différentes ([Kong et al., *DiffWave*, ICLR 2021](https://arxiv.org/html/2009.09761v3)).

### 2a — Que génère DiffWave et comment apprend-il à le faire ?

**Entrées et sorties.** Les trois premières lignes du tableau correspondent aux tâches principales de l’article. Pour chacune, le générateur tire un bruit de départ de la longueur souhaitée. La condition $c$, lorsqu’elle existe, reste la même pendant toute la génération ; elle peut toutefois porter une information différente à chaque instant audio.

| Application | Entrée du générateur | Sortie attendue |
|---|---|---|
| Vocodage, condition locale | Bruit blanc et spectrogramme mel à 80 bandes. Le mel provient d’un enregistrement ou d’un modèle acoustique placé après le texte. | Une onde de parole mono à 22,05 kHz dont le contenu spectral suit les trames fournies ([expérience LJSpeech](https://arxiv.org/html/2009.09761v3#S5.SS1)). |
| Génération d’un chiffre, condition globale | Bruit blanc et étiquette unique, par exemple « seven ». | Une prononciation possible du chiffre demandé : l’étiquette ne prescrit ni la voix ni le débit ([expérience SC09](https://arxiv.org/html/2009.09761v3#S5.SS3)). |
| Génération sans condition | Bruit blanc seul, sans étiquette ni mel. | Sur le corpus SC09, une seconde de parole à 16 kHz : le chiffre prononcé n’est pas choisi à l’avance ([génération inconditionnelle](https://arxiv.org/html/2009.09761v3#S5.SS2)). |
| Débruitage sans apprentissage dédié | Au lieu de partir du bruit blanc, les auteurs placent une parole bruitée à l’étape $t=25$ du modèle SC09 sans condition. | Une estimation de la parole après les étapes inverses restantes. Les auteurs fournissent des [exemples d’écoute](https://diffwave-demo.github.io/), sans gain moyen de RSB publié pour cet essai ([§ 5.4](https://arxiv.org/html/2009.09761v3#S5.SS4)). |

Les autres applications citées dans l’énoncé se distinguent par **ce que l’on veut retrouver**. En rehaussement, l’entrée est une observation bruitée $y=s+b$ et la sortie une seule voix améliorée $\hat s$ ; le dérivé [CDiffuSE](https://arxiv.org/abs/2202.05256) utilise explicitement cette observation. En séparation, l’entrée est par exemple le mélange monophonique $y=s_1+s_2$ de deux voix et les sorties sont **deux pistes** $(\hat s_1,\hat s_2)$, comme dans [DiffSep](https://arxiv.org/abs/2210.17327v2). Le vocodeur mel, lui, n’a pas d’entrée pour désigner un locuteur à isoler.

**Diffusion directe : fabriquer un exemple dont on connaît la réponse.** Notons $x_0$ un extrait propre de $L$ échantillons. L’indice $t$ désigne un niveau de bruit de l’extrait entier, et non une position dans la phrase. On fixe $T$ variances $\beta_t$, puis $\alpha_t=1-\beta_t$ et $\bar\alpha_t=\prod_{j=1}^t\alpha_j$. À chaque pas, on atténue l’état précédent et on lui ajoute un bruit blanc gaussien indépendant. En composant ces transitions, on peut tirer directement l’état voulu :

$$
q(x_t\mid x_{t-1})=\mathcal N\!\left(\sqrt{\alpha_t}\,x_{t-1},\,\beta_t I\right),
\qquad
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\quad \epsilon\sim\mathcal N(0,I).
$$

Pour entraîner le réseau, on tire $t$ uniformément de 1 à $T$ et on construit $x_t$ par cette dernière égalité. Le bruit cumulé normalisé $\epsilon$ est connu puisqu’on vient de le tirer. On compare donc la prédiction $\hat\epsilon_t=\epsilon_\theta(x_t,t,c)$ à cette cible, puis on corrige les poids $\theta$. **Un seul passage** suffit pour cet exemple. Le conditionnement aide à reconnaître ce qui relève de la parole attendue dans $x_t$ ; il ne change ni le bruit tiré ni la loi de diffusion directe ([article, équations 1 à 7 et algorithme 1](https://arxiv.org/html/2009.09761v3#S2)).

**Processus inverse : produire une onde sans la connaître.** En synthèse, les poids sont figés. On tire $x_T\sim\mathcal N(0,I)$, on estime le bruit, puis on calcule la moyenne de l’état précédent. Pour $t>1$, on tire autour de cette moyenne :

$$
\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\hat\epsilon_t\right),
\qquad
x_{t-1}=\mu_\theta+\sqrt{\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}}\,z_t,
\quad z_t\sim\mathcal N(0,I).
$$

Le nouveau bruit $z_t$ est indépendant : plusieurs ondes peuvent satisfaire le même mel. C’est **$x_{t-1}$**, et non le bruit prédit, qui retourne à l’entrée du réseau. Au dernier pas, les implémentations [LMNT](https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/inference.py#L27-L90) et [SpeechBrain](https://github.com/speechbrain/speechbrain/blob/c672b6607d195b1fd2bf6e66c4b1eb281798bc02/speechbrain/lobes/models/DiffWave.py) conservent la dernière moyenne sans ajouter de bruit ; elles bornent l’amplitude à $[-1,1]$ à chaque transition.

![Apprentissage à un niveau de bruit tiré au hasard et génération par passages successifs dans le même réseau](../figures/q2_diffwave_apprentissage.png)

*Figure 21 — En haut, le bruit injecté sert de cible pour ajuster les poids. En bas, le réseau conserve ses poids et fait évoluer la forme d’onde jusqu’au dernier pas.*

**Différence avec WaveNet.** Pour produire l’échantillon $x[n]$, le [WaveNet autorégressif](https://arxiv.org/abs/1609.03499v2) utilise les échantillons précédents $x[1],\ldots,x[n-1]$ ; $x[n+1]$ n’existe pas encore. Dans DiffWave, même au premier passage, tout le segment bruité existe déjà. Le filtre peut lire à gauche **et** à droite de $n$, et toutes les positions sont traitées en parallèle. Pour une seconde à 22,05 kHz, WaveNet enchaîne ainsi 22 050 décisions, alors que DiffWave peut enchaîner 50, voire 6, passages sur **les 22 050 positions**. Cela réduit le nombre de calculs successifs, sans rendre le coût d’un passage indépendant de la durée.

### 2b — Comment les modules et les convolutions dilatées produisent-ils une estimation du bruit ?

On détaille le vocodeur **BASE**, dont la largeur est $C=64$ canaux. Pour $F$ trames mel, le réseau travaille sur $L=256F$ positions avant recadrage. Une couche résiduelle n’est pas une étape de diffusion : **chacun** des appels à $\epsilon_\theta$ traverse les 30 couches de la figure 22 ([architecture de l’article](https://arxiv.org/html/2009.09761v3#S3) ; [implémentation de référence LMNT](https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/model.py#L39-L165)).

![Les trois entrées du vocodeur BASE, la sortie de bruit prédit et le détail des deux branches d’une couche résiduelle](../figures/q2_diffwave_architecture.png)

*Figure 22 — À gauche, un passage entier dans le vocodeur. À droite, une couche transmet un état corrigé à sa voisine et une contribution directe à la sortie. En bas, un filtre de dilatation 4 lit trois positions espacées de quatre échantillons.*

| Module | Entrée → sortie (canaux × temps, pour un extrait) | Opération et rôle |
|---|---|---|
| Projection de l’onde | $1\times L\to64\times L$ | Une convolution de largeur 1 suivie d’une ReLU représente chaque amplitude sur 64 canaux, sans mélanger les instants. |
| Codage du pas de diffusion | $t\to128\to512\to512$ | 64 sinus et 64 cosinus codent le pas à plusieurs fréquences. Deux couches entièrement connectées avec activation SiLU produisent le vecteur partagé $e_t$ : il indique le niveau de bruit à toutes les couches. |
| Alignement du mel | $80\times F\to80\times16F\to80\times L$ | Deux convolutions transposées 2D de noyau $3\times32$ (fréquence × temps), de pas temporel 16, avec *leaky* ReLU, portent le mel à la cadence des échantillons. |
| Empilement résiduel | Par couche : $64\times L\to(64\times L,\,64\times L)$ | Une convolution dilatée et une porte combinent contexte audio, pas et mel. Les deux sorties servent respectivement à poursuivre le calcul et à alimenter la tête finale. |
| Somme directe et projection finale | 30 sorties de $64\times L\to64\times L\to1\times L$ | On somme les sorties directes, on divise par $\sqrt{30}$, puis on applique deux convolutions de largeur 1 ($64\to64\to1$) séparées par une ReLU. On obtient un scalaire de bruit par échantillon. |

**À l’intérieur de la couche $i$.** À l’état audio $h_i$, on ajoute une projection à 64 composantes de $e_t$, répétée à chaque instant. La convolution dilatée donne 128 canaux ; on y ajoute la projection ponctuelle $P_i$ du mel aligné $m$. Les équations ci-dessous reprennent les opérations du [bloc résiduel de SpeechBrain](https://github.com/speechbrain/speechbrain/blob/c672b6607d195b1fd2bf6e66c4b1eb281798bc02/speechbrain/lobes/models/DiffWave.py). Les crochets séparent deux groupes de canaux, $\sigma$ est la sigmoïde et $\odot$ le produit terme à terme :

$$
\begin{aligned}
[g_i;f_i]&=\operatorname{Conv}_{3,d_i}\!\left(h_i+A_i(e_t)\right)+P_i(m),\\
v_i&=\sigma(g_i)\odot\tanh(f_i),\\
[r_i;s_i]&=\operatorname{Conv}_{1}(v_i),\qquad h_{i+1}=(h_i+r_i)/\sqrt 2.
\end{aligned}
$$

La porte $\sigma(g_i)$ règle entre 0 et 1 la part de $\tanh(f_i)$ transmise. La branche résiduelle $r_i$ apprend une **correction** de l’état entrant ; la branche directe $s_i$ permet à la sortie finale d’exploiter cette échelle même si les couches suivantes modifient l’état. Si la condition est une étiquette, on projette le même vecteur de classe à tous les instants à la place du mel ; sans condition, ce terme disparaît.

**Intérêt de la dilatation.** À la position $n$, un noyau de largeur 3 lit $n-d_i$, $n$ et $n+d_i$. En doublant $d_i$, on double la distance entre les positions lues sans augmenter le nombre de coefficients. Le vocodeur répète trois fois le cycle $1,2,4,\ldots,512$. Le champ réceptif maximal du chemin audio en un passage vaut donc $1+2\sum_i d_i=1+2\times3\times1\,023=6\,139$ échantillons, soit **278 ms** à 22,05 kHz. C’est une largeur de contexte : elle indique quels échantillons peuvent influencer la sortie, pas le temps de calcul nécessaire pour les traiter ([analyse du champ réceptif](https://arxiv.org/html/2009.09761v3#S3.SS3)).

### 2c — Quel critère minimise-t-on et quel est le coût de synthèse ?

**Critère d’apprentissage.** L’article part d’une borne inférieure de la log-vraisemblance de l’onde. Son opposé se ramène, à une constante près, à des erreurs quadratiques pondérées selon $t$. Pour apprendre, les auteurs retirent ces pondérations et minimisent l’objectif simplifié ci-dessous, avec $x_t$ construit comme en 2a ([équations 6 et 7](https://arxiv.org/html/2009.09761v3#S2)) :

$$
\mathcal L_{\mathrm{article}}(\theta)=
\mathbb E_{(x_0,c),\,t,\,\epsilon}\!\left[\left\|\epsilon-\epsilon_\theta(x_t,t,c)\right\|_2^2\right].
$$

La cible est le bruit injecté, **pas le mel ni l’onde propre**. La [réimplémentation LMNT](https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/learner.py) calcule sur cette même cible l’erreur absolue moyenne (L1) : doubler un écart double sa contribution au lieu de la quadrupler. La [recette publique SpeechBrain](https://github.com/speechbrain/speechbrain/blob/c672b6607d195b1fd2bf6e66c4b1eb281798bc02/recipes/LJSpeech/TTS/vocoder/diffwave/hparams/train.yaml) prévoit les deux critères, mais son réglage `loss_l2_steps: 0` sélectionne L1 dès le début. Il faut donc distinguer l’objectif quadratique publié du critère configuré dans le code.

**Temps de synthèse.** Le facteur temps réel est $\mathrm{RTF}=\text{temps de calcul}/\text{durée audio produite}$. Un RTF inférieur à 1 signifie qu’on produit plus d’une seconde d’audio par seconde de calcul. Voici les débits publiés pour le vocodage à 22,05 kHz sur **un GPU NVIDIA V100**, convertis en RTF ; les deux mesures BASE à 20 et 40 pas sont données en FP32 ([Kong et al., § 5.1](https://arxiv.org/html/2009.09761v3#S5.SS1)).

| Vocodeur | Niveaux à l’apprentissage | Passages à la synthèse | Débit publié (s audio/s calcul) | RTF calculé |
|---|---:|---:|---:|---:|
| BASE | 20 | 20 | 2,1 | 0,476 |
| BASE | 40 | 40 | 1,1 | 0,909 |
| BASE rapide | 50 | 6 | 5,6 | 0,179 |
| LARGE rapide | 200 | 6 | 3,5 | 0,286 |

Le mode rapide réutilise les poids : ses six niveaux sont mis en correspondance avec les niveaux de bruit appris, par interpolation si nécessaire. Il ne consiste pas à interrompre la chaîne après six pas ([algorithme rapide, annexe B](https://arxiv.org/html/2009.09761v3#A2)). Pour BASE rapide, 0,179 correspond à environ 179 ms de calcul par seconde produite au débit publié. Ce rapport ne donne pas le délai avant le premier son : une application interactive doit aussi attendre les trames de conditionnement et le contexte futur du segment.

**Occupation mémoire.** L’article compte 2,64 millions de paramètres pour BASE et 6,91 millions pour LARGE, soit environ **10,56 Mo et 27,64 Mo de poids seuls** en FP32 ([tableau 1](https://arxiv.org/html/2009.09761v3#S5.SS1) ; $1\ \mathrm{Mo}=10^6$ octets). Le modèle SpeechBrain chargé en 2d contient exactement 2 619 971 paramètres, soit **10,48 Mo** à quatre octets par paramètre. Par comparaison, pour une seconde d’audio, un seul tenseur intermédiaire de 128 canaux occupe déjà $128\times22\,050\times4=11{,}29$ Mo. Allonger le signal agrandit ces tenseurs ; multiplier les étapes augmente surtout le temps puisque les poids sont réutilisés. L’apprentissage demande en plus les gradients, les activations conservées pour la rétropropagation et les états de l’optimiseur.

Sur `LJ001-0002` (1,672 s, lot de 1, quatre threads CPU), le **pic cumulé de mémoire résidente** d’un processus neuf passe de **319,42 Mio**, réseau chargé et mel prêt, à **586,16 Mio** après sa première synthèse à six pas, sans échauffement ; l’onde obtenue concorde avec celle évaluée en 2d. Sous Linux, `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024` donne ici le pic du **processus entier** en Mio ($2^{20}$ octets) : bibliothèques, poids, tampons et activations compris. Ce n’est pas une mesure de VRAM.

### 2d — Quels modèles préentraînés peut-on tester et comment se comporte le vocodeur ?

| Modèle préentraîné | Données et tâche | Poids et utilisation |
|---|---|---|
| [SpeechBrain DiffWave](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md) | LJSpeech, vocodage à 22,05 kHz ; 30 couches, 64 canaux et 50 niveaux de bruit. | **Modèle testé ci-dessous** avec les [poids publiés](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/diffwave.ckpt) et l’échantillonneur de SpeechBrain. |
| [LMNT DiffWave](https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/README.md#pretrained-models) | LJSpeech, vocodage à 22,05 kHz ; poids publiés après 1 000 578 mises à jour. | Fichier annoncé de 31 Mo ; le lien de téléchargement a renvoyé un refus d’accès (HTTP 403) lors de la vérification. |
| [Amphion DiffWave](https://huggingface.co/Amphion/diffwave) | Vocodeur à 24 kHz, entraîné sur 125 h de parole et 80 h de chant. | [Poids du vocodeur](https://huggingface.co/Amphion/diffwave/tree/main/diffwave/checkpoint/epoch-1980_step-1311424_loss-0.036577) et [implémentation Amphion](https://github.com/open-mmlab/Amphion). |
| [CDiffuSE](https://github.com/neillu23/CDiffuSE#pretrained-models) | Dérivé pour le rehaussement à 16 kHz, sur VoiceBank-DEMAND ; reçoit la parole bruitée. | Les auteurs distribuent les variantes Base et Large, entraînées pour restituer la voix propre. |

#### Protocole : même parole, deux calendriers et un témoin bruité

On conserve les **36 864 premiers échantillons** des [fichiers LJSpeech](https://github.com/coqui-ai/TTS/tree/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs) `LJ001-0002`, `LJ001-0013` et `LJ001-0011`, dans cet ordre ($i=0,1,2$) : 1,672 s par extrait à 22 050 Hz. Ces débuts de phrase viennent d’une seule locutrice du [corpus d’entraînement](https://keithito.com/LJ-Speech-Dataset/) ; on ignore si ces fichiers ont servi à ajuster les poids. On compare d’abord deux resynthèses du mel propre (50 et 6 étapes). Puis on bruite la même parole à +10 dB et on compare le mélange brut à sa resynthèse à six étapes. Dans les quatre cas, **la référence est l’extrait propre**.

**Préparation.** Les WAV mono PCM 16 bits et `diffwave.ckpt` se trouvent dans le répertoire de calcul ; `identifiant` désigne le fichier d’indice `i`. On règle le bruit blanc gaussien sur l’extrait entier, pauses comprises : les trois mélanges atteignent 10,00 dB sans écrêtage ni normalisation de crête.

```python
import numpy as np, torch
from scipy.io import wavfile
from speechbrain.lobes.models.HifiGAN import mel_spectogram

i = 0   # Choisir 0, 1 ou 2 pour reproduire chaque extrait
identifiant = ['LJ001-0002', 'LJ001-0013', 'LJ001-0011'][i]
fs, pcm = wavfile.read(identifiant + '.wav')
x = pcm[:36864].astype(np.float32) / 32768
z = np.random.default_rng(2400 + i).standard_normal(x.size)
z *= np.linalg.norm(x.astype(float)) / (np.linalg.norm(z) * 10**(10/20))
x10 = (x + z).astype(np.float32)

def mel(u):
    m = mel_spectogram(fs, 256, 1024, 1024, 80, 0, 8000, 1., False,
                       'slaney', 'slaney', True, torch.from_numpy(u))
    return m[None, :, :144].contiguous()
```

La [fonction mel de SpeechBrain 1.0.3](https://github.com/speechbrain/speechbrain/blob/31c1e329048c0380dc7f2acbe680c44a036b6286/speechbrain/lobes/models/HifiGAN.py) part de la magnitude d’une transformée de Fourier à court terme (STFT) centrée : fenêtre de Hann de 1 024 points, pas de 256, réflexion aux bords. Les 80 bandes couvrent 0–8 kHz (échelle et normalisation de Slaney) avant compression par logarithme naturel avec plancher à $10^{-5}$. Sans la dernière trame, $144\times256=36\,864$ échantillons sont synthétisés. La graine PyTorch $8500+i$ est réinitialisée avant chaque appel, indépendamment du bruit acoustique (NumPy, $2400+i$) : même bruit initial pour les trois sorties, mêmes tirages ultérieurs pour les deux sorties à six pas.

**Synthèse.** On charge les poids une fois dans les [classes officielles](https://github.com/speechbrain/speechbrain/blob/31c1e329048c0380dc7f2acbe680c44a036b6286/speechbrain/lobes/models/DiffWave.py). Les couples `(m, pas)` sont `(mel(x), 50)`, `(mel(x), 6)` et `(mel(x10), 6)` ; les 50 variances standard sont espacées linéairement de 0,0001 à 0,05.

```python
from time import perf_counter
from speechbrain.lobes.models.DiffWave import DiffWave, DiffWaveDiffusion
from speechbrain.nnet.diffusion import GaussianNoise

torch.set_num_threads(4); torch.set_num_interop_threads(1)
net = DiffWave(80, 30, 64, 10, 50).eval()
net.load_state_dict(torch.load('diffwave.ckpt', map_location='cpu', weights_only=True))
diff = DiffWaveDiffusion(net, 50, GaussianNoise(), 1e-4, 0.05).eval()
rapide = [0.0001, 0.001, 0.01, 0.05, 0.2, 0.5]

@torch.inference_mode()
def synthese(m, pas, i):
    torch.manual_seed(8500 + i)
    debut = perf_counter()
    y = diff.inference(unconditional=False, scale=256, condition=m,
                       fast_sampling=(pas == 6), fast_sampling_noise_schedule=rapide)
    duree = perf_counter() - debut
    return y.flatten().numpy(), duree, duree / (y.numel() / fs)
```

Sur CPU Intel Core i5-1135G7, on utilise PyTorch 2.6 en FP32, par lots de un, avec les threads indiqués et OpenBLAS limité à un. Après un échauffement à six pas de même longueur, on chronomètre une fois **l’échantillonneur seul** : calendrier, tirages et réseau compris ; lecture, chargement, mel, mesures et export exclus. L’ordre des deux essais propres est inversé pour le deuxième extrait.

**Indicateurs.** Une erreur échantillon par échantillon pénaliserait aussi les différences de phase. La distance log-spectrale (LSD) compare les puissances $P=|\mathrm{STFT}|^2$ : on calcule, par trame, la racine de la moyenne des écarts en dB au carré, puis on moyenne sur les **145 trames**. Les **513 fréquences linéaires** (0–11,025 kHz) ont le même poids, même dans les bandes de faible énergie. La FFT non normalisée utilise une fenêtre de Hann périodique de 1 024 points, un pas de 256 et des zéros aux bords. On **ajoute** $10^{-10}$ aux deux puissances avant le logarithme.

```python
from scipy.signal import get_window, resample_poly
from pesq import pesq
from pystoi import stoi

def puissance(u):
    trames = np.lib.stride_tricks.sliding_window_view(np.pad(u, 512), 1024)[::256]
    return np.abs(np.fft.rfft(trames * get_window('hann', 1024), axis=1)).T**2

def mesures(x, y):
    ecart = 10 * np.log10((puissance(x) + 1e-10) / (puissance(y) + 1e-10))
    lsd = np.sqrt(np.mean(ecart**2, axis=0)).mean()
    wb = pesq(16000, resample_poly(x, 320, 441), resample_poly(y, 320, 441), 'wb')
    return wb, stoi(x, y, fs, extended=False), lsd

y, secondes, rtf = synthese(mel(x10), 6, i)   # Sortie sur condition bruitée
pesq_wb, intelligibilite, lsd_db = mesures(x, y)
```

Le [PESQ large bande](https://www.itu.int/rec/T-REC-P.862.2/en) estime la qualité après rééchantillonnage à **16 kHz**. Le [STOI](https://doi.org/10.1109/TASL.2011.2114881) estime l’intelligibilité, pas le pourcentage de mots reconnus ; il reçoit les deux ondes à **22 050 Hz** puis [les ramène à 10 kHz](https://github.com/mpariente/pystoi). Pour le témoin, `y=x10`. Aucun gain ni retard n’est corrigé avant la LSD ou le STOI.

#### Résultats sur les trois extraits

| Signal comparé à la référence propre | PESQ-WB ↑ | STOI ↑ | LSD (dB) ↓ | Calcul (s/extrait) ↓ | RTF ↓ |
|---|---:|---:|---:|---:|---:|
| Mel propre → DiffWave, 50 étapes | 3,226 | 0,9630 | 12,07 | 156,81 | 93,80 |
| Mel propre → DiffWave, 6 étapes | 3,187 | 0,9626 | 12,14 | 20,11 | 12,03 |
| Entrée bruitée à +10 dB, sans traitement | 1,092 | 0,8894 | 27,95 | — | — |
| Mel de l’entrée bruitée → DiffWave, 6 étapes | 1,230 | 0,8980 | 19,92 | 18,46 | 11,04 |

Les valeurs sont des moyennes arithmétiques sur les trois extraits de même longueur. **Sur mel propre, passer de 50 à 6 étapes divise le temps par 7,80** : 20,11 s au lieu de 156,81 s pour produire 1,672 s de parole. Le RTF reste supérieur à 1 dans les deux cas sur ce CPU. À partir des valeurs non arrondies, la LSD augmente en moyenne de 0,065 dB, le PESQ baisse de 0,039 et le STOI de 0,00044. Le changement ne va pas toujours dans le même sens : sur `LJ001-0002`, les trois scores sont légèrement meilleurs à six pas. Ces observations ne suffisent pas à établir une équivalence perceptive.

![Spectrogrammes de LJ001-0002 : original, resynthèses propres à 50 et 6 étapes, entrée bruitée et resynthèse de son mel](../figures/q2_diffwave_spectrogrammes.png)

*Figure 23 — Premières 1,672 s de `LJ001-0002`. Les cinq spectrogrammes partagent une seule référence (maximum de puissance de l’original) et la même échelle, de −80 à 0 dB. On peut ainsi comparer le fond des panneaux (d) et (e) sans renormalisation individuelle.*

**Avec le bruit à +10 dB**, les trois extraits s’améliorent sur les trois indicateurs par rapport au mélange non traité. La LSD diminue en moyenne de 8,03 dB, le PESQ gagne 0,137 et le STOI 0,0086. On voit toutefois vers 0,4–0,6 s que le fond du panneau (e) reste visible là où l’original (a) est sombre. À six pas, le PESQ atteint seulement 1,230 sur mel bruité, contre 3,187 sur mel propre : **l’atténuation est partielle**. Le bruit figure déjà dans le spectre que le vocodeur doit reproduire. Les deux temps à six pas ne prouvent pas que le bruit accélère la synthèse : chaque condition compte trois chronométrages seulement. Une seule voix, un seul niveau de bruit blanc, une graine par extrait et l’absence de test d’écoute limitent la portée des résultats.

### 2e — Générer de nouvelles phrases telles qu’une personne malentendante les prononcerait

**Cas d’usage proposé.** On souhaite enrichir les données d’apprentissage d’un système de reconnaissance vocale avec des phrases absentes des enregistrements. On fournirait un texte et l’identifiant d’une personne volontaire ; la sortie serait une onde de parole dans sa voix, avec ses habitudes de prononciation. La référence serait **ce que cette personne dit au microphone**. Filtrer une voix ordinaire pour simuler ce qu’elle entendrait agirait sur la perception, pas sur la production. De même, un audiogramme ne suffit pas à décrire la façon dont une personne articule ou place ses pauses. Des études sur la parole lue documentent des différences de production entre personnes présentant une perte auditive ([Mendel et al.](https://doi.org/10.1121/1.4994288) ; [Raghavendra et al.](https://doi.org/10.3389/fnins.2022.927872)).

![Adaptation sur des enregistrements réels et synthèse d’une phrase nouvelle à partir du texte et de la voix choisie](../figures/q2_diffwave_chaine_parole.png)

*Figure 24 — Chaîne proposée : le modèle acoustique apprend notamment la durée des sons et des pauses ; DiffWave transforme le mel ainsi prédit en onde de parole.*

**Recueillir des exemples et réserver de vrais tests.** Pour un pilote anglophone compatible avec les poids LJSpeech, on pourrait recruter douze personnes et enregistrer, pour chacune, trois séances de quinze minutes de parole utile : neuf heures au total. Les phrases couvriraient plusieurs sons, accents de phrase et types de questions. Quelques répétitions donneraient une mesure de la variation naturelle. On conserverait la consigne et la transcription vérifiée de ce qui a réellement été dit, y compris les omissions de mots. Les volontaires décideraient des usages permis de leur voix (entraînement, écoute, augmentation de données) et les extraits synthétiques seraient identifiés comme tels. Avant tout découpage, on réserverait huit voix à l’adaptation, deux au réglage du reconnaisseur et deux à son évaluation finale. Pour les huit voix apprises, on garderait aussi des textes et des séances distincts pour évaluer la synthèse : deux découpes d’une même prise ne doivent pas se retrouver des deux côtés du test.

**Du texte à la manière de prononcer.** On extrairait d’abord des mels de référence avec le prétraitement du vocodeur. Un modèle acoustique tel que [FastSpeech 2](https://arxiv.org/abs/2006.04558) convertirait les phonèmes du texte en mel, en prédisant notamment durées, hauteur et énergie. On partirait des [poids anglais de SpeechBrain](https://huggingface.co/speechbrain/tts-fastspeech2-ljspeech), en ajoutant un vecteur appris pour chaque voix. On vérifierait sur les enregistrements les alignements incertains, puis on ajusterait les vecteurs, les prédicteurs prosodiques et le décodeur en gardant d’abord l’encodeur de texte fixe. Si, pour une même phrase, une personne prolonge une voyelle ou laisse une pause avant le dernier mot, cette durée doit déjà apparaître dans **le mel prédit**. Le vocodeur seul ne saurait la déduire d’un mel qui ne la contient pas.

**Du mel à l’onde.** On commencerait par donner au vocodeur figé des mels issus des enregistrements réels : une mauvaise reconstruction à ce stade signalerait un problème de synthèse ou de prétraitement, indépendamment du texte. On comparerait ensuite cette version à une copie adaptée sur les couples *mel réel–onde réelle* des voix d’apprentissage, avec le bruit cible et le critère L1 de la recette décrite en 2c. On ne retiendrait l’adaptation que si elle améliore la reconstruction sur les prises réservées. Pour prononcer une phrase nouvelle, on utiliserait alors le **mel prédit** par le modèle acoustique de la personne et un nouveau bruit initial, avec les poids retenus.

**Comment juger la proposition ?** Sur des textes nouveaux, on ferait écouter en aveugle, à niveau comparable, la chaîne générique, la chaîne avec modèle acoustique adapté et celle où le vocodeur est également adapté. Un enregistrement réel de la même phrase servirait de témoin. Un premier groupe d’écoutes mesurerait l’intelligibilité par transcription ; un autre mesurerait le naturel et la ressemblance après écoute d’une phrase réelle différente de la personne. Ces jugements répondent à des questions distinctes, comme le montre le [Blizzard Challenge](https://doi.org/10.1016/j.csl.2024.101747). Par personne, on comparerait aussi le débit syllabique, la part des pauses et la distribution de hauteur sur les sons voisés. Une voix plus facile à transcrire mais moins ressemblante ne serait pas forcément une meilleure synthèse pour cet usage.

Enfin, le test décisif porterait sur le **reconnaisseur**. On l’entraînerait avec les données réelles seules, puis avec ajout de synthèse générique ou de synthèse adaptée, à nombre de mises à jour égal et à volume de synthèse identique dans les deux derniers cas. On calculerait le taux d’erreurs de mots $(\text{substitutions}+\text{suppressions}+\text{insertions})/\text{mots de référence}$ sur les seules voix réelles réservées, dont les textes seraient exclus de tout apprentissage. Un gain par rapport aux deux témoins indiquerait que la manière de prononcer apprise apporte plus que la simple quantité d’audio ajoutée. Avec deux voix de test, ce serait un résultat pilote à rapporter par personne ; aucun gain n’est supposé avant cette évaluation.

**Bilan de la question 2.** Sur nos trois extraits, réduire le nombre de passages est un moyen efficace d’accélérer le vocodage ; la qualité du mel a davantage pesé sur la fidélité que le choix entre 6 et 50 pas. Pour reproduire une manière de parler, la première vérification est donc de reconstruire une prise réelle à partir de son propre mel. Si cette reconstruction est fidèle, mais qu’une phrase générée depuis le texte perd les pauses ou l’intonation de la personne, c’est d’abord le modèle acoustique qu’il faut examiner.

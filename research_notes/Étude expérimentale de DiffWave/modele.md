# DiffWave : du bruit prédit à la forme d’onde (questions 2.a à 2.c)

## 2.a — Que synthétise DiffWave, à partir de quelles entrées, et comment l’apprend-il ?

### À retenir

**Le vocodeur rend un signal audio ; son réseau interne rend une estimation du bruit.** DiffWave construit la forme d’onde en réutilisant ce même réseau à plusieurs niveaux de bruit. Le conditionnement, s’il existe, indique *quel* signal synthétiser : une trajectoire spectrale à respecter ou un chiffre à prononcer. [Kong et al., ICLR 2021, §2–3][article] · [Algorithme de synthèse LMNT][lm-infer]

### Résultats sourcés

| Application | Entrée de la chaîne de génération | Sortie de la chaîne | Expérience et source |
|---|---|---|---|
| Vocodeur : condition locale | Un spectrogramme mel de 80 bandes, aligné dans le temps ; le générateur tire en interne un bruit blanc de la longueur voulue. | Une forme d’onde mono, à 22,05 kHz, compatible avec ce mel. | Sur LJSpeech, le mel est extrait de l’enregistrement de référence. En synthèse texte-parole, il peut venir d’un modèle acoustique : le texte n’entre pas directement dans DiffWave. [Article, §5.1][vocodeur] · [Exemples SpeechBrain][sb-card] |
| Génération par classe : condition globale | Bruit blanc et identifiant du chiffre anglais demandé (0 à 9), unique pour tout l’extrait. | Une prononciation possible de ce chiffre ; la classe ne fixe ni la voix ni la réalisation exacte. | SC09, sous-ensemble de *Speech Commands* : extraits d’une seconde à 16 kHz. Il s’agit de **générer** un chiffre audible, pas de le reconnaître. [Article, §5.2][incond] et [§5.3][classe] |
| Génération sans condition | Bruit blanc seul, de longueur fixée ; aucune trame mel, aucune étiquette. | Un échantillon de la distribution apprise ; sur SC09, un chiffre parlé dont l’identité n’est pas prescrite. | Même corpus SC09, 16 000 échantillons par exemple. Le numéro de diffusion reste fourni au réseau : « sans condition » signifie sans **consigne externe**. [Article, §2][direct] et [§5.2][incond] |
| Débruitage sans entraînement spécialisé (*zero-shot*) | Exception au départ en bruit blanc : un extrait SC09 artificiellement bruité tient lieu d’état à $t=25$ dans le modèle inconditionnel. | Une estimation de la parole débruitée, après les transitions restantes. | Démonstration complémentaire avec six bruits, présentés comme ajoutés à 10 % ; les auteurs ne donnent pas une conversion universelle de ce pourcentage en dB. [Article, §5.4][zero] · [Écoutes des auteurs, partie V][demo] |

Les exemples de rehaussement et de séparation évoqués dans le sujet appellent des entrées/sorties différentes. **Rehaussement** : parole bruitée mesurée $y\to\hat s$ (une voix améliorée) ; CDiffuSE adapte le code DiffWave et incorpore l’observation au processus de diffusion. **Séparation** : mélange monophonique $y=s_1+s_2\to(\hat s_1,\hat s_2)$ (deux pistes), comme chez DiffSep, modèle postérieur distinct. Les trois expériences principales de Kong et al. sont les trois premières lignes du tableau ; leur vocodeur mel n’est pas livré comme séparateur. [Article, §5][article] · [Lu et al., CDiffuSE et lien de filiation][cdiffuse] · [Scheibler et al., DiffSep][diffsep]

**Diffusion directe : fabriquer une entrée dont on connaît le bruit.** Soit $x_0\in\mathbb R^L$ l’enregistrement propre et $t$ un indice de diffusion, à distinguer de l’indice d’échantillon audio. On fixe un calendrier $\beta_1,\ldots,\beta_T$, avec $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{j=1}^{t}\alpha_j$ et $\bar\alpha_0=1$. Le processus direct ne dépend ni de $\theta$ ni du mel : [Article, éq. (1), (4) et annexe A, éq. (11)][direct]

$$
q(x_t\mid x_{t-1})=\mathcal N\!\left(\sqrt{\alpha_t}\,x_{t-1},\,\beta_t I\right),\qquad
q(x_t\mid x_0)=\mathcal N\!\left(\sqrt{\bar\alpha_t}\,x_0,\,(1-\bar\alpha_t)I\right).
$$

Ainsi, pour obtenir un exemple au niveau $t$, il suffit de tirer **un** bruit $\epsilon\sim\mathcal N(0,I)$ et de former $x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$. Ce $\epsilon$ représente le **bruit cumulé normalisé** dans $x_t$, pas seulement la perturbation du dernier petit pas $t-1\to t$. Le bruit tiré constitue une cible disponible sans annotation humaine. [Article, alg. 1][direct] · [LMNT, `train_step`][lm-learn]

**Chaîne inverse : se servir du bruit prédit.** À chaque pas le réseau rend $\hat\epsilon_t=\epsilon_\theta(x_t,t,c)\in\mathbb R^L$, où $c$ est le mel, l’étiquette, ou une entrée omise. Pour le modèle de Kong et al., la variance est fixée par le calendrier, la moyenne dépend du réseau : [Article, éq. (2), (4), (5)][direct] et [§3.2][cond]

$$
\begin{aligned}
p_\theta(x_{t-1}\mid x_t,c)&=\mathcal N\!\left(\mu_\theta(x_t,t,c),\,\tilde\beta_t I\right),\\
\mu_\theta(x_t,t,c)&=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\hat\epsilon_t\right),\\
\tilde\beta_t&=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\quad(t>1).
\end{aligned}
$$

En synthèse standard, on part d’un tirage $x_T\sim\mathcal N(0,I)$ ; pour $t>1$, on calcule $x_{t-1}=\mu_\theta+\sqrt{\tilde\beta_t}\,z$, avec un nouveau $z\sim\mathcal N(0,I)$ indépendant. **Nuance au dernier pas :** la définition probabiliste de l’article pose $\tilde\beta_1=\beta_1$ ; les boucles LMNT et SpeechBrain renvoient la dernière moyenne **sans** ajouter de bruit à ce pas et bornent l’amplitude à $[-1,1]$ après chaque transition. C’est $x_{t-1}$, pas $\hat\epsilon_t$, qui entre au pas suivant. [Article, éq. (4)–(5)][direct] · [LMNT, `predict`][lm-infer] · [SpeechBrain, `inference`][sb-net]

![Entraînement à un niveau de bruit tiré au hasard ; synthèse par application répétée du réseau figé.](../../figures/q2_diffwave_apprentissage.png)

*Figure originale. En haut, une passe et une mise à jour des poids ; en bas, une boucle sur des états de moins en moins bruités. La condition externe reste identique pendant toute la synthèse.* [Algorithmes 1–2][direct] · [Boucle effective][lm-infer]

**Pourquoi DiffWave n’est-il pas un WaveNet autorégressif ?** Pour WaveNet, $p(x\mid c)=\prod_{n=1}^{L}p(x[n]\mid x[<n],c)$ : au moment d’émettre $x[n]$, on ne dispose pas de $x[n+1]$. DiffWave conserve les convolutions dilatées, les portes et les chemins résiduels/directs, mais exploite à chaque passe une **forme d’onde bruitée déjà complète** : le voisin futur dans $x_t$ existe. Les $L$ positions sont traitées en parallèle ; seuls les $S$ appels successifs au réseau dépendent les uns des autres (par exemple $S=6$ ou 50). On passe donc de $L$ décisions séquentielles à $S$ passes sur $L$ positions ; le travail d’une passe dépend toujours de la longueur. [van den Oord et al., WaveNet][wavenet] · [DiffWave, §3][arch] et [§5.1][vocodeur]

### Interprétation

Le mel décrit comment l’énergie se répartit entre bandes, trame après trame ; plusieurs ondes peuvent lui correspondre. Au contraire, une étiquette comme « seven » ne décrit même pas la chronologie du son. Dans les deux cas, la condition guide la prédiction du bruit à retirer. Le processus direct reste le même : la condition n’est ni un second bruit ni l’onde propre que le réseau devrait recopier. [Article, §2][direct] et [§3.2][cond]

### Limite des résultats

La démonstration de débruitage de l’article fournit des exemples d’écoute ; la §5.4 ne présente ni gain de RSB moyen, ni score de séparation. On ne peut donc pas en déduire une performance garantie du vocodeur SpeechBrain sur un mélange de locuteurs. [Article, §5.4][zero] · [Fiche du vocodeur][sb-card]

## 2.b — Quels modules interviennent dans un pas ? Que fait le bloc dilaté ?

### À retenir

Trois chemins fournissent à chaque couche le signal courant, le niveau de bruit et, dans le vocodeur, le mel aligné. Le bloc corrige le chemin principal et envoie en parallèle une contribution à la sortie. **Une couche résiduelle n’est pas un pas de diffusion** : dans le vocodeur BASE, chaque pas traverse les 30 couches. [Article, §3 et fig. 2][arch] · [LMNT, `DiffWave.forward`][lm-net]

### Résultats sourcés

![Architecture du vocodeur BASE et détail de sa couche résiduelle, avec exemple de convolution à dilatation 4.](../../figures/q2_diffwave_architecture.png)

*Figure originale d’après l’[annexe C, fig. 3][annexe-c] et [`ResidualBlock` de LMNT][lm-net]. FC : couche entièrement connectée ; skip : sortie directe d’une couche vers la tête commune.*

**Dimensions du vocodeur.** $B$ : taille du lot ; $L$ : nombre d’échantillons ; $F$ : nombre de trames mel ; $C$ : largeur résiduelle ($64$ pour BASE, $128$ pour LARGE). Le tableau omet $B$ lorsqu’il est commun. Dans les deux implémentations, le vocodeur génère $L=256F$ positions avant tout recadrage externe. [Article, §5.1][vocodeur] · [LMNT][lm-infer] · [SpeechBrain][sb-net]

| Module | Entrée → sortie | Structure et rôle |
|---|---|---|
| Projection audio | $1\times L\to C\times L$ | Convolution temporelle de largeur 1 puis ReLU : transforme l’amplitude de chaque position en $C$ caractéristiques. LMNT accepte un tableau audio $B\times L$ et ajoute lui-même l’axe canal. [LMNT][lm-net] · [Schéma de l’article][annexe-c] |
| Codage du pas | $t\to128\to512\to512$ ; puis $512\to C$ par couche | 64 sinus et 64 cosinus de $10^{4j/63}t$, $j=0,\ldots,63$. Les deux projections partagées sont suivies de SiLU/Swish, $u\,\sigma(u)$. La troisième projection est propre à chaque couche ; ses $C$ valeurs sont ajoutées à toutes les positions avant la convolution dilatée. [Article, éq. (8)][temps] · [LMNT][lm-net] |
| Alignement mel | $80\times F\to80\times16F\to80\times256F$ | Deux convolutions transposées 2D ; noyau $(3,32)$ dans l’ordre **fréquence, temps**, pas $(1,16)$, *leaky ReLU* de pente 0,4. La projection $80\to2C$ différente dans chaque couche agit ensuite par convolution $1\times1$. [Article, §5.1][vocodeur] · [LMNT][lm-net] |
| Couche résiduelle | $C\times L\to (C\times L,\ C\times L)$ | Noyau de largeur 3, bidirectionnel et dilaté, sortie $2C$ ; ajout du mel projeté, porte, puis branches résiduelle et directe. Les vocodeurs empilent trois cycles de dix couches, de dilatations $1,2,4,\ldots,512$. [Article, §3][arch] et [§5.1][vocodeur] · [LMNT][lm-net] |
| Agrégation et tête | $N$ contributions $C\times L\to C\times L\to1\times L$ | Dans le code : $s=\sum_i s_i/\sqrt N$, projection $C\to C$, ReLU, projection $C\to1$. Le dernier état résiduel n’alimente pas directement la tête. Celle-ci fournit un scalaire de bruit estimé **par position**. [LMNT][lm-net] · [SpeechBrain][sb-net] |

**Lecture algébrique d’une couche $i$.** Soit $h_i$ son entrée, $e_t$ le vecteur partagé à 512 composantes, $m$ le mel suréchantillonné et $d_i$ la dilatation. Dans les réimplémentations, $A_i$ est une projection affine ; $P_i$ et $Q_i$ sont des convolutions ponctuelles. Le signe $[\,;\,]$ désigne ici un partage selon les canaux. [LMNT, `ResidualBlock`][lm-net] · [SpeechBrain, `ResidualBlock`][sb-net]

$$
\begin{aligned}
u_i &= h_i+\operatorname{broadcast}(A_i e_t),\\
[g_i;f_i] &= \operatorname{Conv}_{k=3,d_i}(u_i)+P_i(m),\\
v_i &= \sigma(g_i)\odot\tanh(f_i),\\
[r_i;s_i]&=Q_i(v_i),\qquad h_{i+1}=(h_i+r_i)/\sqrt{2}.
\end{aligned}
$$

Dans la deuxième ligne, $P_i(m)$ est absent sans condition et devient une projection de l’étiquette (plongement partagé de dimension 128 puis $128\to2C$, répété dans le temps) dans le modèle de classe de l’article. La porte $\sigma(g_i)$ règle, entre 0 et 1, la quantité de proposition $\tanh(f_i)$ transmise. Le résidu $r_i$ affine l’entrée pour la couche suivante ; $s_i$ apporte directement l’information de cette échelle à la tête. La figure 3 de l’article dessine deux projections $C\to C$ séparées ; LMNT/SpeechBrain les réalisent par une seule projection $C\to2C$ que l’on scinde, algébriquement équivalente. Les divisions par $\sqrt2$ et $\sqrt N$ sont explicites dans le code, pas sur ce dessin. [Article, §3.2][cond] et [fig. 3][annexe-c] · [LMNT][lm-net] · [SpeechBrain][sb-net]

**Champ réceptif.** À l’instant audio $n$, un noyau de largeur 3 et de dilatation $d$ lit $n-d,n,n+d$. Augmenter $d$ espace les trois positions sans ajouter de coefficient au noyau. Pour un empilement à pas un, le champ maximal théorique du chemin audio *en une passe* a pour largeur $R=1+(k-1)\sum_i d_i$. Pour BASE comme pour LARGE : $R=1+2\times3(1+2+\cdots+512)=6\,139$ échantillons, soit environ **278 ms à 22,05 kHz** (et non 380 ms : cette dernière conversion est pour 16 kHz). L’influence maximale est de 3 069 échantillons de chaque côté du centre, sous réserve des bords du segment. En réappliquant le réseau, l’information peut se propager encore plus loin ; sur l’audio, la largeur maximale théorique après $S$ passes est $1+S(R-1)$ hors limites du segment, cohérente avec l’ordre de grandeur $S R$ de l’article. Ce n’est pas une mesure de latence. [Article, §3.3][champ] · [Paramètres du vocodeur][lm-params]

### Interprétation et différences entre versions

- Les valeurs « 30 couches, 64 canaux, 50 pas » décrivent une configuration **vocodeur**. Pour SC09 sans condition ou par classe, l’article emploie en configuration principale **36 couches, $C=256$, cycle jusqu’à 2 048, $T=200$** ; le variant par classe *deep & thin* passe à 48 couches et $C=128$. Le code LMNT est une **réimplémentation**, ainsi qualifiée par le site des auteurs ; ses chemins mel/sans mel ne constituent pas un point de contrôle à étiquettes de chiffres. Le modèle SpeechBrain publié est configuré `unconditional: False`. [Article, §5.2][incond] et [§5.3][classe] · [Site des auteurs][demo] · [LMNT][lm-net] · [Configuration publiée SpeechBrain][sb-conf]
- Même géométrie ne signifie pas entrées interchangeables. Le prétraitement LMNT choisit 20 Hz à $f_s/2$, magnitude normalisée, puis conversion en décibels et remise à l’échelle entre 0 et 1. La recette et la fiche du modèle SpeechBrain demandent 0–8 kHz, mel de Slaney normalisé selon Slaney, magnitude non normalisée et compression logarithmique. Les deux ont 80 bandes, fenêtre/FFT de 1 024 et pas de 256 ; pour une comparaison expérimentale, utiliser le prétraitement du point de contrôle retenu. Autre différence de bord : LMNT utilise le remplissage par zéros de `nn.Conv1d`, tandis que le wrapper `Conv1d` de SpeechBrain utilisé avec `padding="same"` emploie par défaut la réflexion. [LMNT, prétraitement][lm-pre] et [réseau][lm-net] · [Recette SpeechBrain][sb-train] et [wrapper `Conv1d`][sb-cnn]

### Limite des résultats

$R$ compte les positions *susceptibles* d’influencer un échantillon. Il ne dit pas lesquelles influencent effectivement la prédiction sur un extrait donné, ni quel contexte minimal suffirait pour un traitement audio en flux. [Article, discussion §3.3 et fig. 4][champ]

## 2.c — Quel coût minimise-t-on ? Que valent la latence et l’occupation mémoire ?

### À retenir

La perte porte sur le **bruit injecté** : quadratique dans l’article, absolue dans les recettes publiques examinées. Le meilleur débit BASE cité dans l’article, **5,6 secondes d’audio par seconde de calcul**, correspond au mode à **6 pas** sur V100 ; les **2,64 millions de paramètres** décrivent les poids, pas la mémoire de pointe. [Article, éq. (7)][direct] et [§5.1, tab. 1][vocodeur] · [LMNT][lm-learn] · [SpeechBrain][sb-train]

### Résultats sourcés

**Critère et unité d’entraînement.** La vraisemblance de la forme d’onde est difficile à calculer directement. L’opposé de sa borne inférieure variationnelle (ELBO) se réécrit, à une constante près, comme une somme d’erreurs quadratiques pondérées selon $t$ (éq. 6). L’objectif *effectivement retenu dans l’article* enlève ces poids (éq. 7) ; il n’est donc pas exactement l’ELBO. En notant $(x_0,c)$ un exemple et sa condition, on minimise : [Article, §2, proposition 1, éq. (6)–(7)][direct]

$$
\mathcal L_{\rm article}(\theta)=\mathbb E_{(x_0,c),\;t\sim\mathrm{Unif}\{1,\ldots,T\},\;\epsilon\sim\mathcal N(0,I)}
\left[\left\|\epsilon-\epsilon_\theta\!\left(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ t,\ c\right)\right\|_2^2\right].
$$

| Source | Coût et réglage effectivement décrits |
|---|---|
| Article original, vocodage | Erreur quadratique non pondérée sur le bruit, sans perte spectrale auxiliaire. Adam, pas $2\times10^{-4}$, lot de 16 extraits de 16 000 échantillons, un million de mises à jour, sur **8 NVIDIA 2080 Ti**. Une mise à jour n’est pas une chaîne de $T$ débruitages. [Algorithme 1][direct] · [§5.1, Training][vocodeur] |
| LMNT | `nn.L1Loss()` : moyenne des écarts absolus entre bruit injecté et bruit prédit. Adam ; tirages de $t$ indépendants par exemple du lot. Réglages par défaut : 62 trames mel, soit $62\times256=15\,872$ échantillons. [Apprentissage LMNT][lm-learn] · [Paramètres LMNT][lm-params] |
| SpeechBrain LJSpeech | La recette publique définit un coût MSE suivi d’une perte L1, mais `loss_l2_steps: 0` fait sélectionner **L1 dès la première étape**. Elle prévoit AdamW, segments de 15 872 échantillons, lots de 16. C’est la configuration de la recette, pas une reconstitution indépendante de tout l’historique du checkpoint. [Recette SpeechBrain][sb-train] · [`ScheduledLoss`][sb-sched] |

**Vitesse.** On définit $\mathrm{RTF}=\text{durée de calcul}/\text{durée d’audio produite}$ : plus le RTF est faible, mieux c’est. Les auteurs donnent l’inverse (vitesse par rapport au temps réel) pour les vocodeurs à 22,05 kHz, sur **un GPU NVIDIA V100** ; le paragraphe précise FP32 pour les modèles BASE à 20/40 pas et l’absence de noyaux spécialement optimisés. Le tableau convertit les vitesses publiées ; les intervalles MOS sont les IC à 95 % du tableau 1. [Article, §5.1, Results, tab. 1][vocodeur]

| Vocodeur | $T$ à l’entraînement | $S$ appels à l’inférence | Vitesse publiée | RTF calculé | MOS / 5 |
|---|---:|---:|---:|---:|---:|
| BASE | 20 | 20 | 2,1 × | 0,476 | 4,31 ± 0,09 |
| BASE | 40 | 40 | 1,1 × | 0,909 | 4,35 ± 0,10 |
| BASE | 50 | 50 | non donnée | — | 4,38 ± 0,08 |
| BASE rapide | 50 | 6 | 5,6 × | **0,179** | 4,37 ± 0,07 |
| LARGE | 200 | 200 | non donnée | — | 4,44 ± 0,07 |
| LARGE rapide | 200 | 6 | 3,5 × | **0,286** | 4,42 ± 0,09 |

Le modèle rapide réutilise les poids. Il emploie son **propre calendrier** de six variances ; le niveau de bruit cumulé est apparié aux niveaux d’apprentissage, avec interpolation entre deux pas si nécessaire. Pour BASE : $(0{,}0001; 0{,}001; 0{,}01; 0{,}05; 0{,}2; 0{,}5)$ ; pour LARGE, dernière valeur $0{,}7$. Il ne s’agit pas simplement d’arrêter la chaîne après ses six premières étapes. Dans l’article, WaveNet obtient 4,43 ± 0,10, avec une implémentation citée pouvant être environ 500 fois plus lente que le temps réel sans noyaux optimisés. Les auteurs signalent que les MOS des versions rapides ont été recueillis après soumission et ne sont pas forcément directement comparables aux précédents. [Article, annexe B][rapide] · [§5.1, note de bas de page du tab. 1][vocodeur]

**Poids, fichier sur disque et mémoire de calcul : trois quantités distinctes.** Par convention ici, $1\ \mathrm{Mo}=10^6$ octets, $1\ \mathrm{Mio}=2^{20}$ octets. [Nombre de paramètres publié, tab. 1][vocodeur] · [Définition du pic de tenseurs alloués, PyTorch][pic]

| Ce que l’on compte | Valeur | Interprétation et provenance |
|---|---:|---|
| Poids publiés, vocodeurs | BASE 2,64 M ; LARGE 6,91 M | À 4 octets par paramètre FP32 : **≈ 10,56 Mo** et **≈ 27,64 Mo** de poids seuls, calculés à partir des comptes arrondis. La référence WaveNet du tableau a 4,57 M de paramètres. [Article, tab. 1][vocodeur] |
| Poids BASE de la réimplémentation | **2 619 971** paramètres, soit **10 479 884 octets** en FP32 | Décompte avec biais du code LMNT : 128 (entrée) + 328 704 (codage de $t$) + 194 (suréchantillonneur) + $30\times76\,224$ (couches) + 4 225 (tête). La table sinusoïdale est un tampon fixe, pas un paramètre entraînable. Vérification indépendante sur l’archive du checkpoint SpeechBrain : somme de ses 254 zones de stockage `FloatStorage` = 10 479 884 octets. [Structure LMNT][lm-net] · [Checkpoint SpeechBrain, révision contrôlée][sb-weights] |
| Fichier distribué | SpeechBrain **10 582 085 octets** ; LMNT annonce **31 MB** | Taille totale des fichiers, pas nombre d’octets de poids ni pic de RAM. Le code de sauvegarde de LMNT sérialise en plus l’optimiseur, le pas, les paramètres de configuration et le scaler. La seule taille du fichier ne prouve pas le détail du contenu de chaque artefact. [Métadonnées du fichier SpeechBrain][sb-files] · [README LMNT][lm-readme] et [sauvegarde LMNT][lm-learn] |
| Exemple d’activation | $B\times2C\times L$ flottants | À $B=1$, $C=64$ et $L=22\,050$, **un seul** tenseur de cette forme occupe $1\times128\times22\,050\times4=11\,289\,600$ octets, soit 11,29 Mo. Exemple arithmétique pour une seconde ; il ne prétend pas mesurer le maximum du modèle. [Formes du réseau][lm-net] |

### Interprétation

- Un RTF de 0,179 signifie qu’au débit mesuré, une seconde d’audio représente environ 179 ms de calcul. Ce chiffre **ne donne pas le délai jusqu’au premier son** d’un système interactif : il faut préciser la longueur des segments, le contexte futur disponible, le matériel, le lot et ce qu’inclut le chronométrage (par exemple l’extraction du mel). Les 8 GPU d’entraînement de l’article ne sont pas le GPU du benchmark de synthèse. Le README LMNT annonce séparément **0,87** ; la ligne du benchmark ne précise ni le GPU ni le nombre d’appels. Les 4 cartes 1080 Ti mentionnées sous cette ligne concernent l’**entraînement** des poids. [Article, §5.1][vocodeur] · [README LMNT][lm-readme]
- Le pic d’inférence comprend plusieurs tenseurs vivants simultanément : états audio, mel aligné, cartes d’activations, chemins directs et éventuels espaces de travail. Les implémentations évaluent un pas après l’autre sans gradients et réutilisent les mêmes poids : augmenter $S$ accroît d’abord le **temps**, sans multiplier le stockage des poids ou imposer $S$ copies des activations. L’entraînement ajoute ce qui est conservé pour la rétropropagation, les gradients et les états de l’optimiseur. Pour documenter un pic CUDA local, fixer $B,L,S$, le type et le GPU, remettre le compteur à zéro après échauffement et relever `max_memory_allocated()` ; c’est un pic de mémoire allouée aux tenseurs par PyTorch. [Échantillonneur LMNT][lm-infer] · [Entraînement LMNT][lm-learn] · [Compteur PyTorch][pic]

### Limite des résultats

Les sources primaires citées ne publient pas un pic universel de RAM/VRAM ni une latence au premier échantillon pour le modèle SpeechBrain. Les débits V100, nombres de paramètres, tailles de checkpoints et estimations arithmétiques ci-dessus doivent rester identifiés comme tels, séparément de toute mesure sur la machine du TP. [Résultats du papier][vocodeur] · [Fiche SpeechBrain][sb-card]

[article]: https://arxiv.org/html/2009.09761v3
[direct]: https://arxiv.org/html/2009.09761v3#S2
[arch]: https://arxiv.org/html/2009.09761v3#S3
[temps]: https://arxiv.org/html/2009.09761v3#S3.SS1
[cond]: https://arxiv.org/html/2009.09761v3#S3.SS2
[champ]: https://arxiv.org/html/2009.09761v3#S3.SS3
[vocodeur]: https://arxiv.org/html/2009.09761v3#S5.SS1
[incond]: https://arxiv.org/html/2009.09761v3#S5.SS2
[classe]: https://arxiv.org/html/2009.09761v3#S5.SS3
[zero]: https://arxiv.org/html/2009.09761v3#S5.SS4
[rapide]: https://arxiv.org/html/2009.09761v3#A2
[annexe-c]: https://arxiv.org/pdf/2009.09761v3#page=16
[demo]: https://diffwave-demo.github.io/
[wavenet]: https://arxiv.org/abs/1609.03499v2
[cdiffuse]: https://github.com/neillu23/CDiffuSE
[diffsep]: https://arxiv.org/abs/2210.17327v2
[lm-readme]: https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/README.md#pretrained-models
[lm-params]: https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/params.py#L35-L58
[lm-net]: https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/model.py#L39-L165
[lm-pre]: https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/preprocess.py#L28-L52
[lm-learn]: https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/learner.py
[lm-infer]: https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/src/diffwave/inference.py#L27-L90
[sb-net]: https://github.com/speechbrain/speechbrain/blob/c672b6607d195b1fd2bf6e66c4b1eb281798bc02/speechbrain/lobes/models/DiffWave.py
[sb-cnn]: https://github.com/speechbrain/speechbrain/blob/c672b6607d195b1fd2bf6e66c4b1eb281798bc02/speechbrain/nnet/CNN.py#L367-L497
[sb-train]: https://github.com/speechbrain/speechbrain/blob/c672b6607d195b1fd2bf6e66c4b1eb281798bc02/recipes/LJSpeech/TTS/vocoder/diffwave/hparams/train.yaml
[sb-sched]: https://github.com/speechbrain/speechbrain/blob/c672b6607d195b1fd2bf6e66c4b1eb281798bc02/speechbrain/nnet/schedulers.py
[sb-card]: https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md
[sb-conf]: https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/hyperparams.yaml
[sb-weights]: https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/diffwave.ckpt
[sb-files]: https://huggingface.co/api/models/speechbrain/tts-diffwave-ljspeech/tree/04d306972b4c4dd296f7cf7bd243238010a0608f
[pic]: https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html

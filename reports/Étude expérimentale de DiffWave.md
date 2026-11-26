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

# Q2.d — Expérience locale de vocodage avec DiffWave

## 1. Quel système est effectivement testé ?

### Réponse

Nous testons une **resynthèse conditionnée par un spectrogramme Mel**. Le premier test compare les calendriers d’inférence à 50 et à 6 étapes sur la voix originale. Le second demande ce que restitue le même vocodeur à 6 étapes si le Mel est calculé sur cette voix additionnée de bruit. Dans les deux cas, la cible des métriques est **le même extrait de parole original**. Le bruit aléatoire initial de l’échantillonneur n’est pas le bruit acoustique ajouté à la parole. [Fiche du modèle SpeechBrain](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md) · [Implémentation de l’inférence](https://github.com/speechbrain/speechbrain/blob/31c1e329048c0380dc7f2acbe680c44a036b6286/speechbrain/lobes/models/DiffWave.py)

### Modèle et données vérifiés

- **Poids utilisés :** `speechbrain/tts-diffwave-ljspeech`, révision `04d306972b4c4dd296f7cf7bd243238010a0608f`, fichier `diffwave.ckpt`, 10 582 085 octets, SHA-256 `b434ac56f45486ec899e4ef50fb1bab09443bbe4ccc844acae35486e89541fc2`. Chargement CPU `strict=True`, toutes les clés reconnues ; **2 619 971 paramètres** dénombrés dans le réseau chargé. [Binaire épinglé](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/resolve/04d306972b4c4dd296f7cf7bd243238010a0608f/diffwave.ckpt) · [Empreinte publiée par l’éditeur](https://huggingface.co/api/models/speechbrain/tts-diffwave-ljspeech/tree/04d306972b4c4dd296f7cf7bd243238010a0608f?expand=true)
- **Réseau :** classes officielles `DiffWave` et `DiffWaveDiffusion` de SpeechBrain 1.0.3, sans modification. 30 blocs résiduels, 64 canaux, dilatations répétées tous les 10 blocs, 80 canaux de conditionnement. En mode standard : 50 variances linéaires de 0,0001 à 0,05. En mode rapide : `[0.0001, 0.001, 0.01, 0.05, 0.2, 0.5]`, avec correspondance interpolée aux niveaux de bruit de l’entraînement ; il ne s’agit pas de conserver les six premières itérations standard. [Configuration officielle](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/hyperparams.yaml) · [Code de l’échantillonneur utilisé](https://github.com/speechbrain/speechbrain/blob/31c1e329048c0380dc7f2acbe680c44a036b6286/speechbrain/lobes/models/DiffWave.py) · [DiffWave, Kong et al.](https://arxiv.org/abs/2009.09761)
- **Parole :** trois fichiers distincts de LJSpeech. Une locutrice anglophone, Linda Johnson ; audio mono PCM signé 16 bits, 22 050 Hz. Nous utilisons les **36 864 premiers échantillons de chacun** (1,671836735 s ; 5,01551 s de références distinctes au total), sans rééchantillonnage pour le vocodeur, sans normalisation de crête ni filtrage. La durée de calcul est indépendante de la longueur des fichiers d’origine. [Description et provenance du corpus](https://keithito.com/LJ-Speech-Dataset/) · [Copies des WAV, révision Coqui épinglée](https://github.com/coqui-ai/TTS/tree/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs)

| Extrait, ordre `i` | Durée source | SHA-256 du WAV complet |
|---|---:|---|
| [`LJ001-0002`, 0](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/LJ001-0002.wav) | 1,8995 s | `6563390fa42121eeeab15f49fa91fd26afe000022bfdaaa882f06224ad549599` |
| [`LJ001-0013`, 1](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/LJ001-0013.wav) | 2,5845 s | `5e54634a3612eea474a0a48bc9788e769d52803ca386504c2c17a647bafb3584` |
| [`LJ001-0011`, 2](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/LJ001-0011.wav) | 4,5118 s | `3f919a050cf54a2aefdbd11c198a680fbbe0c45e46477ad0d6549c883cbc21c2` |

Repères d’identification : les phrases entières sont respectivement « in being comparatively modern. », « than in the same operations with ugly ones. » et « it is of the first importance that the letter used should be fine in form; ». Les extraits expérimentaux ne reprennent que le début de ces phrases. [Manifeste des transcriptions LJSpeech distribué par NVIDIA](https://raw.githubusercontent.com/NVIDIA/tacotron2/master/filelists/ljs_audio_text_train_filelist.txt)

### Portée et limites de provenance

Ces énoncés appartiennent au **corpus d’entraînement** de ce modèle ; leur présence individuelle dans l’apprentissage du checkpoint n’est pas établie. Il s’agit d’un test de fonctionnement sur des extraits d’une même voix, pas d’un test de généralisation à des locuteurs inconnus. « Propre » signifie ici « sans notre bruit ajouté », pas « exempt de tous les défauts historiques de l’enregistrement ». [Recette SpeechBrain et répartition annoncée 90/10](https://github.com/speechbrain/speechbrain/blob/31c1e329048c0380dc7f2acbe680c44a036b6286/recipes/LJSpeech/TTS/vocoder/diffwave/hparams/train.yaml) · [Remarques du producteur de LJSpeech](https://keithito.com/LJ-Speech-Dataset/)

Le **checkpoint distinct de LMNT** a aussi été recherché. Le lien des auteurs a renvoyé `HTTP 403 Forbidden` depuis la machine lors d’une requête GET partielle ; le SHA-256 officiel attendu est `d415d2117bb0bba3999afabdd67ed11d9e43400af26193a451d112e2560821a8`. Les deux poids HF portant des noms proches (`fusing/diffwave-vocoder-ljspeech`, `valhalla/diffwave-vocoder-test`) n’ont pas cette empreinte. Aucune mesure ci-dessous ne leur est attribuée. [Dépôt LMNT](https://github.com/lmnt-com/diffwave/blob/0594106093b8d8c444de8bd8cd26482f653c569f/README.md#pretrained-models) · [Index HF du premier candidat](https://huggingface.co/api/models/fusing/diffwave-vocoder-ljspeech/tree/main/diffwave?expand=true) · [Second candidat](https://huggingface.co/api/models/valhalla/diffwave-vocoder-test/tree/main/diffwave?expand=true)

## 2. Comment reproduire les entrées, la synthèse et les mesures ?

### Préparation et échantillonnage

Pour la phrase d’indice `i`, on construit une seule réalisation de bruit blanc gaussien `z` (graine NumPy `2400+i`). On la met à l’échelle sur **tout l’extrait** selon le rapport des normes, pauses comprises. Le RSB effectivement calculé est de 10,000000 dB pour chacun à l’arrondi ; aucune saturation (crêtes du mélange : respectivement 0,537 ; 0,922 ; 0,805). L’entrée bruitée évaluée directement est exactement celle utilisée pour le conditionnement bruité. Les tirages **internes** sont indépendants de ce bruit externe : la graine PyTorch `8500+i` est réinitialisée pour chaque synthèse de la même phrase. Ainsi, le bruit blanc initial est identique entre les trois synthèses, et les tirages au fil des pas sont identiques entre les deux synthèses à 6 pas. [WAV sources, ci-dessus](https://github.com/coqui-ai/TTS/tree/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs) · [Échantillonnage stochastique SpeechBrain](https://github.com/speechbrain/speechbrain/blob/31c1e329048c0380dc7f2acbe680c44a036b6286/speechbrain/lobes/models/DiffWave.py)

Extrait de prétraitement (la virgule décimale française n’est pas utilisée dans le code) :

```python
import numpy as np, torch
from scipy.io import wavfile
from speechbrain.lobes.models.HifiGAN import mel_spectogram

fs, pcm = wavfile.read(wav_path)                     # PCM mono int16, fs = 22050
N = 144 * 256
x = pcm[:N].astype(np.float32) / 32768
z = np.random.default_rng(2400+i).standard_normal(N)
z *= np.linalg.norm(x.astype(float)) / (10**(10/20) * np.linalg.norm(z))
x10 = (x + z).astype(np.float32)

def mel(x):
    m = mel_spectogram(22050, 256, 1024, 1024, 80, 0, 8000, 1.0,
                       False, 'slaney', 'slaney', True, torch.from_numpy(x))
    return m[None, :, :144].contiguous()
```

Conditionnement conforme à la fiche du checkpoint : magnitude STFT à fenêtre de Hann de 1 024 points, centrée avec réflexion aux bords, pas de 256 ; filtres Mel 0–8 kHz, 80 bandes, échelle et normalisation de Slaney ; compression `ln(max(Mel, 10⁻⁵))`. La trame centrée supplémentaire à l’extrémité est retirée : les 144 trames conservées donnent **exactement** 144 × 256 échantillons générés. Ce traitement s’applique au propre et au bruité à l’identique. [Fiche du checkpoint](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md) · [Implémentation Mel et compression](https://github.com/speechbrain/speechbrain/blob/31c1e329048c0380dc7f2acbe680c44a036b6286/speechbrain/lobes/models/HifiGAN.py)

Extrait d’inférence (les poids sont déjà présents ; `m` vaut `mel(x)` ou `mel(x10)`) :

```python
from time import perf_counter
from speechbrain.lobes.models.DiffWave import DiffWave, DiffWaveDiffusion
from speechbrain.nnet.diffusion import GaussianNoise

torch.set_num_threads(4); torch.set_num_interop_threads(1)
net = DiffWave(80, 30, 64, 10, 50).eval()
net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
diff = DiffWaveDiffusion(net, 50, GaussianNoise(), 1e-4, 0.05).eval()
fast = [0.0001, 0.001, 0.01, 0.05, 0.2, 0.5]
with torch.inference_mode():
    torch.manual_seed(8500+i)
    tic = perf_counter()
    y = diff.inference(unconditional=False, scale=256, condition=m,
                       fast_sampling=(steps == 6), fast_sampling_noise_schedule=fast)
    elapsed = perf_counter()-tic
    rtf = elapsed / (y.numel()/22050)                 # lot de taille 1
```

### Indicateurs et chronométrage

- **LSD** (dB ; plus bas = plus proche) : `mean_m(sqrt(mean_k((10·log10((P_x+ε)/(P_y+ε)))²)))` ; `P=|STFT|²`, `ε=10⁻¹⁰`. Les 513 fréquences linéaires unilatérales, de 0 à 11,025 kHz, et les 145 trames sont toutes incluses. FFT 1 024 non normalisée, Hann périodique, pas 256, centrée, zéros aux bords pour l’évaluation spectrale. Les moyennes ne pondèrent pas les fréquences par leur énergie : les bandes faibles peuvent contribuer fortement. Aucune compensation de gain, recherche de retard ou estimation de décalage appliquée avant la LSD/STOI. Convention locale détaillée pour lever l’ambiguïté entre variantes de LSD ; [mesures par extrait](mesures.csv).
- **STOI** (plus haut = mieux) : `pystoi.stoi(x,y,22050,extended=False)`, prédicteur intrusif d’intelligibilité basé sur les corrélations temporelles d’enveloppes par bandes. L’implémentation passe à 10 kHz et écarte les trames silencieuses ; ce n’est pas un pourcentage de mots reconnus. [Taal et al., 2011](https://doi.org/10.1109/TASL.2011.2114881) · [Implémentation pystoi](https://github.com/mpariente/pystoi)
- **PESQ-WB** (plus haut = mieux) : `pesq(16000, x16, y16, 'wb')`, après rééchantillonnage polyphasé identique 22 050 → 16 000 Hz (`scipy.signal.resample_poly(...,320,441)`). Indice de qualité perceptuelle objective, pas une note attribuée par des auditeurs ni un test clinique. [PESQ, implémentation v0.0.4](https://github.com/ludlows/PESQ/tree/12e50a123643960795e4f6ee08b9dbcb53601b51) · [UIT-T P.862.2](https://www.itu.int/rec/T-REC-P.862.2/en)
- **RTF** : temps mural d’un appel complet à l’échantillonneur CPU / durée produite (s/s). `RTF=1` signifie temps réel ; `RTF>1` signifie plus lent que le temps réel. Un échauffement à 6 étapes, de même taille, est exclu. Sont inclus : construction du calendrier, tirages gaussiens internes et réseau ; sont exclus : téléchargements, lecture, création/chargement du réseau, extraction Mel, métriques, écriture et tracé. Une mesure par condition et extrait ; ordre des deux calendriers propres inversé pour la deuxième phrase. CPU Intel Core i5-1135G7, 4 threads intra-op, 1 inter-op, `OPENBLAS_NUM_THREADS=1`, lots de taille 1, float32. Les temps dépendent de la charge et du matériel ; [durées individuelles](mesures.csv).

### Reproduction de l’environnement local

Python 3.11.16 géré par `uv`, paquets CPU `torch==2.6.0+cpu`, `torchaudio==2.6.0+cpu`, `speechbrain==1.0.3`, `numpy==2.4.6`, `scipy==1.17.1`, `pystoi==0.4.1`, `pesq==0.0.4`, `matplotlib==3.11.2`. Les roues CPU, l’environnement, les enregistrements entiers et les sorties d’inférence ne sont pas nécessaires dans le répertoire du rapport. Commandes depuis la racine du TP :

```bash
uv venv --python 3.11 /tmp/opencode/diffwave-env
uv pip install --python /tmp/opencode/diffwave-env/bin/python \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  'torch==2.6.0+cpu' 'torchaudio==2.6.0+cpu' 'speechbrain==1.0.3' 'huggingface-hub==0.36.2' \
  'numpy==2.4.6' 'scipy==1.17.1' 'pystoi==0.4.1' 'matplotlib==3.11.2' \
  'setuptools==84.2.1' 'wheel==0.48.0' 'cython==3.3.2'
uv pip install --python /tmp/opencode/diffwave-env/bin/python --no-build-isolation 'pesq==0.0.4'
/tmp/opencode/diffwave-env/bin/python scripts/q2_diffwave_experience.py
```

## 3. Que montrent les mesures locales ?

### Mesures et résultat principal

**Sur les trois extraits propres, le passage de 50 à 6 étapes divise le temps de synthèse par 7,80**, avec un écart moyen de STOI de −0,00044. **Sur le mélange à +10 dB, la sortie à 6 étapes est spectralement plus proche du propre que le mélange initial, mais conserve beaucoup de bruit** ; sa qualité reste très inférieure à celle de la synthèse à partir d’un Mel propre. [Mesures locales par phrase](mesures.csv) · [Comparaison spectrale](../../figures/q2_diffwave_spectrogrammes.png)

| Signal comparé à la même référence propre | PESQ-WB ↑ | STOI ↑ | LSD, dB ↓ | Synthèse, s/extrait ↓ | RTF ↓ |
|---|---:|---:|---:|---:|---:|
| Mel propre → DiffWave, 50 étapes | 3,226 | 0,9630 | 12,07 | 156,81 | 93,80 |
| Mel propre → DiffWave, 6 étapes | 3,187 | 0,9626 | 12,14 | 20,11 | 12,03 |
| Entrée bruitée à +10 dB, sans traitement | 1,092 | 0,8894 | 27,95 | — | — |
| Mel de l’entrée bruitée → DiffWave, 6 étapes | 1,230 | 0,8980 | 19,92 | 18,46 | 11,04 |

Moyennes arithmétiques sur **n = 3 extraits distincts**, de durée identique. Le témoin bruité est mesuré avant synthèse ; la durée du vocodeur ne s’y applique pas. Neuf synthèses chronométrées (trois par extrait), **586,14 s** de calcul cumulé, hors échauffement et évaluation. Aucun chiffre du compte rendu de comparaison ou des performances publiées sur GPU n’est incorporé dans ces résultats. [Les 12 observations et les neuf chronométrages, pleine précision](mesures.csv)

### Interprétation et limites

- **Compromis propre.** La LSD augmente de **0,065 dB**, le PESQ-WB baisse de **0,039** et le STOI baisse de **0,00044** en moyenne. Les différences ne sont pas uniformes : sur `LJ001-0002`, par exemple, les trois indices sont très légèrement meilleurs à six étapes. Les temps individuels vont de **154,36 à 158,07 s** pour 50 pas et de **18,30 à 21,83 s** pour 6 pas. Le gain `Σt₅₀/Σt₆ = 7,797` est proche du rapport de nombres de pas 50/6 ≈ 8,33 ; les deux modes restent **plus lents que le temps réel sur ce CPU**. [Mesures appariées](mesures.csv)
- **Effet du conditionnement bruité.** Comparée à l’entrée bruitée, la sortie gagne en moyenne **0,0086 de STOI** et **0,137 de PESQ-WB**, et sa LSD baisse de **8,03 dB** ; les trois différences vont dans ces sens sur les trois extraits. Mais, à calendrier identique (6 pas), le PESQ-WB reste à **1,230** contre **3,187** avec un Mel propre. La distorsion spectrale reste aussi nettement plus forte (19,92 contre 12,14 dB). Le Mel bruité impose une partie du contenu spectral du bruit ; une amélioration partielle d’un score ne démontre pas un débruitage fiable. [Mesures appariées](mesures.csv) · [Nature du conditionnement](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md)
- **Portée.** Une seule locutrice, trois débuts de phrase courts d’un même chapitre, un niveau de bruit blanc et une graine par extrait ; pas d’étude perceptuelle auprès d’auditeurs, de bruit non stationnaire, de variation intergraines ni d’intervalle de confiance. Les écarts de quelques millièmes ne prouvent pas une équivalence perceptive générale, et les RTF de deux appels à six pas ne traduisent pas une différence de complexité causée par le bruit. Le but est de tester le fonctionnement du vocodeur, pas de valider un système appris pour rehausser la parole. [Mesures locales](mesures.csv) · [Source LJSpeech](https://keithito.com/LJ-Speech-Dataset/) · [Exemple de modèle spécialisé : CDiffuSE](https://arxiv.org/abs/2202.05256)

### Figure et fichiers d’écoute

**Légende proposée (figure 23).** Spectrogrammes de `LJ001-0002` (premières 1,672 s) : (a) parole originale ; (b, c) reconstructions à 50 et 6 étapes à partir du Mel propre ; (d) même parole avec bruit blanc à +10 dB ; (e) reconstruction à 6 étapes à partir du Mel de (d). Les cinq images utilisent la **même référence**, le maximum de la puissance STFT de (a), et les mêmes limites de couleur [−80, 0] dB. Fréquence linéaire jusqu’à 11,025 kHz. [Figure effectivement générée](../../figures/q2_diffwave_spectrogrammes.png)

Sur cet exemple, les alternances de plages de parole et de faible énergie des panneaux (b) et (c) suivent celles de (a). Les bandes horizontales de basse fréquence restent visibles. En (d), l’énergie s’étale sur toute la bande, même là où (a) était sombre. Le fond est plus faible en haut du panneau (e) qu’en (d), mais reste bien visible dans les creux de l’original, notamment vers 0,4–0,6 s. La figure illustre donc une atténuation partielle, sans retour au spectre du signal propre. [Figure à échelle commune](../../figures/q2_diffwave_spectrogrammes.png)

Vérification numérique supplémentaire sur ce seul extrait : au-delà de 8 kHz, le rapport de puissance STFT intégrée relativement à l’original, `10 log10(Σ P_y / Σ P_x)` sur toutes les trames et les bins `f > 8000 Hz`, vaut **+14,96 dB pour l’entrée bruitée et +1,02 dB pour sa resynthèse à 6 étapes**. C’est cohérent avec la différence visible en haut des panneaux (d) et (e). Un niveau intégré redevenu proche n’implique pas que les détails de la parole aient été récupérés ; cette bande n’est d’ailleurs pas décrite explicitement dans les filtres Mel du conditionnement. [Paramètres Mel du modèle](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md) · [Figure locale](../../figures/q2_diffwave_spectrogrammes.png)

Les cinq signaux de cet exemple sont aussi conservés en FLAC mono 22,05 kHz, PCM 16 bits, sans renormalisation individuelle. Les métriques sont calculées sur les tableaux flottants **avant** cet export d’écoute : [original](ecoute/LJ001-0002-original.flac), [propre, 50 étapes](ecoute/LJ001-0002-propre_50.flac), [propre, 6 étapes](ecoute/LJ001-0002-propre_6.flac), [entrée +10 dB](ecoute/LJ001-0002-bruit_entree.flac), [issue du Mel bruité, 6 étapes](ecoute/LJ001-0002-bruit_6.flac).

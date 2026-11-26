# DiffWave : poids, données de parole et protocole reproductible

## 1. Quel checkpoint utiliser pour le vocodage à 22,05 kHz ?

### Conclusion
Le checkpoint SpeechBrain **est disponible localement** et son SHA-256 correspond exactement à celui du dépôt de l’éditeur. Il génère une onde à partir d’un spectrogramme Mel ; il ne prend pas directement une onde bruitée en entrée. [Fiche du modèle](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md)

### Constats sourcés
- **Poids** : `/tmp/opencode/tp3-diffwave-shared/diffwave.ckpt` ; 10 582 085 octets ; SHA-256 `b434ac56f45486ec899e4ef50fb1bab09443bbe4ccc844acae35486e89541fc2`. GET intégral HTTP 200 ; archive de sérialisation PyTorch contenant `diffwave/data.pkl` et des blocs de stockage ; contrôle CRC réussi pour les 256 entrées ZIP. Révision : `04d306972b4c4dd296f7cf7bd243238010a0608f`. [Lien binaire épinglé](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/resolve/04d306972b4c4dd296f7cf7bd243238010a0608f/diffwave.ckpt) · [Taille et SHA-256 publiés par le dépôt](https://huggingface.co/api/models/speechbrain/tts-diffwave-ljspeech/tree/04d306972b4c4dd296f7cf7bd243238010a0608f)
- **Configuration** : `/tmp/opencode/tp3-diffwave-shared/hyperparams.yaml` ; SHA-256 `8c71371e4e513e8f81b9d896d6c3c0b04170d0547373abb65cf0c6e9c891f084`. Modèle conditionnel, 30 couches résiduelles de 64 canaux, cycle de dilatations de longueur 10, 50 pas et bornes de variance 0,0001 et 0,05. [Configuration de cette révision](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/resolve/04d306972b4c4dd296f7cf7bd243238010a0608f/hyperparams.yaml)
- **Préparation propre à ce checkpoint** : charger le PCM en flottants à l’échelle usuelle de l’onde ; conserver 22 050 Hz. Mel de magnitude (`power=1.0`) à 80 bandes, `n_fft=win_length=1024`, hop 256, 0–8 000 Hz, `normalized=False`, `norm="slaney"`, `mel_scale="slaney"`, `compression=True`. Le hop de synthèse est aussi 256. La variante rapide utilise **la séquence** `[0.0001, 0.001, 0.01, 0.05, 0.2, 0.5]`, pas les six premiers pas de la grille standard. Copie de la [fiche](https://huggingface.co/speechbrain/tts-diffwave-ljspeech/blob/04d306972b4c4dd296f7cf7bd243238010a0608f/README.md) : `/tmp/opencode/tp3-diffwave-shared/speechbrain-model-card.md`, SHA-256 `c27e93b3a3f686863d9b070364f27d943bb51dd1e22556b16c6f87da81b43467`. La fiche historique écrit `mel_spectogram` ; la [recette publiée actuellement](https://github.com/speechbrain/speechbrain/blob/develop/recipes/LJSpeech/TTS/vocoder/diffwave/hparams/train.yaml) emploie `mel_spectrogram`.

### Interprétation expérimentale
- Comparaison proposée à données appariées : pour chaque extrait propre `s`, produire une seule réalisation de bruit blanc `n` à graine consignée. Poser `x = s + n × rms(s)/(rms(n) × 10^(10/20))` ; mesurer le SNR réellement obtenu avant toute saturation. Calculer le Mel de `s` et de `x` avec le même traitement, synthétiser chacun à 50 et 6 pas et comparer sur une même fenêtre temporelle. Consigner séparément les graines du bruit d’entrée et de l’échantillonnage du vocodeur. Le bruit interne initial du processus de diffusion n’est pas le bruit ajouté à l’enregistrement. Fondement : [inférence SpeechBrain](https://github.com/speechbrain/speechbrain/blob/develop/speechbrain/lobes/models/DiffWave.py) et [article DiffWave](https://arxiv.org/abs/2009.09761).
- Sur CPU, chronométrer la synthèse seule avec le nombre de threads fixé et publier aussi la durée produite : `RTF = temps de synthèse / durée audio produite`. Une sortie indépendante en phase peut avoir un mauvais SNR échantillon à échantillon malgré une parole intelligible ; compléter par une comparaison spectrale et une écoute appariée. Ce sont des recommandations de protocole, pas des résultats. [Nature générative de l’onde produite](https://arxiv.org/abs/2009.09761)

### Limites
- La [fiche SpeechBrain](https://huggingface.co/speechbrain/tts-diffwave-ljspeech) indique un entraînement sur LJSpeech sans fournir la liste des identifiants effectivement vus. Ne pas qualifier les extraits ci-dessous de « jeu de test disjoint » pour ce checkpoint. Les mesures locales de qualité et de vitesse restent à réaliser ; aucune valeur d’un autre compte rendu n’est reprise ici.

## 2. Quels fichiers de parole réels sont déjà disponibles ?

### Conclusion
Six fichiers non synthétiques sont disponibles, dont deux fournis directement par le site du corpus. Chaque URL ci-dessous a renvoyé le WAV intégral : en-tête RIFF/WAVE, PCM mono signé 16 bits, 22 050 Hz, charge utile complète, signal non nul. Aucun rééchantillonnage ni téléchargement du corpus entier. LJSpeech est la lecture en anglais par Linda Johnson ; Keith Ito a réalisé l’alignement et l’annotation. [Présentation officielle et format](https://keithito.com/LJ-Speech-Dataset/)

### Constats sourcés

| Chemin absolu du WAV | Échantillons | Durée (s) | Octets | SHA-256 du fichier | Source directe |
|---|---:|---:|---:|---|---|
| `/tmp/opencode/tp3-diffwave-shared/LJ001-0002.wav` | 41 885 | 1,8995 | 83 814 | `6563390fa42121eeeab15f49fa91fd26afe000022bfdaaa882f06224ad549599` | [WAV Coqui](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/LJ001-0002.wav) |
| `/tmp/opencode/tp3-diffwave-shared/LJ001-0013.wav` | 56 989 | 2,5845 | 114 022 | `5e54634a3612eea474a0a48bc9788e769d52803ca386504c2c17a647bafb3584` | [WAV Coqui](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/LJ001-0013.wav) |
| `/tmp/opencode/tp3-diffwave-shared/LJ001-0011.wav` | 99 485 | 4,5118 | 199 014 | `3f919a050cf54a2aefdbd11c198a680fbbe0c45e46477ad0d6549c883cbc21c2` | [WAV Coqui](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/LJ001-0011.wav) |
| `/tmp/opencode/tp3-diffwave-shared/LJ001-0004.wav` | 113 309 | 5,1387 | 226 662 | `3c9cce186f26b6690b1d96a6a640c3f1bdb10e1f206738344190fa264955a7af` | [WAV Coqui](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/wavs/LJ001-0004.wav) |
| `/tmp/opencode/tp3-diffwave-shared/LJ037-0171.wav` | 167 226 | 7,5839 | 334 496 | `d4c1fdbe920c2efeb525dcc067ed01c7feaa07ded719a98bd7e62a8f277cd0cd` | [WAV de l’éditeur LJSpeech](https://keithito.com/LJ-Speech-Dataset/LJ037-0171.wav) |
| `/tmp/opencode/tp3-diffwave-shared/LJ025-0076.wav` | 185 146 | 8,3966 | 370 336 | `b31133c05e9667a27db5be539ca089aa99e95ca7bef52040c902ff781680873a` | [WAV de l’éditeur LJSpeech](https://keithito.com/LJ-Speech-Dataset/LJ025-0076.wav) |

- Repères d’identification : `LJ001-0002` « in being comparatively modern. » ; `LJ001-0004` « produced the block books, which were the immediate predecessors of the true printed book, ». [Métadonnées Coqui](https://raw.githubusercontent.com/coqui-ai/TTS/dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/metadata.csv) ; copie : `/tmp/opencode/tp3-diffwave-shared/coqui-metadata.csv`, SHA-256 `2727a6428189a0213d480b2de5eceb159877c2b99b0027b22115d076c868938d` (extrait, pas un index exhaustif).
- `LJ001-0013` « than in the same operations with ugly ones. » ; `LJ001-0011` « it is of the first importance that the letter used should be fine in form; ». [Manifeste Tacotron 2 publié par NVIDIA](https://raw.githubusercontent.com/NVIDIA/tacotron2/master/filelists/ljs_audio_text_train_filelist.txt).
- `LJ037-0171` commence par « The examination and testimony of the experts… » ; `LJ025-0076` par « Many animals of even complex structure… ». [Lecteurs et transcriptions du corpus](https://keithito.com/LJ-Speech-Dataset/#sample-data).

### Interprétation expérimentale
- Les trois premières lignes offrent trois énoncés entiers en environ 9,00 s cumulées par condition, sans choisir arbitrairement un point de coupe dans une phrase. Les deux dernières permettent de varier les passages et ont une provenance directe. [Corpus et segmentation](https://keithito.com/LJ-Speech-Dataset/)

### Limites
- Une seule locutrice. « Propre » désigne ici la référence sans bruit ajouté pour l’expérience ; le producteur signale que les sources LibriVox étaient distribuées en MP3 128 kbit/s et pouvaient comporter des artefacts. [Limites à la source](https://keithito.com/LJ-Speech-Dataset/)

## 3. Quelles alternatives faut-il distinguer du checkpoint retenu ?

### Conclusion
LMNT documente un autre vocodeur DiffWave sur LJSpeech ; Amphion propose un vocodeur à 24 kHz ; CDiffuSE vise directement l’amélioration d’une parole bruitée à 16 kHz. Leurs conditionnements, leurs données et leurs checkpoints ne sont pas interchangeables. [LMNT](https://github.com/lmnt-com/diffwave) · [Amphion](https://huggingface.co/Amphion/diffwave) · [CDiffuSE](https://github.com/neillu23/CDiffuSE)

### Constats sourcés

| Publication | Modèle et données | Disponibilité effectivement observée |
|---|---|---|
| [LMNT, README officiel](https://github.com/lmnt-com/diffwave#pretrained-models) | 22,05 kHz, FP32, 1 000 578 mises à jour ; entraîné sur LJSpeech en excluant `LJ001*` et `LJ002*` ; 31 MB annoncés. | [Lien officiel des poids](https://lmnt.com/assets/diffwave/diffwave-ljspeech-22kHz-1000578.pt) : HTTP 403 `AccessDenied` après redirection, document XML, **pas** des poids. Empreinte attendue publiée `d415d2117bb0bba3999afabdd67ed11d9e43400af26193a451d112e2560821a8` ; pas de copie locale. |
| [Amphion, fiche officielle](https://huggingface.co/Amphion/diffwave) | Vocodeur DiffWave entraîné sur 125 h de parole et 80 h de chant ; [configuration publiée](https://huggingface.co/Amphion/diffwave/blob/main/diffwave/args.json) à **24 000 Hz**. | [Poids directs](https://huggingface.co/Amphion/diffwave/resolve/main/diffwave/checkpoint/epoch-1980_step-1311424_loss-0.036577/pytorch_model.bin) : GET partiel HTTP 206, octets 0–1023/10 881 477, en-tête ZIP et `pytorch_model/data.pkl` reconnus. Contrôle du début du binaire uniquement. |
| [CDiffuSE, auteurs](https://github.com/neillu23/CDiffuSE#pretrained-models) | Amélioration conditionnelle de parole ; recette VoiceBank-DEMAND à 16 kHz. Le *Base* distribué est entraîné sans préentraînement Mel ; le *Large* est décrit comme celui de l’article. [Article](https://arxiv.org/abs/2202.05256) | [Dossier officiel](https://drive.google.com/drive/folders/1QQCiJSc8yrXvuCnyA8vrRplPiStuoD6M?usp=sharing) listant Base et Large. [Base, `weights-370200.pt`, lien binaire](https://drive.usercontent.google.com/download?id=1dRtpI77Ds2RV7_dEjR6BmMyWkwB4C7U-&export=download&confirm=t) : GET HTTP 200, début de flux ZIP PyTorch `archive/data.pkl` et clés `step` et `model` observés. Pas de téléchargement intégral ; binaire du Large non vérifié. |

### Interprétation expérimentale
- Si la question est « le vocodeur préserve-t-il la parole lorsque son Mel est bruité ? », SpeechBrain répond à cette question. Si la question est « le modèle a-t-il été entraîné pour enlever le bruit observé ? », c’est CDiffuSE qui correspond à la tâche. Une mesure sur le premier ne constitue pas une évaluation du second. [Fiche du vocodeur](https://huggingface.co/speechbrain/tts-diffwave-ljspeech) · [Objectif de CDiffuSE](https://arxiv.org/abs/2202.05256)

### Limites
- Les performances du [papier DiffWave](https://arxiv.org/abs/2009.09761) et le facteur temps réel annoncé par [LMNT](https://github.com/lmnt-com/diffwave#pretrained-models) appartiennent à leurs configurations ; ce ne sont ni des mesures du checkpoint SpeechBrain sur ce CPU, ni des résultats pour les six fichiers ci-dessus.

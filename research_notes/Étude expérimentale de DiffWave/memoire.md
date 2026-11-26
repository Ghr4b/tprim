# Mesure du pic de mémoire CPU — complément de la question 2c

Un processus Python 3.11.16 neuf a chargé DiffWave sous PyTorch CPU 2.6.0 et SpeechBrain 1.0.3, avec quatre threads de calcul et un thread inter-op. La référence `LJ001-0002`, les 144 trames mel, le lot de taille un, la durée de 1,67184 s et les poids sont identiques à la question 2d. Un seul appel au calendrier à six pas a été exécuté sans gradient avec la graine 8500, **sans échauffement**. La sortie de cet essai a aussi été comparée à celle utilisée pour les métriques par `numpy.testing.assert_allclose` (`rtol=1e-6`, `atol=1e-7`) : vérification réussie.

| Instant | RSS courante (`/proc/self/status`, Mio) | Maximum cumulé (`ru_maxrss`, Mio) |
|---|---:|---:|
| Modules chargés | 284,09 | 283,28 |
| Réseau chargé et mel prêt, avant synthèse | 320,13 | 319,42 |
| Après une synthèse à 6 pas | 515,28 | 586,16 |

Sous Linux, `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024` convertit le maximum en Mio (1 Mio = 2²⁰ octets). Ces compteurs proviennent d'interfaces noyau distinctes ; leur comptabilisation n’est pas synchrone. Pour une comparaison homogène on retient les deux pics issus de `getrusage` : **319,42 → 586,16 Mio**, soit un maximum cumulatif supérieur de 266,74 Mio. Ce sont des valeurs de processus entier (interpréteur, bibliothèques, poids, allocations en cache, tampons, activations) et non des mesures du seul tenseur de poids. Ce cas ne renseigne pas sur la VRAM ou sur la mémoire d’entraînement.

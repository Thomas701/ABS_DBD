# PerfectQTE

## Lancer l'application sous Windows

Python 3.10 ou plus récent doit être installé. Depuis PowerShell, dans ce dossier,
installer les dépendances une première fois :

```powershell
python -m pip install -r requirements.txt
```

Puis double-cliquer sur **Lancer PerfectQTE.bat**, ou exécuter :

```powershell
python app.py
```

Le fichier `model.pt` fourni doit rester dans le dossier. Aucun réentraînement
n'est nécessaire pour lancer l'application.

Au premier lancement après une installation ou un réentraînement, le moteur
TensorRT du modèle est compilé (environ 40 secondes sur une RTX 3090 Ti,
message « Building the TensorRT engine »), puis réutilisé depuis le dossier
`engines/`. Sans TensorRT (paquet `tensorrt-cu12` absent ou pas de GPU NVIDIA),
l'application utilise PyTorch, un peu plus lent.

## Exe unique à envoyer (autre PC)

`dist/portable/PerfectQTE.exe` est un fichier unique, autonome : il suffit de
l'envoyer, rien à installer. Le modèle (`model.onnx`) est intégré à l'exe. Un
`model.onnx` placé à côté de l'exe est prioritaire, ce qui permet de le mettre à
jour sans renvoyer l'exe (`model.onnx` est produit par `train.py` à côté de `model.pt`).

Le réseau tourne avec **ONNX Runtime**, sans PyTorch :

- sur la **carte graphique** via **DirectML**, qui fonctionne avec toute carte
  DirectX 12 : NVIDIA, AMD (et Intel Arc). Les cartes graphiques intégrées au
  processeur et le rendu logiciel de Windows sont ignorés ;
- ou sur le **processeur**.

Au lancement, chaque carte graphique et le processeur sont chronométrés sur une
image d'essai et **le plus rapide est conservé** : la carte n'est utilisée que si
elle répond effectivement plus vite. La console affiche la mesure, par exemple
`Timing: NVIDIA GeForce RTX 3090 Ti 1.44 ms, processeur 5.94 ms -> NVIDIA GeForce RTX 3090 Ti`,
et la ligne d'information du verdict indique le moteur (`dxcam/dml` = carte graphique,
`dxcam/cpu` = processeur).

Mesures sur le PC de développement (RTX 3090 Ti, processeur 20 threads), temps
d'analyse d'une image : DirectML environ 2,5 ms, processeur environ 6 ms, contre
13 ms pour l'ancienne version PyTorch sur processeur. Sur l'exe portable, verdict
environ 3 ms après l'affichage de l'image avec la carte graphique.

Pour forcer un moteur : `PerfectQTE.exe --backend directml` (carte graphique) ou
`--backend onnx-cpu` (processeur). Pour mesurer la réactivité sur un autre PC :
`PerfectQTE.exe --benchmark` depuis un terminal ouvert dans le dossier de l'exe.

Pour la reconstruire : double-cliquer sur **Construire PerfectQTE portable.bat**.
Le script crée au premier lancement un environnement séparé `.venv-portable`
(PyTorch version processeur, ONNX Runtime DirectML), sans toucher à l'installation
Python principale. PyTorch y sert seulement à exporter `model.onnx` depuis `model.pt`
si besoin ; il n'est pas inclus dans l'exe.

## Version .exe GPU (dossier, ce PC)

Le dossier `dist/PerfectQTE/` contient **PerfectQTE.exe** : double-cliquer dessus
lance la même application, sans installer Python ni les dépendances. Copier le
dossier entier (environ 7 Go, surtout CUDA et TensorRT) : l'exe ne fonctionne pas
seul. Un pilote NVIDIA récent reste nécessaire pour le GPU ; sans lui,
l'application tourne sur le processeur.

`model.pt` et `engines/` sont à côté de l'exe : après un réentraînement, il suffit
de remplacer `dist/PerfectQTE/model.pt` (le moteur TensorRT est alors recompilé
une fois). Sur une carte non NVIDIA, cette version utilise DirectML comme l'exe
portable, avec `model.onnx`, réexporté automatiquement quand `model.pt` change. La fenêtre de console affiche le chargement et les messages d'erreur.
Les options de `live.py` fonctionnent aussi avec l'exe, par exemple
`PerfectQTE.exe --benchmark` ou `PerfectQTE.exe --list`.

Pour reconstruire l'exe après une modification du code : double-cliquer sur
**Construire PerfectQTE.exe.bat** (ou `python -m PyInstaller PerfectQTE.spec --noconfirm`).

## Réglages

1. Choisir l'écran qui affiche le jeu, à l'aide des vignettes si plusieurs écrans
   sont connectés. Avec un seul écran, celui-ci est choisi automatiquement.
2. Renseigner les touches souhaitées : **Touche 1 = OUI / good**,
   **Touche 2 = NEUTRE / standard**, **Touche 3 = NON / bad**.
   Cliquer sur le champ puis appuyer sur la touche souhaitée : elle s'affiche
   automatiquement, sans écrire son nom. Un nouvel appui remplace la touche
   précédente. Cliquer sur **×** à droite du champ pour supprimer l'affectation.
   Un champ vide désactive les appuis pour ce verdict. Entrée, Espace, Tabulation,
   les flèches et les touches de fonction peuvent également être affectées.
3. Régler le **délai minimal en millisecondes** (500 ms par défaut). Ce délai
   commence après le relâchement de chaque touche et s'applique à toutes les touches : un
   changement de verdict ne permet pas de le contourner. Zéro désactive l'attente.
4. Régler la **préférence standard / good**, distincte du seuil de confiance :
   - **0 %** : aucun appui pour good ; attendre standard et utiliser Touche 2.
   - **100 %** : accepter chaque good et utiliser Touche 1, sous réserve du délai.
   - **Entre les deux** : probabilité d'accepter un passage good. Par exemple,
     25 % accepte en moyenne un passage sur quatre. Un passage good ignoré
     reste ignoré jusqu'au changement de verdict, même s'il dure plusieurs images.
   Les verdicts standard et bad utilisent toujours leur propre touche si elle est
   renseignée. Un good ignoré ne déclenche pas la touche standard à sa place.
5. Régler le **délai de réponse après un good** (curseur de 0 à 1 seconde, par pas
   de 10 ms, 0 par défaut) : temps d'attente entre la détection d'un good accepté et
   l'appui sur Touche 1. L'appui a lieu à la fin du délai même si le verdict a changé
   entre-temps ; pendant l'attente, aucune autre touche n'est appuyée. Le délai
   minimal entre deux appuis commence ensuite, au relâchement. Ce délai ne concerne
   que good : standard et bad restent immédiats. Mettre en pause (fenêtre de réglages
   au premier plan), changer la touche ou fermer l'outil annule un appui en attente.
6. Facultatif, cadre **Captures d'écran** : cocher **OUI / good**, **NEUTRE /
   standard** et/ou **NON / bad** pour enregistrer une capture de tout l'écran (ou
   de la zone `--region`) chaque fois que le verdict affiché devient l'un d'eux.
   Une seule capture par passage : un verdict qui reste affiché n'en reprend pas,
   et un même verdict n'est pas recapturé moins de 0,5 s après. Choisir le dossier
   avec **Parcourir…** ou taper son chemin complet (Entrée pour valider ;
   `%USERPROFILE%` et les autres variables sont acceptées). Les fichiers
   `PerfectQTE <date heure>.jpg` sont rangés dans un sous-dossier `good`,
   `standard` ou `bad`, prêts à être relus ou ajoutés aux images d'entraînement
   après vérification. Dossier par défaut : `Images\PerfectQTE` ; le dernier
   dossier choisi est mémorisé (`%APPDATA%\PerfectQTE\settings.json`), les cases
   repartent décochées à chaque lancement. L'image est prise juste après celle qui a
   changé le verdict (une image d'écran plus tard avec dxcam) ; l'écriture JPEG se
   fait en arrière-plan, mais la copie de l'écran retient l'analyse environ 10 à
   20 ms à chaque capture (écran 1440p). Le nombre de captures enregistrées s'affiche
   dans la ligne d'information du verdict, ou l'erreur si le dossier est inutilisable.
7. Cliquer sur **Démarrer**, puis remettre le jeu au premier plan pour qu'il
   reçoive les touches simulées. L'application analyse une zone au centre de
   l'écran sélectionné ; l'aperçu permet de vérifier son cadrage.

## Modifier les paramètres pendant l'exécution

Après le chargement du modèle, la fenêtre **Réglages** reste disponible à côté
du verdict. Vous pouvez la fermer et la rouvrir avec le bouton **Réglages…**
du verdict, sans arrêter ni recharger le modèle.

- Tous les réglages s'appliquent immédiatement, sans bouton à valider : touches
  capturées ou supprimées, curseurs, choix de l'écran, case d'aperçu, cases et
  dossier des captures d'écran, et délai (pris en compte à chaque chiffre tapé). Tant que le délai saisi n'est pas un
  nombre entier valide, le délai précédent reste utilisé. Le bouton **Fermer**
  ferme simplement la fenêtre.
- Pendant que cette fenêtre a le focus, les appuis sont suspendus pour éviter
  que l'outil tape dans les champs. L'analyse de l'écran continue. Revenir au jeu
  ou fermer la fenêtre de réglages réactive les appuis.
- Modifier ou désactiver une touche relâche la touche en cours. Le délai minimal
  reste respecté après ce relâchement. Changer d'écran abandonne une analyse
  encore en cours sur l'ancien écran.

La fenêtre rouverte affiche les valeurs actuellement utilisées, y compris un
seuil modifié avec les raccourcis du verdict. Modifier la préférence good
réévalue le passage en cours avec le même tirage, sans multiplier les chances
en déplaçant le curseur.

Tant qu'un verdict accepté reste affiché, sa touche peut être répétée après chaque
délai minimal. La préférence ne change pas le verdict affiché par le modèle.
Le seuil de confiance détermine si la détection est assez sûre pour afficher
OUI ou NEUTRE.

Chaque appui débute immédiatement puis maintient la touche pendant une durée
cible variable de **60 à 140 ms**, généralement proche de 90 ms, avant de la relâcher.
La durée effective peut être supérieure selon l'ordonnancement de Windows.
Le relâchement est programmé en arrière-plan : l'analyse de l'écran continue
pendant le maintien. Les appuis ne se chevauchent pas, même avec un délai de zéro.
Fermer l'outil relâche immédiatement la touche maintenue ; une erreur du moteur
déclenche également cette libération. Ces durées donnent un appui moins instantané,
mais les événements restent des entrées logicielles signalées comme injectées
par Windows.

Déplacer le verdict en le faisant glisser. Pour arrêter l'application et les
appuis, faire un **clic droit sur la fenêtre du verdict**, ou cliquer dessus puis
appuyer sur **Échap**. Quand cette fenêtre a le focus, `+` / `-` et les flèches
haut / bas règlent le seuil de confiance.

## Réactivité

Sur un PC de test (RTX 3090 Ti, écran 144 Hz), le verdict est prêt environ
**2 ms** après l'affichage de l'image par Windows.
`python live.py --benchmark` mesure ce délai sur votre machine.

- **Capture** : **dxcam** (duplication du bureau DXGI) copie la zone analysée
  en environ 1 ms, contre environ 7 ms avec la capture GDI de `mss`. Le thread
  d'analyse est réveillé par Windows dès qu'une nouvelle image est composée,
  sans attente active ; chaque image est donc analysée au rythme de
  rafraîchissement de l'écran (144 analyses/s sur un écran 144 Hz). Quand l'écran
  ne change pas, ou que seule la souris a bougé, la dernière analyse reste
  valable et n'est pas recalculée ; la ligne d'information du verdict affiche
  alors moins de fps.
- **Modèle** : sur GPU, le réseau tourne avec **TensorRT** en float16, chaque
  BatchNorm fusionnée dans sa convolution. Le moteur est construit directement
  depuis les poids PyTorch (`qte_trt.py`, sans export ONNX). Le prétraitement
  (redimensionnement identique à l'entraînement), TensorRT et le softmax sont
  enregistrés dans un seul *CUDA graph* : un lancement GPU par image, environ
  0,35 ms d'inférence contre 0,5 ms avec PyTorch. Sur les images d'entraînement,
  TensorRT donne le même verdict que PyTorch pour chaque image. Sans carte NVIDIA
  utilisable par PyTorch, l'application passe par ONNX Runtime (DirectML ou
  processeur, le plus rapide des deux, voir l'exe portable) ; `model.onnx` contient
  le même redimensionnement que l'entraînement, et donne le même verdict que
  PyTorch sur 300 images d'entraînement sur 300 (écart de probabilité inférieur à 0,00001).
  Pour forcer un moteur : `python live.py --backend torch`, `--backend tensorrt`,
  `--backend directml` ou `--backend onnx-cpu`.
- **Priorités** : pendant l'exécution, le processus passe en priorité CPU haute,
  le thread d'analyse en priorité la plus haute, le travail GPU en priorité
  haute, et le mode « efficacité » de Windows 11 est désactivé pour que
  l'analyse ne soit pas ralentie quand le jeu est au premier plan. Ces réglages
  disparaissent à la fermeture. Pour les désactiver : `python live.py --no-boost`.

L'analyse est plafonnée à 240 images par seconde (`--fps`, 0 = sans limite).
Si dxcam n'est pas installé ou échoue (pilote, session à distance, zone à cheval
sur deux écrans), l'application bascule automatiquement sur `mss`. La méthode
utilisée s'affiche dans la ligne d'information du verdict. Pour forcer une
méthode : `python live.py --capture mss` ou `--capture dxcam`.

## Réentraîner le modèle

Ranger les images (captures 1920×1080 du jeu) dans `good/`, `standard/` et
`bad/`, puis :

```powershell
python train.py --folds 5     # validation croisée puis entraînement final
python train.py --skip-val    # entraînement final seul (environ 7 minutes)
python train.py --folds 5 --skip-final   # rapport de validation seul, model.pt inchangé
```

Le modèle précédent est remplacé : en garder une copie si besoin. `model.onnx`,
utilisé par l'exe portable, est exporté à côté de `model.pt` à la fin de
l'entraînement. La validation
croisée prédit chaque image avec un modèle qui ne l'a jamais vue, regroupe les
images par séquence de skill check et par vidéo, affiche le score par vidéo et
liste les images mal classées, utile pour repérer une étiquette erronée.

Recette par défaut depuis le 4 décembre 2026 : 50 époques (30 avant ; 97,4 % en
validation croisée contre 96,2 %), entrée 192 px (128 px avant le 2 décembre) et
tirage équilibré entre vidéos (`--no-balance-videos` pour revenir au tirage par
classe seule). Le cache des images préparées (`cache_crops_192.pt`) est
reconstruit dès qu'une image est ajoutée, retirée, déplacée ou modifiée.
Fermer les jeux pendant l'entraînement : il va environ trois fois plus vite.

## Ligne de commande

`python live.py` lance directement le verdict avec les touches désactivées par
défaut. Exemple avec les touches pour good et standard :

```powershell
python live.py --monitor 1 --key-good space --key-standard space --cooldown-ms 500 --good-percent 75 --good-delay-ms 120
```

Captures d'écran à chaque passage good ou standard :
`python live.py --screenshot-on good standard --screenshot-dir "D:\Captures QTE"`.

Pour afficher les écrans : `python live.py --list`. Pour les autres options :
`python live.py --help`.

## Vérification

```powershell
python -m unittest discover -s tests -v
```

Les tests simulent les appuis clavier sans envoyer de touches au système.

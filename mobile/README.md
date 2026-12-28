# PlaqueScan : application Android du projet plaques

Cette application Android lit les plaques d'immatriculation **sur le téléphone, sans connexion**. Elle reprend la chaîne figée du projet le 25/12/2026 à 15:24, sans aucun nouvel entraînement ni réglage :

- YOLOv8-nano pour trouver la plaque ;
- segmentation OpenCV pour isoler les caractères ;
- SVM sur des descripteurs HOG pour lire chaque caractère ;
- règles de reconstruction pour obtenir le texte (Latine, Maroc normale, Maroc WW).

Installée et testée sur deux téléphones : **Samsung Galaxy A52 (SM-A525F, Android 14)**, où ont été faites toutes les mesures de parité et de temps, et **Samsung Galaxy A35 5G (SM-A356E, Android 17)**.

| | |
|---|---|
| APK | `mobile/PlaqueScan.apk` (48,8 Mo, release, arm64-v8a, Android 8.0 ou plus) |
| Permissions | caméra seulement (pas d'accès Internet) |
| Temps de lecture | environ 130 ms par image en médiane, YOLO compris (environ 80 ms sur le PC) |
| Écrans | bienvenue (animation en boucle qui résume la chaîne : détection, rognage, segmentation, lecture ; bouton « Commencer »), accueil (photo, galerie, historique, 4 exemples), caméra avec cadre de visée, résultat avec les étapes, historique (version 1.3 : les 50 dernières lectures, avec photo réduite, plaque, texte, type et date, gardées seulement dans le dossier privé de l'application ; suppression d'une lecture ou de tout l'historique ; l'historique n'a aucun effet sur la lecture) |

## 1. Installer

**Avec l'APK déjà construit**

1. Copier `mobile/PlaqueScan.apk` sur le téléphone.
2. L'ouvrir et autoriser « Installer des applications inconnues ».

**Depuis le PC, téléphone branché en USB** (débogage USB activé)

```
mobile\installer_apk.bat          construit l'APK release, le copie dans mobile\PlaqueScan.apk et l'installe
mobile\installer_apk.bat sans     installe mobile\PlaqueScan.apk sans reconstruire
```

Pour construire, il faut le JDK 17 et le SDK Android (platform 35). Le chemin du SDK se trouve dans `PlaquesMobile/local.properties`. L'APK release est signé avec la clé de débogage : il convient pour une démonstration, pas pour le Play Store.

## 2. Ce que fait l'application

1. La photo vient de la caméra (1920 × 1440), de la galerie ou des exemples. Elle est décodée en BGR comme `cv2.imdecode`, sans redimensionnement. Les photos **HEIC/HEIF** (format par défaut de l'appareil photo des Samsung), qu'OpenCV ne sait pas lire, passent par le décodeur d'Android (version 1.1, orientation EXIF appliquée, côté réduit à 4096 px au plus) ; les JPEG et PNG ne sont jamais décodés ainsi, la parité avec le PC est donc inchangée. Ensuite, la même fonction que sur le PC lit l'image entière.
2. L'écran Résultat affiche :
   - la photo avec les boîtes, le texte lu au format plaque, le type et la confiance YOLO ;
   - les étapes : plaque rognée, image binaire avec les caractères gardés (vert) et les formes écartées (rouge), puis les caractères 20 × 20 avec la lecture brute du SVM ;
   - les détails techniques : taille, lignes, barres, S1 et S2.
3. Les 4 exemples sont ceux du dashboard (`app/exemples/`) :

| Exemple | Lecture du téléphone | Type | PC |
|---|---|---|---|
| Plaque latine | 51G37307 | Latine | identique |
| Marocaine normale | 17666 \| د \| 8 | Maroc | identique |
| Marocaine provisoire (WW) | 609008 WW | Maroc provisoire (WW) | identique |
| Cas d'échec | NSSSANVR | Latine | identique |

Pour le cas d'échec, l'écran Résultat affiche aussi, dans un encadré rouge, le texte réel « 66859 | ب | 8 » et la raison de l'échec :

- la plaque est inclinée ;
- les barres « | » ne sont pas trouvées, donc la plaque est lue comme latine.

Cet exemple est gardé exprès pour montrer une limite de la chaîne figée, qui fait la même erreur sur le PC. L'encadré évite qu'on le prenne pour un défaut de l'application.

## 3. Comment la chaîne a été portée

Aucun fichier figé n'a été modifié : les 8 fichiers `src/`, les 5 modèles et le jeu synthétique sont inchangés. Le gel a été vérifié avant et après chaque export.

| Partie (PC) | Sur le téléphone | Contrôle |
|---|---|---|
| YOLOv8n `models/yolo_plaques.pt` | Export ONNX (opset 18, 1×3×320×320 → 1×5×2100), lancé par ONNX Runtime 1.32 ; post-traitement réécrit avec les réglages par défaut de `predict()` d'Ultralytics 8.4, lus dans Ultralytics (confiance 0,25, IoU 0,5, 1000 boîtes) | 108 images de validation YOLO : mêmes plaques, boîtes identiques au pixel près, écart de confiance de 1e-6 |
| Prétraitement, segmentation (OpenCV) | Port Kotlin ligne à ligne avec OpenCV Android 5.0.0 (même version que le PC) ; arrondis de Python reproduits (`round` bancaire, `int`, `np.median`…) | Parité, section 4 |
| HOG (scikit-image) | Réécrit en Kotlin pur, mêmes calculs en float32 | 408 caractères : identiques au bit près |
| SVM RBF (scikit-learn) | Vecteurs de support exportés dans `svm_hog.bin`, vote un-contre-un de libsvm et scores « ovr » réécrits en Kotlin | 150 caractères : mêmes classes, scores à 3e-14 près |
| Règles (types, S1, S2, corrections) | Port Kotlin de `recognition.py` et `pipeline.py` | Tests unitaires avec les sorties Python |

Le contrat entre les deux côtés se trouve dans `app/src/main/assets/modele.json` : empreintes SHA-256 des fichiers source et exportés, réglages, classes et contrôles.

Pour refaire l'export : `python -m pip install onnx onnxruntime onnxslim`, puis `python mobile/outils/exporter_modeles.py`. Ces paquets ne servent qu'à l'export : le reste du projet n'en a pas besoin. Le script vérifie le gel avant et après, recontrôle l'ONNX contre PyTorch sur la validation YOLO, et retire des métadonnées de l'ONNX le chemin local d'entraînement qu'Ultralytics y écrit.

## 4. Parité PC / téléphone

Le lot contient **214 images de validation**, aucune image de test :

- 63 photos marocaines et 45 photos Kaggle de la validation YOLO ;
- 100 images Hugging Face de validation ;
- les 6 exemples du dashboard.

Le PC lit ces images avec la chaîne figée (`mobile/parite/references_pc.json`). Le téléphone relit exactement les mêmes octets dans un test instrumenté (`PariteTest.kt`).

**Version 1.2 (gel v2 du 28/12/2026, README principal section 8.10).** La segmentation récupère un caractère collé au cadre au bout de la rangée (option `bout_rangee`, `recupererBoutRangee` dans `Segmentation.kt`). La parité a été refaite sur le **Galaxy A35** avec le même lot ; les fichiers de `mobile/parite/` sont ceux de la v1.2. Résultat : **même accord PC / téléphone qu'en v1.0** (texte identique 180 / 225 avec IPP, **224 / 225** sans IPP, le même seul écart dû à CLAHE), et plaques justes **27 / 144 sur le PC, 28 / 144 sur le téléphone** (`hf_val_762`, juste sur le téléphone seulement, comme avant). Les tableaux ci-dessous sont ceux de la v1.0 (Galaxy A52).

| Contrôle | PC (chaîne figée) / téléphone | PC sans Intel IPP / téléphone |
|---|---|---|
| Images reçues identiques (SHA-256) | 214 / 214 | 214 / 214 |
| Même nombre de plaques détectées | 214 / 214 | 214 / 214 |
| Boîtes YOLO identiques au pixel près | 225 / 225 | 225 / 225 |
| Segmentation identique | 165 / 225 | 224 / 225 |
| Texte final identique | **180 / 225** | **224 / 225** |
| Type de plaque identique | 224 / 225 | 224 / 225 |
| Images entièrement identiques | 138 / 214 | **213 / 214** |

**D'où viennent les écarts ?**

- Sur Windows, OpenCV accélère le redimensionnement cubique avec **Intel IPP**. La chaîne utilise ce redimensionnement pour ramener la plaque à 93 px de haut, quand elle est plus petite.
- IPP arrondit autrement que le code ARM du téléphone : environ 1 000 pixels diffèrent de ±1 niveau de gris. Ensuite, CLAHE amplifie l'écart et Otsu bascule quelques pixels. Cela suffit parfois à couper un caractère autrement.
- Si on refait les lectures du PC avec IPP désactivé (`cv2.ipp.setUseIPP(False)`, référence `references_pc_sans_ipp.json`), le téléphone donne le même texte sur **224 plaques sur 225**. Le portage est donc exact. Le seul écart restant vient d'un arrondi de CLAHE entre x86 et ARM.
- La référence officielle reste celle avec IPP : c'est le réglage par défaut, celui de la chaîne figée.

**Ces écarts changent-ils la précision ?** Non. Le calcul a été fait sur les images étiquetées du lot, avec les règles de score de la chaîne figée (`mobile/parite/precision_parite.md`) :

| Lecture | Maroc : normales | Maroc : WW | Maroc : étrangères | Hugging Face | Total |
|---|---|---|---|---|---|
| PC (chaîne figée) | 4 / 50 | 6 / 9 | 0 / 1 | 16 / 84 | 26 / 144 (18,1 %) |
| Téléphone | 4 / 50 | 6 / 9 | 0 / 1 | 17 / 84 | 27 / 144 (18,8 %) |

- Les chiffres du PC sont exactement les scores de validation officiels du projet (10/60 photos marocaines, 16/84 plaques HF sur ces 100 images).
- Les écarts touchent surtout des plaques déjà mal lues sur le PC. Une seule plaque change de statut : elle est juste sur le téléphone seulement (`hf_val_762`).
- Sur des écarts aussi petits, ±1 plaque n'est pas une différence significative.

**Refaire la parité**

```
python mobile/outils/references_parite.py              # références PC + copie des 214 images dans androidTest/assets
python mobile/outils/references_parite.py --sans-ipp   # référence PC sans IPP (facultatif)
cd mobile/PlaquesMobile
gradlew installDebug installDebugAndroidTest
adb shell am instrument -w -e class ma.emsi.plaques.PariteTest ma.emsi.plaques.test/androidx.test.runner.AndroidJUnitRunner
adb exec-out run-as ma.emsi.plaques cat files/parite/resultat_telephone.json > ../parite/resultat_telephone.json
cd ../..
python mobile/outils/comparer_parite.py [--sans-ipp]   # -> mobile/parite/resultat_parite*.md
python mobile/outils/precision_parite.py               # -> mobile/parite/precision_parite.md
```

`EtapesTest.kt` enregistre les images intermédiaires de la segmentation sur le téléphone (argument `images`). On peut ainsi les comparer pixel par pixel avec celles du PC.

## 5. Structure

```
mobile/
├── README.md, installer_apk.bat, PlaqueScan.apk (non versionné)
├── outils/
│   ├── exporter_modeles.py      export YOLO -> ONNX et SVM -> svm_hog.bin, contrôles, modele.json
│   ├── reference_numpy.py       HOG et SVM refaits en NumPy (plan du code Kotlin), comparés à scikit
│   ├── references_parite.py     lot de parité + lectures du PC
│   ├── comparer_parite.py       PC contre téléphone
│   └── precision_parite.py      précision PC contre téléphone sur les images étiquetées
├── parite/                      références, résultats du téléphone, rapports .md
└── PlaquesMobile/               projet Android (Kotlin, Jetpack Compose, CameraX)
    └── app/src/
        ├── main/java/ma/emsi/plaques/
        │   ├── ml/              Py.kt (arrondis Python), Pretraitement, Detecteur (ONNX), Segmentation,
        │   │                    Hog, Svm, Regles, Lecture, Chaine
        │   └── ui/              écrans bienvenue, accueil, caméra, résultat, historique ; PlaquesViewModel, Historique
        ├── main/assets/         yolo_plaques.onnx, svm_hog.bin, modele.json, exemples/
        ├── test/                ReglesTest, HogSvmTest (40 vrais caractères, sorties scikit)
        └── androidTest/         PariteTest, EtapesTest
```

Pour lancer les tests unitaires : `gradlew testDebugUnitTest`.

## 6. Limites

- La précision est celle de la chaîne figée, ni meilleure ni moins bonne. Les plaques marocaines normales restent difficiles (lettre arabe et barres), voir la section 8 du README principal.
- La caméra demande une plaque bien visible et assez grande : en dessous de 30 px de large, la lecture échoue presque toujours (cause « trop petite » du README principal).
- L'APK est construit pour arm64-v8a uniquement, soit presque tous les téléphones récents.
- Le texte s'affiche toujours de gauche à droite, comme sur la plaque. Une marque LTR invisible est ajoutée à l'affichage autour de la lettre arabe, mais le texte lu n'est pas modifié.

## 7. Licences des composants

| Composant | Licence |
|---|---|
| Ultralytics YOLOv8 (modèle exporté en ONNX) | AGPL-3.0 : projet académique, code source public |
| OpenCV 5.0.0 (Android) | Apache 2.0 |
| ONNX Runtime 1.32.0 (Android) | MIT |
| Jetpack Compose, CameraX, AndroidX | Apache 2.0 |
| Polices Inter et Space Grotesk | SIL Open Font License 1.1 (`PlaquesMobile/licences/`) |

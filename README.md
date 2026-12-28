# Détection et reconnaissance de plaques d'immatriculation

**Sujet 6 : License Plate Detection and Recognition (Image)**
Module **Vision Artificielle**, Prof. **Houda Orchi**, EMSI, année **2026-2027**
Binôme : **Chouaib Iktache**, **Salah-Eddine Haitam** (répartition des tâches : [REPARTITION.md](REPARTITION.md))

Le système détecte les plaques de tout pays avec YOLOv8-nano. Il lit ensuite, avec une segmentation OpenCV et un classifieur K-NN ou SVM, trois types de plaques :

| Type | Exemple | Affichage | Classes autorisées |
|---|---|---|---|
| **Maroc normale** | `12345\|B\|6` | 12345 \| ب \| 6 | chiffres, 6 lettres arabes, « \| » |
| **Maroc provisoire (WW)**, véhicules neufs | `609008WW` | 609008 WW | chiffres, lettres latines |
| **Latine** (Europe, Amérique, Inde, Vietnam…) | `AL652AE` | AL652AE | chiffres, lettres latines |

**Application Android** : la chaîne figée tourne aussi sur téléphone, hors ligne (APK `mobile/PlaqueScan.apk`, testé sur Samsung Galaxy A52 et Galaxy A35). Résumé en section 9 ; portage, installation et parité avec le PC : [mobile/README.md](mobile/README.md).

Tous les chiffres de ce document viennent d'exécutions réelles. Résumé en français pour la présentation : [RESUME.md](RESUME.md). Notebook principal, exécuté : `notebooks/projet_plaques.ipynb`.

## Résultats finaux (test, évaluation unique)

La chaîne a été **figée** le 25/12/2026 (réglages et empreintes SHA-256 du code et des modèles : `results/configuration_figee_v1.json`), puis évaluée **une seule fois** sur les tests (section 8.8). Une petite correction de la segmentation a été ajoutée **après** ce test, le 28/12/2026 (gel v2, `results/configuration_figee.json`) : elle est mesurée sur la validation seulement, les chiffres de test ci-dessous restent ceux du gel v1 (section 8.10). Entre crochets : **intervalle de confiance à 95 %**. Il est calculé par la méthode de Wilson pour les pourcentages, et par bootstrap pour le CER et la détection (2000 tirages avec remise des plaques ou des images). Les intervalles des caractères (Wilson) sont enregistrés dans `results/caracteres_test_IC95.json`.

| Étape | Jeu de test | Nombre | Score | Marge (IC 95 %) |
|---|---|---|---|---|
| **Détection** (YOLOv8n) | Latines (Kaggle) | 46 images | mAP@0.5 = 0,880 ; rappel = 0,820 | [0,766 ; 0,970] ; [0,700 ; 0,940] |
| | Latines (Kaggle) **sans les 3 doublons** trouvés à l'audit final (section 4.2) | 43 images | mAP@0.5 = 0,863 ; rappel = 0,804 | [0,738 ; 0,967] ; [0,681 ; 0,954] |
| | Marocaines | 65 images | mAP@0.5 = 0,972 ; rappel = 0,966 | [0,931 ; 1,000] ; [0,954 ; 1,000] |
| **Caractères** (SVM + HOG) | Vrais caractères du test HF (latins), toutes classes | 1658 | 0,860 ± 0,011 (3 graines) | [0,843 ; 0,876] |
| | Les mêmes, classes latines seules | 1658 | 0,903 ± 0,003 (3 graines) | [0,888 ; 0,916] |
| **Plaque complète, latines** | Test HF complet (texte HF, 4-10 caractères) | 733 | 20,9 % exactes ; CER 0,496 | [18,1 % ; 24,0 %] ; [0,464 ; 0,526] |
| | Vietnamiennes, 1 ligne (textes fiables) | 291 | **48,1 %** exactes ; CER 0,139 | [42,4 % ; 53,8 %] ; [0,117 ; 0,164] |
| | Plaques vérifiées à la main, texte corrigé | 82 | 29,3 % exactes ; CER 0,328 | [20,5 % ; 39,9 %] ; [0,254 ; 0,418] |
| **Plaque complète, marocaines** | Test marocain | 53 | **pas de score** : textes du test non annotés (52/53 plaques détectées) | — |
| | Validation marocaine, plaques uniques (**score OPTIMISTE**, réglages faits dessus) | 35 | 17,5 % exactes ; CER 0,494 | [6,1 % ; 30,9 %] ; [0,392 ; 0,603] |
| **Temps CPU** | Test HF, chaîne complète | 719 images | 45 ms par image (médiane 44 ms) | 95 % des images sous 64 ms |

**À retenir.** La détection est solide. La **segmentation est la première cause d'échec** : 358 des 580 plaques ratées du test HF ont un nombre de caractères faux. Les plaques marocaines restent mal lues.

---

## 1. Les 4 phases

| Phase | Contenu | Code |
|---|---|---|
| 1. Prétraitement | Redimensionnement 320×320 (avec bandes grises, sans déformation), ouverture et fermeture morphologiques | `src/preprocessing.py` |
| 2. Extraction | Détection de la plaque (YOLOv8n, CPU) et segmentation des caractères par contours | `src/detection.py`, `src/segmentation.py` |
| 3. Apprentissage | K-NN et SVM sur les pixels bruts et sur HOG, avec des caractères synthétiques 20×20 | `src/features.py`, `src/classifier.py` |
| 4. Reconnaissance | Type de plaque, reconstruction de la chaîne (« numéro \| lettre \| région », « 609008 WW »…), correction 0/O, 1/I, 8/B par position | `src/recognition.py`, `src/pipeline.py` |

Point important : le 320×320 sert **uniquement à YOLO**. La boîte trouvée est remise à l'échelle de l'image d'origine, et la plaque est rognée **dans l'original**. Certaines plaques ne font qu'une dizaine de pixels de large, et leurs caractères seraient illisibles dans l'image réduite.

## 2. Structure du projet

```
projet_CV/
├── data/              données (non versionnées, voir section 3)
├── notebooks/         projet_plaques.ipynb (notebook principal, exécuté)
├── src/               config.py, preprocessing.py, detection.py, segmentation.py,
│                      features.py, classifier.py, recognition.py, pipeline.py,
│                      evaluation_finale.py (gel de la chaîne + évaluations uniques du test)
├── models/            modèles entraînés (YOLO, K-NN, SVM)
├── results/           figures, métriques, journaux ; scores_finaux.json, configuration_figee.json
├── app/               dashboard Streamlit (app.py), outils d'annotation (annoter.py, verifier_hf.py)
├── mobile/            application Android PlaqueScan (lecture sur le téléphone, hors ligne) : mobile/README.md
├── requirements.txt, Dockerfile, docker-compose.yml
└── README.md, RESUME.md, REPARTITION.md
```

## 3. Données

Les données ne sont pas incluses, **sauf trois petits fichiers dérivés** (1,3 Mo en tout) : `data/caracteres_synthetiques.npz` (le jeu d'entraînement des caractères, qui fait partie du gel), `data/caracteres_reels_hf_validation.npz` et `data/caracteres_reels_hf_test.npz` (vrais caractères découpés). Ils suffisent pour exécuter le notebook et vérifier le gel sur un clone du dépôt. Les jeux d'origine sont à télécharger à la main dans `data/zips/` :

| Jeu | Lien | Format à choisir |
|---|---|---|
| Car License Plate Detection (Kaggle, andrewmvd) | https://www.kaggle.com/datasets/andrewmvd/car-plate-detection | zip |
| Moroccan License Plate Detection (Roboflow, naima-el-menani, v4) | https://universe.roboflow.com/naima-el-menani/moroccan-license-plate-detection | **YOLOv8** (pas « Oriented Bounding Boxes ») |
| License plate text recognition (Hugging Face, sonnetechnology) | https://huggingface.co/datasets/sonnetechnology/license-plate-text-recognition-full/tree/main/data | les 3 fichiers `.parquet` |

Une fois décompressés, ils sont rangés ainsi : `data/kaggle_plates/`, `data/morocco_plates/` et `data/hf_plates/` (`train`, `validation` et `test.parquet`).

`data/morocco_test_labels.csv` doit contenir le vrai texte des plaques marocaines de test, **saisi à la main par nous** (format `numéro|lettre|région`). À la date de l'évaluation finale, ces 53 textes n'étaient pas encore saisis (section 4.5).

Remarque technique : sur notre machine Windows, une règle de sécurité (« Application Control ») bloque `pyarrow`, dont dépend la librairie `datasets`. Les fichiers parquet Hugging Face sont donc lus avec **polars**. Le contenu lu est identique.

## 4. Qualité des données

L'exploration a révélé trois problèmes qui auraient faussé les scores. Ils ont été détectés et corrigés **avant** l'entraînement. Un dernier problème, plus petit, a été trouvé à l'**audit final**, après l'évaluation : 3 images Kaggle du test ont une jumelle en train ou en val. Il est décrit et mesuré dans la section 4.2.

### 4.1 Base marocaine (Roboflow) : fuite entre train et test

**Le problème.** La base contient 2558 images, mais **aucune photo d'origine** : ce sont 6 copies retouchées de chacune de **434 photos** seulement. Les retouches sont `contrast`, `noise`, `shear` (penchée), `trans` (décalée), `flip` (miroir) et `flip_vert` (à l'envers). Les copies d'une même photo avaient été réparties entre train, valid et test. **346 des 434 photos** avaient des copies dans au moins deux splits. YOLO aurait donc été évalué sur des photos qu'il avait déjà vues à l'entraînement, juste un peu retouchées. C'est comme donner l'examen aux élèves la veille, avec les questions reformulées.

**Comment nous l'avons détecté.**
1. Le nom de chaque fichier contient le type de retouche, par exemple `20200614_130201a_contrast_jpg.rf.<code>.jpg`. En retirant ce suffixe, on retrouve le nom de la photo d'origine.
2. En comptant les splits de chaque photo d'origine, nous avons trouvé 346 photos partagées.
3. Une vérification visuelle a confirmé que ce sont bien les mêmes voitures (figure `results/exploration/apercu_maroc.png`).
4. Les planches de vérification ont révélé un second piège : des **rafales**. L'auteur a souvent pris la même voiture 2 ou 3 fois à 1-5 secondes d'écart (par exemple « 599625 WW » à 13:03:13 puis 13:03:14). Ce sont deux photos d'origine différentes, mais c'est la même voiture.

**Comment nous l'avons corrigé** (`src/preprocessing.py`).
1. Nous regroupons les copies par photo d'origine.
2. Nous regroupons les photos prises à **moins de 15 secondes** d'écart, d'après l'heure contenue dans le nom de fichier. Cela donne 91 groupes. Un groupe peut contenir plusieurs voitures voisines, ce qui n'est pas gênant.
3. Nous découpons **par groupe** (70/15/15, seed 42). Il ne reste aucun groupe partagé entre deux splits.
4. Nous écartons `flip` et `flip_vert`, qui n'existent pas dans la réalité (texte en miroir, voiture à l'envers).
5. En **val et en test**, nous gardons une seule copie par photo, la copie `contrast`, la plus proche de l'original.
6. En **train**, nous gardons jusqu'à 800 copies (`contrast`, `noise`, `shear`), pour ne pas écraser la base Kaggle.

👉 **Le train marocain provient donc d'environ 300 photos d'origine (305), augmentées** en 800 images. Ce n'est pas l'équivalent de 800 photos indépendantes.

**433 photos utilisées sur 434.** La photo `20200614_161537` n'existe dans l'export Roboflow que sous la forme d'**une seule copie, `flip_vert`** (à l'envers), que nous écartons (point 4). Il ne reste aucune copie utilisable de cette photo : elle n'apparaît dans aucun split.

**Ce qui reste.** Une comparaison automatique des plaques test/train qui se ressemblent le plus n'a trouvé que des voitures différentes parmi les 20 paires les plus proches. On ne peut cependant pas exclure qu'une même voiture ait été photographiée de nouveau plusieurs minutes plus tard et se trouve à la fois en train et en test. Il faudrait lire toutes les plaques du train pour le vérifier.

Autres remarques :
- Les images Roboflow ont été **étirées à 640×640** par l'auteur, donc légèrement déformées.
- La base contient aussi quelques plaques **non marocaines** (anglaise, française).
- Le README Roboflow annonce 5202 images, mais l'export n'en contient que 2558.

### 4.2 Base Kaggle : images en double

La base contient 433 fichiers, mais seulement **299 images différentes**. La même image a été annotée 2 à 5 fois sous des noms différents (par exemple `Cars0.png` = `Cars147.png`), avec des boîtes légèrement différentes. Nous l'avons d'abord détecté avec l'empreinte MD5 des **fichiers** : deux fichiers identiques ont la même empreinte. Cette méthode trouvait 302 images différentes : c'est le chiffre utilisé pour le découpage (le commentaire de `src/preprocessing.py`, figé, le garde).

Correction :
- découpage 70/15/15 **par image unique** ;
- en train, tous les exemplaires sont gardés (les boîtes un peu différentes jouent le rôle d'une petite variation des annotations) ;
- en val et en test, un seul exemplaire, pour ne pas compter deux fois la même image.

**Ce que l'audit final a trouvé (25/12/2026, après l'évaluation).** L'empreinte MD5 d'un fichier change dès que l'image est réenregistrée, même si les pixels sont les mêmes. Nous avons donc refait la recherche de deux façons :
1. **MD5 des pixels décodés** (et non du fichier) : deux images aux pixels identiques ont la même empreinte. On passe de 302 à **299 images différentes**.
2. **dHash** (empreinte visuelle de 64 bits : l'image réduite en 9×8 gris, 1 bit par comparaison de deux pixels voisins), en cherchant les paires de splits différents à moins de 4 bits d'écart. Chaque paire trouvée a été vérifiée à l'œil.

Résultat : **3 images du test ont une jumelle en train ou en val** :

| Image du test | Jumelle | Méthode qui l'a trouvée |
|---|---|---|
| `Cars118.png` | `Cars225.png` (train) | mêmes pixels (MD5 des pixels, dHash à 0 bit) |
| `Cars286.png` | `Cars36.png` (val) | mêmes pixels (MD5 des pixels, dHash à 0 bit) |
| `Cars413.png` | `Cars295.png` (train) | même photo réenregistrée (dHash à 2 bits, écart moyen de 2 niveaux de gris) |

Un 3e groupe aux pixels identiques (`Cars238`, `Cars92`, `Cars95`) est entièrement en train : il ne fausse rien. Il n'y a **aucun** doublon entre la validation et le test Hugging Face (0 image commune au pixel près), ni entre splits marocains (0 photo d'origine et 0 rafale partagées).

**Effet mesuré.** Les 4 plaques de ces 3 images étaient toutes détectées. Le modèle YOLO **figé** (aucun nouveau réglage) a été relancé sur les **43 images Kaggle restantes** (`python -m src.evaluation_finale detection-latines-sans-doublons`, fichier `results/detection_test_latines_sans_doublons.json`). Le même calcul sur les 46 images redonne exactement le score officiel, ce qui contrôle la méthode.

| Détection, latines (Kaggle) | Images | Précision | Rappel | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| Score officiel (gardé) | 46 | 0,863 [0,771 ; 1,000] | 0,820 [0,700 ; 0,940] | 0,880 [0,766 ; 0,970] | 0,501 [0,415 ; 0,587] |
| **Sans les 3 doublons** | 43 | 0,850 [0,745 ; 1,000] | 0,804 [0,681 ; 0,954] | **0,863** [0,738 ; 0,967] | 0,480 [0,395 ; 0,580] |

Le mAP@0.5 baisse de 1,8 point, bien moins que la marge (environ ± 11 points) : la fuite gonflait un peu le score latin, sans changer les conclusions. Les scores de lecture (Hugging Face) ne sont pas concernés : ce sont d'autres images.

### 4.3 Base Hugging Face : textes peu fiables

Les images sont des **photos entières** avec la boîte de la plaque, et non des plaques rognées. Les textes contiennent beaucoup d'erreurs : prix, mots de tickets de caisse, plaques sur 2 lignes réduites à leur seule ligne du bas…

Filtre appliqué au test : **ne garder que les textes de 4 à 10 caractères** (lettres et chiffres, après suppression de la ponctuation et des espaces).

| Test Hugging Face | Plaques |
|---|---|
| Total | 902 (882 images) |
| Gardées | **733** |
| Retirées : trop court (< 4 caractères), par ex. « 2.59 », « *** », « SR », « B » | 163 |
| Retirées : trop long (> 10 caractères), par ex. « CASH DISPLAY », « TAX 21:52:0768 » | 6 |

Même après ce filtre, une vérification visuelle montre encore des textes faux (« QTY: 690088 », « THANK YOU », « Eggs », « 510-394.66 » au lieu de « 51G-394.66 »), surtout pour les plaques sur 2 lignes. Les scores de lecture sur ces données sont donc **une borne basse** : une partie des « erreurs » vient du texte de référence lui-même.

**Mesure de l'erreur des textes** : nous avons vérifié à la main 100 plaques du test tirées au hasard (section 7.2), sans voir ce que lit notre système. Résultat : 49 textes justes, **33 faux**, 16 images illisibles ou sans plaque, et 2 non vérifiées. Parmi les 82 plaques lisibles, **40 % des textes Hugging Face sont faux** (IC 95 % : 30 % à 51 %). Exemples : « 7999 » pour « 73G117544 », « $39.59 » pour « 94E119317 », ou une ligne sur deux seulement.

### 4.4 Base fusionnée pour YOLO (`data/yolo_dataset/`, 1 classe `plate`)

Nombre de **fichiers** vus par YOLO et nombre réel d'**images uniques**, c'est-à-dire de photos différentes :

| Split | Kaggle : fichiers | Kaggle : images uniques | Maroc : fichiers | Maroc : photos d'origine | Total fichiers | Plaques |
|---|---|---|---|---|---|---|
| train | 308 | **211** | 800 | **305** | 1108 | 1165 |
| val | 45 | **45** | 63 | **63** | 108 | 113 |
| test | 46 | **46** | 65 | **65** | 111 | 115 |

- En train, un fichier Kaggle peut être un doublon d'un autre (même image annotée plusieurs fois), et un fichier marocain est une copie retouchée d'une photo (`contrast`, `noise` ou `shear`).
- En val et en test, chaque fichier est une image unique.
- Le modèle YOLO actuel a été entraîné avec tous les exemplaires Kaggle en train. **Pour un réentraînement**, le binôme a décidé de ne garder qu'un exemplaire par image unique : il suffit de mettre `KAGGLE_DOUBLONS_EN_TRAIN = False` dans `src/config.py`, ce qui donne 211 fichiers Kaggle en train. La val et le test ne changent pas.
- Au pixel près (section 4.2), le train Kaggle compte 210 images différentes et non 211, et 3 images du test ont une jumelle en train ou en val.

Les noms de fichiers commencent par `kg_` ou `ma_`, ce qui permet de calculer des scores séparés pour les plaques latines et marocaines. `manifest.csv` garde l'origine de chaque image.

### 4.5 Test marocain officiel : 53 plaques (12 exclues)

Pendant le réglage de la segmentation (phase 2b), nous avons d'abord regardé, par erreur, **12 plaques du test marocain** pour ajuster les règles. Ensuite, nous sommes passés au réglage sur la validation uniquement. Ces 12 plaques ont pu influencer les réglages, et les garder fausserait le score final : elles sont **retirées du test marocain officiel**. La liste est dans `data/test_maroc_exclues.txt`.

**Le test marocain officiel compte donc 53 plaques.** Pour la détection, le score officiel déjà publié (section 8.1, sur 65 images) est gardé tel quel, car il a été calculé avant le réglage de la segmentation.

Les textes réels des plaques marocaines sont saisis **à la main par le binôme** avec l'outil `app/annoter.py` (section 7) :
- `data/morocco_val_labels.csv` : 63 plaques de validation, qui servent à régler la lecture marocaine (60 lisibles, 3 « ? ») ;
- `data/morocco_test_labels.csv` : les 53 plaques du test officiel, utilisées **une seule fois**, à la fin du projet.

**État au moment de l'évaluation finale (25/12/2026) : les 53 textes du test marocain ne sont pas annotés.** Il n'y a donc **pas de score de lecture** sur le test marocain. La chaîne figée a lu les 53 plaques une seule fois et ses lectures sont enregistrées (`results/maroc_test_lectures.json`, galerie `results/maroc_test_galerie_sans_score.png`). Si les textes sont saisis plus tard, le score se calcule sur ces lectures enregistrées, sans relancer la chaîne : `python -m src.evaluation_finale maroc-score`.

**Un autre usage du test marocain, à signaler.** Pour comparer la forme des barres « | », des « 1 » et des « أ », nous avons mesuré la largeur et la hauteur des formes fines sur **toutes** les plaques marocaines du test (65 images, `results/exploration/seg_formes_fines.png`). Cette mesure n'a modifié aucun réglage : elle nous a seulement fait abandonner une nouvelle règle et revenir à celle du plan de départ (une barre est plus étroite que 12 % de sa hauteur). Nous gardons donc les 53 plaques, mais le lecteur doit savoir que le test marocain a été regardé une fois de cette façon.

**Depuis cette mise au point, le test marocain est verrouillé** : aucune image ni mesure du test jusqu'à l'évaluation finale unique de la phase 4.

### 4.6 Des tests petits, donc des scores à prendre avec une marge

Les tests sont petits : **46 images Kaggle** (latines) et **65 images marocaines**. Chaque image pèse donc lourd. Une seule plaque ratée de plus fait perdre environ 2 points de rappel sur Kaggle (1/46) et 1,5 point sur le Maroc (1/65).

En pratique, les scores de détection (précision, rappel, mAP) ont une **marge d'incertitude de quelques points**. Pour une proportion de 90 %, l'intervalle de confiance à 95 % d'un sondage de cette taille fait environ ±9 points sur 46 images et ±7 points sur 65 images. Un écart de 2 ou 3 points entre deux modèles, ou entre les plaques latines et marocaines, **n'est donc pas significatif**.

## 5. Installation (local)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac : source .venv/bin/activate)
python -m pip install -r requirements.txt
```

- **Python 3.11** (version utilisée pour tous nos résultats).
- ⚠️ **Toujours `python -m pip` et `python -m streamlit`, jamais `pip` ou `streamlit` seuls.** Sur notre machine, deux Python sont installés : `python` est le 3.11 du projet, mais les commandes `pip` et `streamlit` seules appartiennent à **Python 3.13**. `streamlit run app/app.py` démarre alors sous 3.13 et plante avec `ModuleNotFoundError: No module named 'cv2'` (OpenCV n'y est pas installé), et `pip install` installe dans le mauvais Python. Avec `python -m ...`, c'est toujours le Python 3.11 du projet qui est utilisé. Pour vérifier : `python --version` doit afficher 3.11.
- **Lanceurs Windows** (double-clic, à la racine du projet) : `lancer_dashboard.bat` (dashboard, http://localhost:8502) et `lancer_annotation.bat` (outil d'annotation, http://localhost:8503). Ils utilisent `python -m streamlit`, vérifient qu'OpenCV et Streamlit sont trouvés, puis ouvrent le navigateur dès que le serveur répond.
- `requirements.txt` donne les **versions exactes** utilisées. PyTorch y est en **version CPU**, téléchargée depuis le dépôt CPU de PyTorch (sans CUDA, bien plus légère).
- Les données ne sont pas dans le dépôt, sauf les 3 fichiers `.npz` de la section 3. Les modèles entraînés (`models/`) suffisent pour le dashboard ; les `.npz` servent au notebook et à la vérification du gel.

### 5.1 Avec Docker (dashboard, CPU uniquement)

```bash
docker compose up          # 1re fois : construit l'image (~5 min), puis ouvrir http://localhost:8501
docker compose down        # pour arrêter
```

- Image `python:3.11-slim`, **CPU uniquement** (PyTorch CPU, pas de CUDA), port **8501**.
- L'image contient le code, les modèles entraînés et les résultats. **Les données ne sont pas copiées dans l'image** (1,4 Go). `docker-compose.yml` monte `./data` en lecture seule s'il existe : la page « Erreurs » affiche alors les images. Il monte aussi `./results`, pour que les scores de test finaux apparaissent sans reconstruire l'image.
- Les plaques rognées à annoter ou à vérifier (dont celles du test marocain) sont exclues de l'image (`.dockerignore`).
- Vérifié sur notre machine : le conteneur est déclaré « healthy ». À l'intérieur, il lit les 3 exemples Hugging Face exactement comme sous Windows (`51G37307`, `1F59011`, `51F07973`).
- L'image pèse environ 3,3 Go, surtout à cause de PyTorch (773 Mo) et des bibliothèques de calcul.
- ⚠️ Le port 8501 doit être libre. Si un autre Streamlit tourne déjà sur ce port, arrêtez-le d'abord, ou changez le port dans `docker-compose.yml` (ex. `"8502:8501"`).

## 6. Entraîner, évaluer

```bash
# Phase 1 et 2a
python -m src.preprocessing       # construit data/yolo_dataset (phase 1)
python -m src.detection           # entraîne YOLOv8n sur CPU (33,5 min mesurées, 40 époques)

# Phase 3 : caractères synthétiques + K-NN / SVM (pixels, HOG), environ 1 min
python -m src.entrainer_caracteres              # écrit data/caracteres_synthetiques.npz et models/caracteres_*.joblib
python -m src.entrainer_caracteres AUTRE_DOSSIER   # même chose dans un autre dossier (pour vérifier)

# Évaluation finale UNIQUE (chaîne figée ; chaque étape refuse de tourner deux fois)
python -m src.evaluation_finale figer             # enregistre réglages + empreintes SHA-256
python -m src.evaluation_finale hf                # test Hugging Face (733 plaques + 100 vérifiées)
python -m src.evaluation_finale caracteres        # vrais caractères du test, 3 graines
python -m src.evaluation_finale maroc             # test marocain : lectures enregistrées (+ score si annoté)
python -m src.evaluation_finale maroc-score       # score du test marocain sur les lectures enregistrées
python -m src.evaluation_finale detection-marges  # intervalles de confiance de la détection
python -m src.evaluation_finale bilan             # results/scores_finaux.json (dashboard)
python -m src.evaluation_finale detection-latines-sans-doublons   # audit : Kaggle sans les 3 doublons (section 4.2)
python -m src.evaluation_finale caracteres-ic     # intervalles de Wilson des caractères, enregistrés
```

**Reproductibilité vérifiée** : relancer la phase 3 dans un autre dossier redonne des fichiers **identiques octet par octet** au jeu synthétique et aux 4 modèles figés (graine 42).

**Polices Windows (phase 3).** Les caractères synthétiques sont dessinés avec des **polices de Windows** (`C:/Windows/Fonts` : Bahnschrift, Arial, Tahoma, Dubai…, liste dans `src/features.py`). La phase 3 n'est donc reproductible à l'identique que **sous Windows, avec ces polices**. Sous Linux ou macOS, le code cherche dans `/usr/share/fonts`, où ces polices manquent en général : le jeu synthétique ne serait pas le même (ou la génération échouerait), et le gel refuserait la chaîne. C'est pour cela que `data/caracteres_synthetiques.npz` est publié dans le dépôt : il n'y a pas besoin de le régénérer.

Chaque évaluation du test vérifie d'abord que le code et les modèles sont **exactement** ceux du gel. Elle compare pour cela les empreintes SHA-256 de `src/*.py`, des modèles et des caractères synthétiques. Si un seul fichier a changé, elle refuse de tourner. Elle refuse aussi de tourner si son fichier de résultats existe déjà.

**CPU ou GPU.** Tout tourne sur CPU par défaut. Le GPU est détecté automatiquement (`torch.cuda.is_available()`) et il n'est utilisé que si on l'autorise, grâce à la variable `DEVICE` de `src/config.py` :
```bash
set UTILISER_GPU=1                # Windows (Linux : export UTILISER_GPU=1)
```
Il faut aussi avoir installé la version CUDA de PyTorch.

## 7. Outil d'annotation et dashboard

### 7.1 Saisir les textes des plaques marocaines (`app/annoter.py`)

```bash
python -m streamlit run app/annoter.py --server.port 8503   # depuis projet_CV, puis http://localhost:8503
# ou double-clic sur lancer_annotation.bat
```

Dans la barre latérale :
- choisir le fichier (validation ou test) et la plage de plaques à annoter. Par exemple, pour les 83 plaques : Chouaib prend 1-30 en validation et 1-12 en test, Salah-Eddine prend 13-53 en test ;
- choisir le mode « Annotation » ou « Relecture ».

Fonctionnement :
- **une plaque à la fois**, agrandie 3 fois ;
- des boutons pour les lettres arabes, `|` (barre), `WW` (plaque provisoire), `/` (2 lignes), « Autre lettre » (écrit `X` et ajoute la plaque à `data/lettres_inconnues.txt`) et « Illisible » (`?`) ;
- **sauvegarde automatique** à chaque « Suivant » ou « Précédent ». Le fichier est relu juste avant chaque écriture, pour ne pas écraser le travail de l'autre ;
- un compteur « X / N plaques annotées » ;
- des **avertissements** si le texte ne suit pas la convention (ex. « 1 à 6 chiffres puis WW ») ;
- le mode **Relecture** affiche chaque image avec le texte saisi et un bouton « Corriger ».

**Convention de saisie :**

| Cas | Exemple | Remarque |
|---|---|---|
| Plaque marocaine | `12345\|B\|6` | numéro \| lettre \| région |
| Lettres arabes | أ = `A`, ب = `B`, د = `D`, هـ = `H`, و = `W`, ط = `T` | autre lettre = `X` (code à décider) |
| Plaque provisoire (véhicule neuf) | `609008WW` | 1 à 6 chiffres + `WW`, **sans barres** |
| Plaque étrangère | `AL652AE` | texte tel quel, sans barres |
| 2 lignes | `B\|6/12345` | ligne du haut `/` ligne du bas |
| Caractère illisible | `12?45\|B\|6` | |
| Plaque illisible | `?` | exclue du score, comptée à part |

**Le W** : un `W` **entre deux barres** est la lettre arabe و ; un `W` **sans barres** (plaque WW, plaque étrangère) est la lettre latine W. Ce sont deux classes distinctes du classifieur (`ar_W` et `W`).

Pour l'affichage, les codes sont retraduits en lettres arabes : `12345|B|6` → « 12345 | ب | 6 » ; `609008WW` → « 609008 WW ».

### 7.2 Vérifier 100 textes du test Hugging Face (`app/verifier_hf.py`)

Les textes Hugging Face contiennent beaucoup d'erreurs (sections 4.3 et 8.5). Avant l'évaluation finale, nous en vérifions donc **100 à la main**. Ce sont 100 plaques tirées au hasard (graine 42) parmi les 733 plaques gardées du test.

```bash
python -m streamlit run app/verifier_hf.py    # depuis le dossier projet_CV
```

- L'outil montre **seulement** l'image (vraie boîte + 8 % de marge) et le texte Hugging Face, avec 3 boutons : « Juste », « Faux » (en tapant le bon texte) et « Illisible / pas une plaque ».
- **Il ne montre jamais ce que lit notre système**, et il ne l'appelle même pas. La vérification n'est donc pas influencée par nos prédictions.
- Les verdicts sont enregistrés dans `data/hf_test_verification.csv`.

L'évaluation finale donnera **2 scores** : sur le test complet (733 plaques), et sur les 100 plaques vérifiées, avec le texte corrigé et sans les plaques illisibles, comptées à part.

### 7.3 Dashboard

```bash
python -m streamlit run app/app.py --server.port 8502   # depuis projet_CV, puis http://localhost:8502
# ou double-clic sur lancer_dashboard.bat
```
Avec Docker : `docker compose up` (section 5.1).

Trois pages, et les noms du binôme, le module, la professeure et l'année dans la barre latérale :
- **Démo** : on choisit un exemple ou on envoie une photo. Toutes les étapes sont affichées :
  - image d'origine → image 320 × 320 avec la boîte YOLO → boîte remise sur l'image d'origine ;
  - plaque rognée, avec l'angle de redressement s'il y en a un ;
  - gris + CLAHE → Otsu → ouverture → fermeture → taches du bord effacées ;
  - contours (gardés en vert, écartés en rouge, avec la raison) ;
  - caractères 20 × 20 avec leur lecture ;
  - texte final, type de plaque et temps de calcul.

  Les exemples viennent de la validation Hugging Face et des splits **train** et **validation** marocains, jamais du test (`app/exemples/SOURCES.txt`).
- **Résultats** : le tableau des résultats finaux avec leurs marges, puis le détail. On y trouve la détection (test officiel) et les caractères (test HF, moyenne ± écart-type sur 3 graines). Viennent ensuite le tour d'amélioration de la segmentation, la plaque complète (latines et marocaines) et le temps.
- **Erreurs** : la cause de chaque échec (validation, test et plaques vérifiées), la galerie d'erreurs du test et un explorateur d'exemples par cause (test ou validation). Pour les plaques marocaines : les causes sur la validation et la galerie du test, sans score.

Les scores de test sont lus dans `results/scores_finaux.json`, écrit après les évaluations uniques (`python -m src.evaluation_finale bilan`).

**Vérifié le 25/12/2026** : les 3 pages tournent sans erreur sous Windows (`python -m streamlit run`) et dans Docker (`docker compose up`, conteneur « healthy »). Dans le conteneur, l'empreinte de la chaîne figée est identique.

**Limite** : les plaques marocaines restent souvent mal lues (ex. « NSSSANVR », type « Latine », pour une plaque normale du train). Un bandeau le signale dans la démo.

## 8. Résultats, limites, perspectives

### 8.1 Détection (YOLOv8n, CPU, imgsz 320, 40 époques)

L'entraînement a duré **33,5 minutes** sur CPU. Le meilleur modèle (`best.pt`) est celui de l'époque 38. Les courbes sont dans `results/yolo_courbes_entrainement.png`.

**Augmentation de données pendant l'entraînement** (réglages par défaut d'Ultralytics, que nous n'avons pas changés ; liste complète dans `models/yolo_runs/plaques_yolov8n/args.yaml`). À chaque époque, YOLO voit des versions modifiées des images du train :
- **mosaïque** (`mosaic` 1,0) : 4 images collées en une, ce qui donne des plaques plus petites et des contextes variés. Elle est coupée pour les 10 dernières époques (`close_mosaic` 10), pour finir sur des images normales ;
- **couleurs** (espace HSV) : teinte ± 1,5 %, saturation ± 70 %, luminosité ± 40 % ;
- **géométrie** : décalage ± 10 % (`translate`), zoom de 50 % à 150 % (`scale`), **miroir gauche-droite** une fois sur deux (`fliplr` 0,5) ; pas de rotation, de cisaillement, de perspective ni de retournement haut-bas.

Le miroir gauche-droite inverse le texte des plaques, mais ce n'est pas gênant ici : YOLO ne cherche que **la forme de la plaque**, pas son texte. Ces modifications s'ajoutent aux copies `contrast`, `noise` et `shear` déjà présentes dans le train marocain (section 4.1).

Évaluation **unique** de `best.pt` sur le test :

| Jeu de test | Images | Précision | Rappel | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| Global | 111 | 0,935 | 0,904 | 0,934 | 0,559 |
| Latines (Kaggle) | 46 | 0,863 | 0,820 | 0,880 | 0,501 |
| Marocaines | 65 | 0,984 | 0,966 | 0,972 | 0,608 |

**Audit final** : 3 images Kaggle du test ont une jumelle en train ou en val (section 4.2). Sans elles (43 images, modèle figé relancé), le score latin devient mAP@0.5 = **0,863** [0,738 ; 0,967] et rappel 0,804. Les scores officiels ci-dessus sont gardés tels quels.

Les tests sont petits, donc il faut garder la marge de ±7 à 9 points de la section 4.5 en tête. L'écart entre plaques latines et marocaines s'explique surtout par la **taille des plaques**. Les photos Kaggle montrent souvent des voitures lointaines, alors que les photos marocaines sont prises de près.

**Temps d'inférence de YOLO sur CPU** : 17,3 ms par image en moyenne (médiane 17,6 ms, maximum 22,3 ms), pour 111 images, sans compter la première, qui sert au chargement.

**Temps réel et vidéo.** La chaîne complète (détection, segmentation, classification, reconstruction) prend **45 ms par image** en moyenne sur notre processeur (médiane 44 ms, 95 % des images sous 64 ms, test Hugging Face, CPU seul), soit environ **22 images par seconde**. YOLO seul tourne à environ 58 images par seconde (17 ms).
- **Vidéo** : à 25 images/s, la chaîne suit presque le rythme d'une caméra sur CPU. En pratique, il suffit d'analyser 1 image sur 2 ou 3 : une plaque reste visible plusieurs secondes. Le projet travaille **image par image** : il n'y a ni suivi des plaques d'une image à l'autre, ni vote entre images. Un vote sur plusieurs images de la même plaque corrigerait une partie des erreurs de lecture (perspective).
- **Plusieurs plaques par image** : oui. YOLO renvoie toutes les boîtes de confiance ≥ 0,25, et la chaîne lit chacune d'elles (par exemple 2 plaques sur l'image de test `Cars413`). Le dashboard propose alors de choisir la plaque à détailler. Le temps de 45 ms est mesuré sur des images qui ont presque toutes une seule plaque : il augmente d'environ le coût d'une lecture (segmentation et classification) par plaque en plus.

**Plaques ratées** (confiance ≥ 0,25 et IoU ≥ 0,5) : 8 sur 115.

| Largeur de la plaque | Plaques | Ratées | Rappel |
|---|---|---|---|
| < 30 px | 5 | 3 | 40 % |
| 30-60 px | 16 | 4 | 75 % |
| 60-100 px | 21 | 0 | 100 % |
| ≥ 100 px | 73 | 1 | 99 % |

- Les **7 plaques Kaggle ratées font toutes entre 20 et 42 px** de large.
- **4 d'entre elles sont bien vues, mais avec une confiance trop basse** (0,01 à 0,16).
- **2 ont une boîte légèrement décalée** (IoU de 0,33 et 0,36 pour une confiance d'environ 0,7). Sur une plaque de 9 px de haut, quelques pixels de décalage suffisent à faire tomber l'IoU sous 0,5.
- **1 seule n'est pas vue du tout** (une plaque de 26×13 px sur un kart).
- La seule plaque marocaine « ratée » a une **annotation douteuse** : la boîte de référence (391×294 px) ne contient aucune plaque visible.

**Fausses détections** (13, dont 12 sur Kaggle), classées à l'œil :
- environ 5 sont de **vraies plaques non annotées** dans la base (par exemple « VHA 634 » et « VHA 800 » sur la même image) ;
- environ 5 sont des **boîtes décalées** sur une plaque déjà comptée ;
- environ 3 sont de vraies erreurs (le logo « Google », une calandre).

La précision réelle est donc probablement un peu meilleure que celle mesurée.

Figures : `results/detection_plaques_ratees.png` et `results/detection_fausses_detections.png`.

**Score « corrigé »**, donné à titre indicatif uniquement. Les scores **officiels** restent ceux du tableau ci-dessus. Ce score est calculé sur une copie du test (`data/yolo_dataset_test_corrige/`), avec les corrections suivantes, vérifiées à l'œil :
- `ma_20200614_130954_contrast.jpg` : boîte retirée, car aucune plaque n'est visible dedans ;
- `kg_Cars223.png` : 2 plaques réelles non annotées ajoutées (« VHA 634 » et « VHA 800 ») ;
- `ma_20200614_131003_contrast.jpg` : 1 plaque réelle non annotée ajoutée (« 23732 … 73 »).

| Jeu (corrigé) | Précision | Rappel | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Global | 0,962 | 0,915 | 0,958 | 0,576 |
| Latines | 0,905 | 0,827 | 0,900 | 0,517 |
| Marocaines | 1,000 | 0,982 | 1,000 | 0,625 |

### 8.2 Plaques trop petites : une limite à ne compter qu'une fois

Les plaques de **moins d'environ 30 px de large** sont **illisibles même quand YOLO les détecte**. Une plaque de 25 px avec 7 caractères donne des caractères de 2 à 3 px de large, une information qui n'existe tout simplement pas dans l'image.

Mesure sur le test Hugging Face, avec les vraies boîtes : **0 plaque sur 15** de moins de 30 px est correctement segmentée. Ces plaques expliquent une partie des échecs de détection (rappel de 40 % sous 30 px, section 8.1) **et** des échecs de lecture. Dans l'analyse des erreurs, elles sont rangées une seule fois, dans la catégorie « plaque trop petite », pour ne pas compter deux fois la même limite.

### 8.3 Segmentation des caractères (phase 2b)

Méthode (`src/segmentation.py`) :
1. Rognage dans l'original avec une **marge de 8 %** de chaque côté.
2. Plaque ramenée à 80 px de haut.
3. CLAHE (contraste renforcé zone par zone), puis Otsu avec un seuil calculé **sur le centre** de la plaque.
4. Les deux sens sont essayés (texte foncé ou clair) : on garde celui qui donne le plus de caractères plausibles.
5. Ouverture et fermeture 2×2, puis effacement des taches qui touchent le bord.
6. Découpage en 2 lignes si la plaque est presque carrée.
7. `findContours`.
8. Fusion des morceaux **empilés** (lettre arabe et son point, chiffre cassé), et coupe des boîtes trop larges (deux caractères collés).
9. Filtres : hauteur entre 35 et 90 % de la ligne (25 % pour les formes larges comme les lettres arabes), forme, bande bleue européenne, barres très fines.
10. Tri par ligne, puis de gauche à droite.
11. Chaque caractère est mis en 20×20.

**Choix ajoutés au plan initial (validés par le binôme), et leur raison :**

| Choix | Pourquoi |
|---|---|
| **CLAHE** (contraste renforcé zone par zone) avant Otsu | Sur les plaques sombres ou à l'ombre, caractères et fond ont des gris presque identiques. CLAHE les écarte zone par zone, comme régler la luminosité séparément sur chaque morceau de la photo. |
| **Seuil d'Otsu calculé sur le centre** de la plaque | Avec la marge de 8 %, l'image contient aussi de la carrosserie. Un Otsu sur toute l'image séparait « plaque claire / carrosserie sombre » au lieu de « caractères / fond » : 0 caractère trouvé sur 12 plaques marocaines au premier essai. |
| **Les deux sens essayés** (texte foncé ou clair) | Deviner la couleur du fond se trompait quand la boîte contenait beaucoup de carrosserie (plaque penchée). On garde le sens qui donne le plus de caractères plausibles, de hauteurs régulières. |
| **Seuil de 25 %** (au lieu de 35 %) pour les formes larges | Les lettres arabes (ب, د, و…) sont plus courtes que les chiffres. Avec 35 %, elles étaient rejetées comme « trop petites ». |
| **Hauteur de référence estimée à partir des caractères** | Sur une plaque très penchée, la boîte est bien plus haute que la plaque. Tous les caractères paraissaient alors « trop petits ». |
| **Coupe des boîtes trop larges** (seulement si le « pont » est mince) | Deux caractères qui se touchent (flou, saleté) forment une seule tache. On la coupe là où il y a le moins de blanc. Le « pont mince » évite de couper un « W » en deux « V ». |
| **Fusion seulement des morceaux empilés** | Le point d'un ب est sous la lettre, et doit être fusionné avec elle. Un point décimal posé à côté d'un chiffre ne doit pas l'être. |

Essais abandonnés, car ils faisaient pire sur la validation :
- retirer les longs traits du cadre : les bords du cadre devenaient de faux « 1 » (score de 14 % au lieu de 71 %) ;
- reconnaître les barres `|` d'après leur taux de remplissage : les barres sont souvent penchées, donc la mesure ne les distingue pas des « 1 ».

Les réglages ont été choisis sur la **validation** (Hugging Face `validation`, Kaggle val, Maroc val). Le test n'a servi qu'une fois. Une segmentation est comptée **correcte** si elle trouve **autant de caractères que le vrai texte**.

Test Hugging Face (733 plaques, textes filtrés) :

| Source des boîtes | Plaques | Détectées | Correctes / toutes | Correctes / détectées | Format vietnamien, 1 ligne | 1 ligne | 2 lignes |
|---|---|---|---|---|---|---|---|
| Vraies boîtes (segmentation seule) | 733 | – | 42,6 % | 42,6 % | 71,1 % (207/291) | 55,9 % | 17,1 % |
| Boîtes YOLO (détection + segmentation) | 733 | 91,7 % | 38,6 % | 42,1 % | 68,9 % (197/286) | 56,3 % | 14,8 % |

**Remesure lors de l'évaluation finale unique** (chaîne figée, avec le tour d'amélioration A1 + A2 + C, boîtes YOLO, 733 plaques). Ces chiffres sont tirés des lignes de `results/pipeline_hf_test.csv`, sans nouvelle exécution. Une segmentation est comptée correcte si la plaque est détectée **et** si le bon nombre de caractères est trouvé.

| Plaques du test HF | Segmentation correcte |
|---|---|
| Toutes | 312/733 = 42,6 % (contre 38,6 % avant le tour d'amélioration) |
| Détectées | 312/672 = 46,4 % (contre 42,1 %) |
| Vietnamiennes, 1 ligne, détectées | 212/286 = 74,1 % (contre 197/286 = 68,9 %) |
| 1 ligne | 267/481 = 55,5 % |
| 2 lignes | 45/252 = 17,9 % |

Le tour d'amélioration, réglé sur la validation, se confirme donc sur le test : **+4 points de segmentations correctes**.

**Deux chiffres à retenir pour Hugging Face (segmentation seule, vraies boîtes, avant le tour d'amélioration) :**
- **42,6 %** de segmentations correctes sur **toutes** les plaques du test (733) ;
- **71,1 %** sur les plaques **fiables à une ligne** (format vietnamien, 291 plaques).

Pourquoi un tel écart ? Les textes Hugging Face sont **souvent faux sur les plaques à 2 lignes** : la plaque de moto « 59-B1 338.72 » est par exemple notée « 399.81 » (section 4.3). Une partie des « échecs » vient donc du texte de référence, pas de notre segmentation. Le chiffre de 71,1 % est le plus représentatif de la qualité réelle sur une plaque lisible.

Ce qu'il faut retenir :
- **La détection fait perdre peu** : 91,7 % des plaques Hugging Face sont détectées, alors que ce sont surtout des plaques vietnamiennes, jamais vues à l'entraînement. Le taux de segmentation correcte est presque le même avec les deux sources de boîtes (42,6 % et 42,1 %).
- **L'essentiel des erreurs vient donc de la segmentation.**
- **La segmentation est sensible à la boîte** : avec la vraie boîte ou celle de YOLO, on trouve le même nombre de caractères pour seulement 59,8 % des plaques (402/672).
- **Les plaques sur 2 lignes** sont rarement justes (17 %), mais une grande partie de leurs textes Hugging Face sont faux (section 4.3). Le chiffre le plus fiable est celui des plaques au format vietnamien sur une ligne : **71 %**.
- Sur Kaggle et le Maroc, il n'y a pas encore de texte de référence. En comparant les deux sources de boîtes, on trouve le même nombre de caractères pour 55,8 % des plaques Kaggle (24/43) et 48,4 % des plaques marocaines (31/64).

**Plaques marocaines : la segmentation est faible pour l'instant.** Sur 12 plaques du test vérifiées à l'œil (`results/segmentation_test_marocaines.png`), aucune n'est entièrement bien découpée. Le numéro de région, à droite, est souvent perdu, ainsi que la lettre arabe, et les images sombres échouent complètement. Les barres séparatrices `|` restent difficiles à distinguer du « 1 » et de l'alef « أ ». Le score chiffré sera calculé avec `data/morocco_test_labels.csv`.

Figures : `results/segmentation_test_latines.png` et `results/segmentation_test_marocaines.png`.

#### Tour d'amélioration de la segmentation (réglé sur la validation seulement)

*(Les deux premières lignes du tableau de test ci-dessus ont été mesurées AVANT ce tour d'amélioration. La remesure de l'évaluation finale est juste en dessous de ce tableau.)*

**1. Analyse des 739 échecs de segmentation de la validation** (chaîne complète, boîtes YOLO). Les types ont été classés automatiquement, puis contrôlés à l'œil sur des planches de 12 plaques par type (`results/segmentation_echecs_validation.csv`).

| Type d'échec | Plaques | Part |
|---|---|---|
| Plaque « 2 lignes » : lignes séparées, autre erreur | 288 | 39,0 % |
| Morceau en trop, de taille normale | 99 | 13,4 % |
| Caractère manquant | 84 | 11,4 % |
| Plaque « 2 lignes » : lignes non séparées | 68 | 9,2 % |
| Caractère écarté car « trop grand » | 54 | 7,3 % |
| Texte Hugging Face sans aucun chiffre (« TOTAL », « ITEM »…) | 51 | 6,9 % |
| Caractères collés (boîte trop large) | 25 | 3,4 % |
| Beaucoup de morceaux en trop (mots, logo) | 20 | 2,7 % |
| Caractère coupé en 2 | 18 | 2,4 % |
| Morceau en trop au bord (cadre, vis) | 15 | 2,0 % |
| Petit morceau en trop au milieu (tiret, point) | 14 | 1,9 % |
| Autres | 3 | 0,4 % |

Ce qu'a montré le contrôle à l'œil :
- **« 2 lignes »** : environ 2 plaques sur 3 sont bien segmentées, mais le texte Hugging Face est faux (8 sur 12 vérifiées, section 8.5). Les autres sont surtout des **plaques d'une ligne vues en biais**, que l'on croit sur 2 lignes.
- **Caractères manquants ou « trop grands »** (138 plaques) : le caractère touche le cadre de la plaque. Quand un seul caractère manque, c'est le 1er dans 44 cas sur 86.
- **Morceaux en trop** : sur 110 plaques avec exactement un morceau en trop, 51 ont un **caractère cassé en 2** (deux moitiés qui se chevauchent ou se touchent).

**2. Trois solutions, mesurées une par une** (validation Hugging Face, 1467 plaques ; une solution qui fait baisser le score n'est pas gardée) :

| Solution | Plaques exactes | Vietnamiennes 1 ligne | CER | Gardée ? |
|---|---|---|---|---|
| Base (avant ce tour) | 19,4 % | 44,7 % | 0,516 | |
| A1 redresser par **rotation** (image agrandie) | 15,6 % | 35,8 % | 0,544 | non |
| A1 rotation sans agrandir l'image | 16,6 % | 38,6 % | 0,525 | non |
| A1 rotation, seulement si le score de segmentation monte | 17,0 % | 39,0 % | 0,525 | non |
| **A1 redresser par cisaillement** | **19,7 %** | **45,1 %** | **0,513** | **oui** |
| **A2 2 lignes seulement s'il y a une vraie bande vide** | 19,4 % | 44,7 % | 0,515 | **oui** (CER un peu meilleur) |
| B récupérer les caractères collés au cadre | 18,6 % | 42,8 % | 0,521 | non |
| B, 2e essai (refuser les morceaux au bord de l'image ou loin des voisins) | 19,4 % | 44,6 % | 0,517 | non |
| **C fusionner les morceaux d'un caractère cassé** | **19,6 %** | **45,1 %** | **0,513** | **oui** |
| **A1 (cisaillement) + A2 + C : version retenue** | **19,8 %** | **45,4 %** | **0,505** | |

- **A1, redresser.** On trace une droite sous les caractères. Si elle penche d'au moins 4°, on redresse la plaque et on segmente à nouveau.
  - **Pourquoi le cisaillement convient mieux que la rotation : c'est un effet de perspective.** Sur nos photos, la plaque est rarement *tournée* (appareil penché). Le plus souvent, elle est vue **de côté** : un bout de la plaque est plus près de l'objectif que l'autre. La ligne du bas des caractères descend alors en biais, **mais les traits verticaux des caractères restent verticaux**. C'est comme regarder une étagère de livres de biais : la ligne des livres descend, mais chaque livre reste debout.
  - Une **rotation** remet la ligne à plat mais **penche tous les traits verticaux**, comme de l'italique. Un « 1 » penché ressemble à un « / », un « 0 » penché à un « O » déformé. Résultat : les caractères mal lus passaient de 315 à 382, et le score de 19,4 % à 15,6 %.
  - Le **cisaillement** décale chaque colonne de pixels vers le haut ou vers le bas, **sans la pencher**. La ligne du bas redevient horizontale et les traits verticaux restent verticaux : c'est exactement l'inverse de l'effet de perspective. Résultat : 19,7 %.
- **A2, vraie bande vide.** On ne coupe en 2 lignes que si la rangée de coupe a moins de 5 % de blanc.
- **B, abandonnée.** Elle récupérait surtout le **bord vertical du cadre** comme un faux « 1 ». Elle n'a rendu juste aucune plaque, même après un 2e essai. C'est la même difficulté qu'avec le retrait du cadre en phase 2b.
- **C, fusion des morceaux cassés.** Deux morceaux voisins sont réunis s'ils se chevauchent horizontalement, s'ils sont assez hauts, et si la boîte réunie a la largeur d'un seul caractère. Une barre « | » n'est jamais fusionnée.

**⚠️ Le gain est faible : +6 plaques sur 1467** (291 justes au lieu de 285, soit +0,4 point), et un CER de 0,505 au lieu de 0,516. C'est de l'ordre du bruit de mesure, et il fallait le confirmer sur le test. **C'est fait** : sur le test HF, les segmentations correctes passent de 38,6 % à 42,6 % (section 8.3, remesure). Pourquoi un gain si faible sur la validation ?
- Une grande partie des « échecs » vient de **textes Hugging Face faux** (environ 2 échecs « 2 lignes » sur 3). Une meilleure segmentation ne peut pas les rendre justes.
- Une plaque mieux segmentée peut encore avoir **un caractère mal lu** : il faut que les 7 à 9 caractères soient tous justes.
- La solution qui visait le 2e type d'échec le plus fréquent (B, caractères collés au cadre) n'a pas marché.

**Contrôle sur les plaques marocaines du TRAIN** (800 images, vraies boîtes ; ni la validation ni le test marocains, non annotés ou verrouillés) :
- **C** modifie 60 plaques sur 800, toujours en réduisant le nombre de morceaux. Une 1re version de C **collait une barre « | » au chiffre voisin**, et la barre disparaissait. Nous avons donc ajouté la règle « une barre n'est jamais fusionnée ». Après correction, **aucune barre n'est perdue**. Les points des lettres arabes ne sont pas concernés, car ils sont trop petits pour être fusionnés par C. À l'œil, une partie des fusions recolle bien des chiffres cassés ; d'autres, sur des plaques très bruitées, sont douteuses (`results/segmentation_maroc_train_fusion_casses_0.png`).
- **A1** (cisaillement) modifie 80 plaques : 7 barres perdues, 9 gagnées. **A2** n'en modifie que 3.
- **Aucun exemple « WW » n'est connu dans le train** : la coupe des « WW » collés a ensuite été vérifiée sur la validation marocaine (S2, section 8.5 bis).
- L'effet réel sur la lecture des plaques marocaines a été mesuré ensuite sur la validation marocaine annotée (section 8.5 bis).

Chiffres : `results/segmentation_amelioration_val.json`, `results/segmentation_echecs_validation.json`.

### 8.4 Classification des caractères (phase 3)

**Données d'entraînement : des caractères synthétiques** (`src/features.py`), car il n'existe pas de base de caractères de plaques déjà découpés et étiquetés.
- **43 classes** : 0-9, A-Z, les 6 lettres arabes codées (أ ب د هـ و ط) et la barre « | ». La lettre latine **W** et la lettre arabe **و** (code « W » dans nos annotations) sont deux classes distinctes (`W` et `ar_W`).
- **150 images par classe**, soit 6450 au total.
- Chaque caractère est écrit avec une police proche de celles des plaques : 14 polices pour les caractères latins, dont Bahnschrift (style DIN), et 10 polices contenant l'arabe. La barre « | » est un rectangle fin.
- **Version 2** : pour le « 1 » et le « 4 », un tiers des images (50 sur 150) sont **dessinées à la main** : un « 1 » sans pied, avec ou sans petit crochet, et un « 4 » à sommet ouvert. Ce sont les formes des vraies plaques, absentes de nos polices (`results/caracteres_variantes_1_4.png`).
- Puis chaque caractère est « abîmé » pour ressembler à une photo : étirement horizontal, rotation de ±10°, perte de résolution, flou, bruit, épaisseur du trait, décalage.
- Enfin, il passe par **la même fonction 20×20** que les caractères découpés sur les plaques.

**Découpage** : 80 % pour l'entraînement (5160) et 20 % pour le test synthétique (1290), avec autant de chaque classe. Les réglages (k pour K-NN, C pour SVM) sont choisis par **validation croisée à 3 plis sur le train seulement**.

**Les deux descripteurs comparés** (`src/features.py`) :
- **Pixels bruts** : les 20 × 20 = 400 pixels du caractère, mis bout à bout. Simple, mais un décalage d'un pixel ou un trait plus épais change beaucoup de valeurs.
- **HOG** (histogramme des gradients orientés) : on découpe le caractère en petites cases de 5 × 5 pixels. Dans chaque case, on regarde **dans quelle direction vont les bords** (le changement de gris le plus fort) et on en fait un histogramme à 9 directions. Un « 1 » a surtout des bords verticaux, un « 0 » des bords dans toutes les directions. HOG décrit donc la lettre par ses **traits** plutôt que par ses points d'encre : un léger décalage ou un trait plus épais change peu la description.
- **Réglages HOG** : 9 orientations, cases de 5 × 5 pixels, blocs de 2 × 2 cases normalisés ensemble (`L2-Hys`), soit **324 valeurs** par caractère (bibliothèque `scikit-image`).

**Vrais caractères (bonus)** : on découpe de vraies plaques Hugging Face au texte fiable (format vietnamien, 1 ligne). On ne garde une plaque que si la segmentation trouve exactement le bon nombre de caractères : on peut alors donner à chaque morceau son étiquette d'après le texte. Ce sont des caractères latins uniquement.
- **Validation** : 3267 caractères de 407 plaques. Ils servent à **choisir** (le modèle, la part de dessins).
- **Test** : 1658 caractères de 207 plaques, découpés **à la toute fin** et évalués **une seule fois** (versions 1 et 2 dans le même passage).

#### Résultats (version 2, la version retenue)

**Moyenne ± écart-type sur 3 graines** (42, 1, 2). La graine change les caractères synthétiques tirés, le découpage train/test synthétique et les plis de validation croisée. Un seul chiffre ne suffit pas : d'une graine à l'autre, le score sur de vrais caractères bouge de plusieurs points.

| Modèle | Descripteur | Test synthétique | Vrais car. validation (toutes classes) | Vrais car. validation (classes latines) |
|---|---|---|---|---|
| K-NN | pixels bruts | 0,927 ± 0,002 | 0,740 ± 0,033 | 0,745 ± 0,037 |
| K-NN | HOG | 0,938 ± 0,004 | 0,764 ± 0,005 | 0,793 ± 0,004 |
| SVM (RBF) | pixels bruts | **0,966 ± 0,002** | 0,820 ± 0,005 | 0,834 ± 0,004 |
| SVM (RBF) | HOG | 0,963 ± < 0,001 | **0,856 ± 0,016** | **0,900 ± 0,003** |

**Vrais caractères du TEST Hugging Face, moyenne ± écart-type sur les mêmes 3 graines** (évaluation finale unique, 1658 caractères de 207 plaques, `results/caracteres_test_3_graines.json`) :

| Modèle | Descripteur | Test synthétique | Vrais car. TEST (toutes classes) | Vrais car. TEST (classes latines) |
|---|---|---|---|---|
| K-NN | pixels bruts | 0,927 ± 0,002 | 0,755 ± 0,034 | 0,759 ± 0,039 |
| K-NN | HOG | 0,938 ± 0,004 | 0,778 ± 0,005 | 0,810 ± 0,008 |
| SVM (RBF) | pixels bruts | **0,966 ± 0,002** | 0,826 ± 0,009 | 0,840 ± 0,006 |
| SVM (RBF) | HOG | 0,963 ± 0,001 | **0,860 ± 0,011** | **0,903 ± 0,003** |

- Le classement est le même que sur la validation, et le SVM + HOG reste le meilleur sur de vrais caractères. Ses scores de test (0,860 et 0,903) sont proches de ceux de la validation (0,856 et 0,900) : le choix du modèle n'est pas sur-ajusté.
- Avec la graine 42, on retrouve exactement le score de la phase 3 (0,8715) : la procédure est reproductible. Les deux autres graines donnent 0,860 et 0,849.
- Marge d'échantillonnage : **intervalle de Wilson à 95 %**, calculé sur la moyenne des 3 graines et les 1658 caractères (`results/caracteres_test_IC95.json`, obtenu par `python -m src.evaluation_finale caracteres-ic`). Pour le SVM + HOG : [0,843 ; 0,876] toutes classes, [0,888 ; 0,916] classes latines. C'est environ ± 1,7 point, du même ordre que l'écart entre graines. Les caractères d'une même plaque ne sont pas indépendants, donc la vraie marge est un peu plus grande.

Détail avec la graine officielle (42), celle des modèles enregistrés :

| Modèle | Descripteur | Réglage choisi | Précision CV (train) | Test synthétique | Vrais car. validation | **Vrais car. TEST** |
|---|---|---|---|---|---|---|
| K-NN | pixels bruts | k = 1 | 0,919 | 0,925 | 0,761 | 0,769 |
| K-NN | HOG | k = 7, pondéré | 0,931 | 0,940 | 0,769 | 0,777 |
| SVM (RBF) | pixels bruts | C = 10 | 0,959 | **0,968** | 0,825 | 0,834 |
| SVM (RBF) | HOG | C = 10 | 0,950 | 0,963 | **0,873** | **0,872** |

- **Sur le synthétique**, les 4 modèles dépassent 92 %, et le SVM est meilleur que le K-NN.
- **Sur de vrais caractères**, on perd 9 à 16 points : c'est le **fossé entre synthétique et réel**. Le **SVM + HOG est le plus robuste**. HOG décrit la direction des traits plutôt que les pixels exacts, et supporte donc mieux un trait un peu décalé ou épaissi.
- **Modèle retenu : SVM + HOG**, choisi sur la **validation**. Son score sur le test (0,872) est le même que sur la validation (0,873) : le choix n'a pas été « sur-ajusté ».

#### Avant / après l'ajout des « 1 » et « 4 » dessinés (évaluation unique sur le TEST)

| Modèle | Toutes classes v1 → **v2** | Classes latines seules v1 → **v2** | « 1 » bien lus v1 → v2 | « 4 » bien lus v1 → v2 |
|---|---|---|---|---|
| K-NN pixels | 0,738 → 0,769 | 0,738 → 0,769 * | 47 % → 71 % | 48 % → 74 % |
| K-NN HOG | 0,749 → 0,777 | 0,775 → 0,819 | 29 % → 43 % | 24 % → 28 % |
| SVM pixels | 0,800 → 0,834 | 0,811 → 0,843 | 56 % → 72 % | 73 % → 75 % |
| **SVM HOG** | **0,841 → 0,872** | **0,882 → 0,904** | **51 % → 73 %** | **71 % → 75 %** |

\* Avec k = 1, le K-NN n'a qu'un seul voisin : interdire certaines classes ne change rien.

Ces chiffres « avant / après » sont ceux de la graine 42 seulement (voir « Prudence » ci-dessous).

**Comment la part de dessins a été choisie** (validation seulement, critère fixé à l'avance : précision « toutes classes » du SVM + HOG, le cas le plus dur car il autorise ensemble « 1 » et « أ ») :

| Part de dessins | 0 (v1) | 20 % | **1/3** | 50 % |
|---|---|---|---|---|
| Validation, toutes classes | 0,837 | 0,826 | **0,873** | 0,857 |
| Validation, classes latines | 0,879 | 0,886 | **0,902** | 0,894 |

**Prudence.** Nous avons refait l'expérience avec 2 autres graines de génération (validation seulement). Le score bouge alors de **0,817 à 0,866 sans rien changer d'autre**. En moyenne sur 3 graines, le gain des dessins n'est que de **+0,7 point** (toutes classes) et **+1,2 point** (classes latines). Le gain de +3,1 points mesuré sur le test avec la graine officielle est donc réel pour ce modèle, mais une bonne partie dépend du tirage des caractères synthétiques. Le seul effet net et stable : **le « 1 » est beaucoup mieux reconnu** (51 % → 73 % sur le test).

**Classes les plus confondues** (SVM + HOG v2, vrais caractères du test) :
- **1 → أ (alef) : 58 fois**, contre 125 en v1. Le « 1 » des plaques est un trait fin avec un petit crochet, presque identique à l'alef ;
- **0 → O : 33 fois**, contre 12 en v1. Ce sont deux formes presque identiques, que seule la position dans la plaque permet de séparer ;
- 1 → 7 (17 fois), 4 → Z (14 fois), G → C (7 fois).
- Sur le synthétique : 0 ↔ O et | ↔ I.

**Proposition étudiée : 300 images par classe au lieu de 150** (validation, 3 graines). L'idée était de réduire la variabilité d'une graine à l'autre.

| Modèle | 150 / classe (val., toutes classes) | 300 / classe (val., toutes classes) | 150 / classe (val., latines) | 300 / classe (val., latines) |
|---|---|---|---|---|
| K-NN pixels | 0,740 ± 0,033 | 0,765 ± 0,002 | 0,745 ± 0,037 | 0,792 ± 0,006 |
| K-NN HOG | 0,764 ± 0,005 | 0,788 ± 0,011 | 0,793 ± 0,004 | 0,814 ± 0,008 |
| SVM pixels | 0,820 ± 0,005 | 0,812 ± 0,012 | 0,834 ± 0,004 | 0,838 ± 0,010 |
| **SVM HOG** | **0,856 ± 0,016** | **0,862 ± 0,015** | **0,900 ± 0,003** | **0,900 ± 0,016** |
| Temps : génération + entraînement des 4 modèles | 6 s + 28 s | 13 s + 48 s | | |

Les temps ont été mesurés pendant qu'un autre calcul tournait sur la machine : ce sont des ordres de grandeur.

**Décision du binôme : on garde 150 caractères par classe.** Passer à 300 ne change pas le score du modèle retenu (0,856 → 0,862, bien moins que l'écart entre graines), et double le temps de génération et d'entraînement.

**Type de plaque (phase 4)** : on n'autorise que les classes possibles pour le type de plaque. Une plaque latine ne peut pas contenir de lettre arabe ni de barre. Avec les classes latines seules, le SVM + HOG atteint **0,904** sur le test. Les erreurs qui restent sont surtout 0 → O et 1 → 7, ce que vise la correction par position (0/O, 1/I, 8/B).

Figures :
- `results/caracteres_synthetiques_exemples.png` (version 1) et `results/caracteres_variantes_1_4.png` (dessins ajoutés)
- `results/confusion_svm_hog_synthetique.png`, `results/confusion_svm_hog_reels_validation.png`
- `results/confusion_svm_hog_reels_test_v1.png` et `results/confusion_svm_hog_reels_test_v2.png`
- `results/caracteres_reels_vs_synthetiques.png`
- Chiffres : `results/classifieurs_comparaison.json` (v2) et `results/caracteres_reglage_variantes_val.json`. La version 1 est gardée dans `models/caracteres_v1/` et `results/*_v1.*`.

### 8.5 Plaque complète (phase 4) — plaques latines

**Chaîne** (`src/pipeline.py`) : image → 320×320 → YOLO → boîte remise sur l'original → plaque rognée avec 8 % de marge → segmentation → SVM + HOG → reconstruction.

**Reconstruction**
1. Chaque caractère est d'abord lu avec **toutes** les classes.
2. **Type de plaque**, d'après la structure :
   - **Maroc normale** si, sur une ligne, une lettre arabe touche une barre « | », ou si deux barres sont séparées par 1 ou 2 caractères. Une lettre arabe seule ne suffit pas, car un « 1 » latin est parfois lu « أ ». Une 1re version plus simple (« 2 barres, ou 1 barre et 1 lettre arabe n'importe où ») classait à tort des plaques latines en marocaines.
   - **Maroc provisoire (WW)** : 1 à 6 chiffres puis « WW », sans barres. Une plaque française « AB-123-WW » reste latine.
   - **Latine** dans tous les autres cas.
3. Chaque caractère est relu **parmi les classes autorisées** pour ce type.
4. **Correction par position 0/O, 1/I, 8/B** (plaques latines et WW). Si les **deux** voisins sont des chiffres, on prend la version chiffre ; si ce sont deux lettres, la version lettre. Au bord de la plaque, on regarde les deux caractères suivants.
5. **Plaques marocaines** : les barres écartées par la segmentation sont remises à leur place, et un « | » lu au milieu des chiffres, loin de la lettre, devient un « 1 ».

**Réglage de la correction par position** (validation Hugging Face, 1467 plaques, graine 42 ; mesuré avant le tour d'amélioration de la segmentation) — **chiffres historiques** : ils ont été mesurés pendant le réglage, avant le gel. Le fichier de validation a depuis été remplacé par celui de la chaîne figée (`results/pipeline_hf_validation.json`), donc ce tableau n'est plus reproduit par un fichier de `results/` :

| Correction | Plaques exactes (toutes) | Plaques exactes (vietnamiennes, 1 ligne) | CER (toutes) | 0 → O | 1 → I | 8 → B |
|---|---|---|---|---|---|---|
| aucune | 17,9 % | 41,8 % | 0,519 | 40 | 57 | 7 |
| 1re version : un seul voisin suffit | 17,9 % | 41,2 % | 0,527 | 36 | 62 | 23 |
| deux voisins | 18,9 % | 43,9 % | 0,516 | 28 | 43 | 5 |
| **deux voisins + bords (retenue)** | **19,4 %** | **44,7 %** | **0,516** | **21** | **40** | **4** |

Les colonnes 0 → O, 1 → I, 8 → B comptent les erreurs sur les plaques où le nombre de caractères est juste. La 1re version faisait **plus de mal que de bien**. Elle ignorait un voisin ambigu et décidait alors sur un seul voisin : dans « 51G10209 », le « 1 » ne voyait que le « G » et devenait « I ». La version retenue divise par 2 la confusion **0 → O** (40 → 21).

**Résultats de la chaîne figée** (avec S1 et S2), sur la validation puis sur le **test** (évaluation unique, IC 95 % entre crochets) :

| Plaques | Validation : nombre | Validation : justes / CER | **Test : nombre** | **Test : entièrement justes** | **Test : CER** |
|---|---|---|---|---|---|
| Toutes (texte de 4 à 10 caractères) | 1467 | 19,8 % / 0,506 | 733 | **20,9 %** [18,1 ; 24,0] | **0,496** [0,464 ; 0,526] |
| Texte fiable : format vietnamien, 1 ligne | 570 | 45,4 % / 0,151 | 291 | **48,1 %** [42,4 ; 53,8] | **0,139** [0,117 ; 0,164] |
| 1 ligne | 941 | 29,7 % / 0,343 | 481 | 30,6 % [26,6 ; 34,8] | 0,327 [0,295 ; 0,360] |
| 2 lignes | 526 | 2,3 % / 0,901 | 252 | 2,4 % [1,1 ; 5,1] | 0,930 [0,878 ; 0,983] |
| **Vérifiées à la main, texte corrigé** | — | — | 82 | **29,3 %** [20,5 ; 39,9] | **0,328** [0,254 ; 0,418] |
| Les mêmes 82, texte HF d'origine | — | — | 82 | 25,6 % [17,4 ; 36,0] | 0,413 [0,319 ; 0,521] |

Les scores du test sont **très proches de ceux de la validation** : les réglages n'ont pas été sur-ajustés. Sur les 82 plaques vérifiées, corriger le texte de référence fait passer le CER de 0,413 à 0,328 : une bonne partie des « erreurs » mesurées avec les textes HF n'en sont pas.

**CER** (taux d'erreur caractère) = nombre minimum d'ajouts, suppressions ou remplacements pour passer du texte lu au vrai texte, divisé par le nombre de vrais caractères. Exemple : lire « 51F6303 » au lieu de « 51F63034 » donne 1 erreur sur 8, soit un CER de 0,125.

**Cause de chaque échec** : une seule cause par plaque, dans cet ordre, pour ne compter chaque limite qu'une fois.

| Cause | Validation (1467) | **Test (733)** | **Test, vérifiées (82)** |
|---|---|---|---|
| correcte | 291 (19,8 %) | 153 (20,9 %) | 24 (29,3 %) |
| trop petite (< 30 px) | 31 (2,1 %) | 15 (2,0 %) | 0 |
| non détectée | 97 (6,6 %) | 48 (6,5 %) | 3 (3,7 %) |
| mauvaise segmentation (nombre de caractères faux) | 733 (50,0 %) | **358 (48,8 %)** | **34 (41,5 %)** |
| caractère mal lu | 315 (21,5 %) | 159 (21,7 %) | 21 (25,6 %) |

- **La segmentation est le point faible**, surtout pour les plaques sur 2 lignes : 388 des 526 plaques de 2 lignes sont mal segmentées.
- **Mais une partie de ces échecs « 2 lignes » vient de textes Hugging Face faux, pas de la segmentation.** Méthode : nous avons tiré au hasard 12 des 288 plaques de 2 lignes classées « lignes séparées, autre erreur », puis nous les avons regardées une par une (`results/segmentation_echecs_validation.csv`). Résultat : **8 sur 12 sont bien segmentées** (tous les caractères trouvés), mais le texte Hugging Face est faux. Par exemple, « 92970 » est donné pour une plaque « 59-T1 922.70 ». Si cette proportion vaut pour les 288, cela fait **environ 190 plaques**. Comme 12 plaques, c'est peu, l'intervalle de confiance à 95 % va de 39 % à 86 %, soit **110 à 250 plaques environ**. Ces plaques comptent comme des échecs dans le score « toutes », qui est donc une borne basse.
- Une partie des échecs vient de **textes Hugging Face faux** (« TOTAL », « ITEM », « 1998 » pour une plaque « 59-C1 131.83 »). Le score sur toutes les plaques est donc une **borne basse**. Le chiffre fiable est celui des plaques vietnamiennes d'une ligne.
- **Type lu** : plaques latines classées marocaines à tort : validation 15 « normales » + 2 « WW » sur 1343 lues (1,3 %) ; **test 6 sur 672 lues (0,9 %)**, aucune en WW.
- **Temps CPU** (chaîne complète : YOLO + segmentation + SVM) : **test : 45 ms par image** en moyenne (médiane 44 ms, 95 % des images sous 64 ms, 719 images). Une mesure sur la validation, faite le même jour, donne 64 ms en moyenne (médiane 56 ms). Avant S1, nous avions mesuré 31 ms. S1 ajoute un 2e passage du SVM (scores de toutes les classes) sur chaque plaque latine, et le temps dépend aussi de la charge de la machine. Ce sont donc des ordres de grandeur : **quelques dizaines de millisecondes par image sur CPU**.

Figures : `results/pipeline_galerie_erreurs_validation.png` et **`results/pipeline_galerie_erreurs_test.png`** (6 plaques tirées au hasard par cause d'échec, graine 42). Chiffres : `results/pipeline_hf_validation.json`, `results/pipeline_hf_test.json` et `.csv`, `results/pipeline_hf_test_verifiees.csv`.

### 8.5 bis Plaques marocaines — version 2 (réglée sur la validation marocaine seulement)

**Règle de décision, fixée le 24/12/2026, AVANT toute mesure.** Les solutions sont essayées une à la fois, dans l'ordre S1 → S2 → S3. Chacune est comparée à la dernière version retenue. On **garde** une solution seulement si les 3 conditions sont vraies :

| Condition | Mesure | Seuil |
|---|---|---|
| 1. Le score marocain monte | validation marocaine, **plaques uniques** | le **CER baisse** ET le nombre de plaques exactes **ne baisse pas** |
| 2. Le score latin ne baisse pas trop | validation Hugging Face (1467 plaques), plaques exactes | baisse **≤ 0,3 point** (aujourd'hui 291/1467 = 19,8 % : il faut au moins 287 plaques justes) |
| 3. Peu de plaques latines prises pour des marocaines | validation Hugging Face, plaques latines lues | **≤ 1,5 %** (aujourd'hui 13/1343 = 1,0 %) |

Pour la condition 1, le **CER est le critère principal** : il est plus précis sur une petite validation, car il compte chaque caractère et pas seulement la plaque entière. Les plaques exactes servent de **garde-fou**. (Condition précisée le 24/12/2026, avant toute mesure.)

Sinon, la solution n'est **pas gardée**. Aucun réglage n'est choisi avant que toute la validation marocaine (63 photos) soit annotée. Le test marocain n'est ni regardé ni utilisé avant l'évaluation finale.

**Comment on compte**
- **Plaques uniques** : une voiture photographiée plusieurs fois ne compte qu'une fois. Même texte annoté = même voiture. Chaque voiture pèse 1 : on prend sa part de photos justes et son CER, puis la moyenne sur les voitures. Les plaques « ? » (illisibles) sont **exclues** et ne sont jamais regroupées entre elles.
- On donne toujours **les deux scores** : sur toutes les photos et sur les plaques uniques.
- **Comparaison stricte, classe par classe** : sur une plaque normale, la lettre doit être lue comme la **classe arabe** (ex. `ar_H`), pas comme la lettre latine du même code (`H`). Sur une plaque WW, les deux W doivent être lus comme des W latins.

**Vérification : chaque lettre arabe est une classe distincte de la lettre latine du même code** (`results/verification_classes_arabes.json` et `.png`)
- 43 classes, 43 noms différents. Les paires `A`/`ar_A` (أ), `B`/`ar_B` (ب), `D`/`ar_D` (د), `H`/`ar_H` (ﻫ), `W`/`ar_W` (و), `T`/`ar_T` (ط) sont 6 classes latines et 6 classes arabes séparées, avec 150 images chacune.
- Les 4 modèles ont appris les 43 classes. Sur le test synthétique, **0 confusion** entre une lettre arabe et la lettre latine du même code, dans les deux sens.
- Une plaque latine n'a pas accès aux classes arabes, et une plaque marocaine n'a pas accès aux lettres latines.
- À surveiller pour S1 : la lettre arabe **أ** (`ar_A`) est un trait vertical, très proche d'une barre « | » et d'un « 1 ».

**Point de départ** (chaîne actuelle, validation marocaine, 30 premières photos annotées ; à refaire sur les 63) :

| | Photos (24 lisibles) | Plaques uniques (20 voitures) |
|---|---|---|
| Plaques exactes | 4/24 = 16,7 % | 20,0 % |
| CER | 0,537 | 0,492 |

La comparaison stricte donne les mêmes chiffres que l'ancienne comparaison, car les 4 plaques justes étaient déjà lues avec le type « Maroc normale » ou « WW ».

**Traits verticaux « | », « 1 », أ : point de départ** (à refaire sur les 63, puis après S1). Le texte lu est aligné sur le texte annoté, barres comprises, par la même méthode que le CER (`compter_traits`, `src/pipeline.py`). Quand plusieurs alignements sont aussi bons, la répartition entre les colonnes peut varier d'un ou deux caractères.

| Annoté | Nombre | Bonne place | Lu comme un autre trait | Lu comme autre chose | Perdu | Lu en trop (ailleurs) |
|---|---|---|---|---|---|---|
| barre « \| » | 44 | 10 | 3 (« 1 ») | 15 | 16 | 0 |
| chiffre « 1 » | 19 | 13 | 1 (« أ ») | 3 | 2 | 5 |
| lettre أ | 8 | 2 | 1 (« 1 ») | 0 | 5 | 0 |

Fichier : `results/pipeline_maroc_validation_base_traits.json`.

**Où se perdent les barres et les أ ?** (même validation, diagnostic sans aucun changement de la chaîne). Chaque caractère annoté est mis en face d'une tache gardée **ou écartée**, en tenant compte de la raison du rejet.

| Ce que devient le trait annoté | barre « \| » (44) | أ (8) |
|---|---|---|
| Lu à la bonne place | 10 (dont 3 écartées comme « barre fine » puis remises) | 2 |
| **Gardé comme caractère, mais la plaque est typée « Latine »** : lu « 1 », « I », « J », « 9 »… (les classes « \| » et أ sont interdites pour ce type) | **13** | **3** |
| Écarté comme « barre fine » (largeur < 12 % de la hauteur), puis perdu car la plaque est typée « Latine » | 1 | 0 |
| Écarté « trop petit » : barre pâle cassée en petits morceaux (9 à 26 % de la hauteur des chiffres) | 14 | 0 |
| Écarté « trop petit » : trait entier mais court (47 % pour la barre, 55 % pour la أ) | 1 | 1 |
| Aucune tache : trait trop pâle (effacé par la binarisation), plaque floue ou trop petite | 5 | 2 |

- **Ce n'est pas le filtre des formes fines qui élimine les traits.** Le filtre « barre fine » (largeur < 12 % de la hauteur) n'a écarté que 4 barres et aucune أ ; 3 de ces barres ont été remises en « | ».
- **Barres** : la perte vient surtout de la **binarisation**. Une barre pâle se casse en petits morceaux, ensuite écartés par le filtre de **hauteur** (« trop petit »), ou elle disparaît complètement. Une barre perdue ne coûte rien au score, car les barres sont retirées avant la comparaison. Une barre lue comme un « 1 » coûte en revanche une erreur.
- **أ** : sur les 6 أ non lues à la bonne place, 3 sont trouvées par la segmentation mais lues avec les classes latines, parce que la plaque est typée « Latine ». Les 3 autres sont perdues : 1 seule est écartée par un filtre (« trop petit »), et pour les 2 autres la plaque est floue (1071|A|72) ou trop petite (27069|A|18, 44 px).
- **Conséquence pour S1** : la plupart des cas viennent du **type** de plaque, pas de la segmentation. Une fois la plaque reconnue marocaine par sa structure, elle est relue avec les classes « | » et أ, et les « barres fines » écartées sont remises à leur place.

Fichier : `results/maroc_val_traits_diagnostic.json`. Planche : `results/exploration/maroc_val_traits_diagnostic.png`.

**Code de S1 et S1-bis** (`src/pipeline.py`, `OPTIONS_MAROC`). *(État au 24/12/2026, avant les mesures. Décisions finales plus bas : S1 gardée, S1-bis non gardée.)* Les deux étapes étaient alors **désactivées par défaut**, et elles ne devaient être ni réglées ni mesurées avant l'annotation complète de la validation marocaine.
- **S1** (`structure`) : sur une plaque d'une seule ligne que la règle des barres n'a pas reconnue, on cherche la structure « 1 à 5 chiffres + 1 lettre arabe + 1 ou 2 chiffres ».
  - La lettre est relue parmi les lettres arabes seulement.
  - Ses deux voisins immédiats sont relus parmi les chiffres et « | ».
  - Les autres caractères sont relus parmi les chiffres.
  - Une position est candidate seulement si la **confiance arabe** du caractère atteint le seuil `seuil_confiance_arabe`. Cette confiance est le meilleur score SVM parmi les 6 lettres arabes, moins le meilleur score parmi toutes les autres classes. Le seuil **n'est pas encore choisi** : sans seuil, S1 s'arrête avec une erreur explicite.
  - **La règle WW passe avant S1** : une plaque reconnue WW n'est jamais retypée par S1.
- **S1-bis** (`traits_fins`) : sur une plaque marocaine, on reprend les formes écartées « trop petit » qui remplissent trois conditions :
  - elles sont **fines** (largeur < moitié de la hauteur) ;
  - elles font au moins **40 %** de la hauteur médiane des chiffres ;
  - elles se trouvent entre le dernier chiffre du numéro et la lettre, ou entre la lettre et le premier chiffre de la région.

  Elles sont relues parmi « | », « 1 » et أ.
- **Choix confirmés par le binôme le 25/12/2026, avant toute mesure** :
  - la confiance arabe est comparée à **toutes** les autres classes (lettres latines, chiffres et « | ») ;
  - « fin » veut dire largeur < moitié de la hauteur ;
  - ordre de décision du type : règle des barres → WW → S1.
- **Contrôle avec les options désactivées** : la validation Hugging Face redonne **exactement** les mêmes lectures, plaque par plaque (0 différence sur 1467) : 291/1467 exactes, CER 0,505, 13/1343 plaques latines typées « Maroc normale ».
- **Test « ça ne plante pas »** : 40 plaques marocaines du **train**, tirées avec la graine 42. Aucune erreur, avec S1, avec S1-bis et avec les deux. Les seuils utilisés dans ce test servaient seulement à faire passer le code par tous ses chemins ; ce ne sont pas des choix.

Fichiers : `results/pipeline_maroc_validation_base_stricte.json` et `.csv`. Analyse des 20 échecs : `results/maroc_val_analyse_echecs_24.json`.

#### Mesures sur la validation marocaine complète (63 photos, 25/12/2026)

Il y a 60 photos lisibles (3 « ? »), soit **35 plaques uniques** : 9 WW, 50 normales et 1 plaque étrangère (britannique).

**Point de départ** (chaîne actuelle) : 9/60 photos exactes (15,0 %), CER 0,526 ; plaques uniques : 16,6 % exactes, CER 0,501. Causes d'échec : 35 « mauvaise segmentation », 16 « caractère mal lu ».

**S1 : réglage du seuil de confiance arabe.**
- **Méthode.** Une lecture avec S1 grand ouvert, puis, pour chaque seuil, chaque plaque garde sa lecture S1 seulement si sa confiance atteint le seuil. Sur les plaques où S1 ne se déclenche pas, les lectures sont vérifiées identiques à la chaîne actuelle : 0 différence.
- **Ce que vaut la confiance.** Le score du SVM compte surtout combien de « duels » une classe gagne contre les 42 autres (méthode un contre un). La partie décimale sert seulement à départager les égalités. Une confiance de 2 veut donc dire : la meilleure lettre arabe gagne 2 duels de plus que la meilleure autre classe.

| Seuil | Photos exactes | CER photos | Uniques : exactes | Uniques : CER | Latines justes (HF) | Latines prises pour marocaines | Conditions 1 / 2 / 3 |
|---|---|---|---|---|---|---|---|
| S1 désactivée | 9/60 | 0,526 | 16,6 % | 0,501 | 291/1467 | 13/1343 | — |
| 1,0 (1 duel) | 11/60 | 0,455 | 18,9 % | 0,433 | 287/1467 | 63/1343 | oui / oui / **non** |
| 2,00876 (meilleur selon la règle) | 10/60 | 0,520 | 17,5 % | 0,4945 | 291/1467 | 18/1343 | oui / oui / oui |
| 2,5 (entre 2 et 3 duels) | 9/60 | 0,524 | 16,6 % | 0,4972 | 291/1467 | 15/1343 | oui / oui / oui |

- **Le seuil choisi par la règle, 2,00876, est fragile.** C'est exactement la confiance de la plaque `31067|W|6`, la seule photo qui devient juste. Il est fixé sur la partie décimale, qui ne fait que départager des égalités. Juste en dessous, à 2,0, on passe à 27 plaques latines prises pour marocaines.
- Le seuil **2,5** se trouve au milieu entre deux niveaux de duels, donc il ne dépend pas de ces décimales. Il remplit lui aussi les 3 conditions, mais il ne corrige que la lettre de `12447|D|8` (D lu A → D).
- **Le gain possible de S1 est limité** : même sans seuil, la validation marocaine ne monte qu'à 11/60. La plupart des échecs viennent de la segmentation (35 sur 51), et S1 ne la change pas. Les seuils plus bas transforment vite des plaques latines en marocaines (63/1343 au seuil 1,0).
- Barres, « 1 » et أ : **aucun changement** avec S1. On a 18 barres sur 99 et 5 أ sur 20 à la bonne place, avec les deux seuils.

**Décision du binôme (25/12/2026) : S1 est gardée avec le seuil 2,5 et activée par défaut.** Le seuil 2,00876 donnait le meilleur score selon la règle, mais il a été écarté pour **sur-ajustement**. Il est réglé sur **une seule photo**, `31067|W|6`, et repose sur la partie décimale du score SVM, qui ne sert qu'à départager des égalités : une si petite différence n'a aucune raison de se retrouver sur d'autres plaques. Le seuil 2,5 se trouve entre deux niveaux de « duels » gagnés, donc il ne dépend pas de ces décimales.

**S1-bis (essai négatif, non retenu)**, mesuré par-dessus S1 au seuil 2,009 (mêmes plaques marocaines changées qu'au seuil 2,5) :
- Il récupère 2 traits sur la validation marocaine, tous deux sur `12447|D|8`. Les deux sont lus « أ » alors que cette plaque n'en a pas : la lecture passe de « 12145D8 » à « 12145ADA8 ».
- CER des plaques uniques : 0,4972 → **0,5054** (en hausse), plaques exactes inchangées ; latines justes 291/1467 ; 17/1343 plaques latines prises pour marocaines.
- **La condition 1 n'est pas remplie : S1-bis n'est pas gardé.**

Fichiers : `results/maroc_v2_S1_seuils_val.json`, `results/maroc_v2_bilan_val.json`, `results/maroc_v2_traits_val.json`.

**Corrections d'annotation (25/12/2026, avec l'accord du binôme)** : la ligne 25 est une plaque britannique, corrigée de `YKIILPF` en `YK11LPF` (2 lettres + 2 chiffres + 3 lettres). Les espaces de 14 textes sont retirés. Sauvegarde : `data/morocco_val_labels_avant_conversion_2.csv`.
- **Nouveau point de référence**, avec S1 au seuil 2,5 et ces annotations : 9/60 photos exactes, CER 0,526 ; plaques uniques 16,6 %, CER 0,5013 ; 291/1467 plaques latines justes ; 15/1343 prises pour des marocaines.
- C'est le même CER que sans S1, par hasard : S1 enlève une erreur sur `12447|D|8`, et la ligne 25 corrigée en ajoute une (« TKJILPF » lu, contre `YK11LPF`).

**S2 : « WW » coupé en « WVV »** (option `ww_recoupe`).
- **Cause.** Les deux W se touchent et forment une seule tache. La coupe des boîtes trop larges la découpe d'après la largeur d'un **chiffre**, en 3 ou 4 morceaux (« W V V », « N N N N »), alors qu'un W est beaucoup plus large qu'un chiffre.
  - Ne plus couper ces boîtes ne suffirait pas : il resterait une seule tache pour les deux W.
- **Correction.** Si la plaque n'est pas reconnue WW, on cherche une coupure « 1 à 6 chiffres + morceaux de la fin ». On réunit les morceaux de la fin, on les recoupe en **2**, et si les deux moitiés sont lues « W », c'est une WW.
- **1re version, rejetée.** 34 plaques latines sont devenues des WW : 277/1467 plaques latines justes, la condition 2 n'est pas remplie. Une moitié de groupe de chiffres collés est large, et le classifieur la lit « W ».
- **2e version.** Elle exige l'**espace** qui sépare le numéro des W sur les plaques marocaines. Cet espace doit valoir au moins la moitié de la hauteur d'un caractère, et au moins le double du plus grand écart entre les chiffres du numéro.
  - Cette protection a été ajoutée **après** avoir vu les erreurs de la 1re version sur la validation Hugging Face. Elle a donc été réglée sur la validation, comme le reste.

| | Photos exactes | Uniques : exactes / CER | Latines justes | Latines prises pour marocaines (normales + WW) |
|---|---|---|---|---|
| Référence (S1) | 9/60 | 16,6 % / 0,5013 | 291/1467 | 15 + 0 = 15/1343 |
| S1 + S2, 2e version | **10/60** | **17,5 % / 0,4941** | 291/1467 | 15 + 2 = 17/1343 (1,3 %) |

- S2 corrige `573470WVV` en `573470WW` (juste) et `5R3470NNNN` en `513470WW` (1 erreur au lieu de 5). Les 3 conditions sont remplies.

**S3 (essai unique, non retenu) : angle des plaques très penchées d'après les bords de la plaque** (option `angle_bords` de `src/segmentation.py`).
- **Cause.** L'angle de A1 est estimé sur les taches qui font au moins 25 % de la hauteur de l'image rognée. Sur une plaque très penchée, l'image rognée est bien plus haute que la rangée de caractères : il reste moins de 4 taches, et la plaque n'est pas redressée.
- **Essai.** Dans ce cas, l'angle est estimé d'après les bords haut et bas du fond de la plaque. S3 touche bien les 9 photos penchées de la validation : leur angle passe de 0° à une valeur entre 8° et 21°.
- **Résultat** (par-dessus S1 + S2) :
  - CER des plaques uniques : 0,4941 → 0,4819, mais **aucune plaque de plus n'est entièrement juste** ;
  - 289/1467 plaques latines justes (− 2) ;
  - **22/1343** plaques latines prises pour des marocaines normales : la limite de 20 est dépassée, la **condition 3 n'est pas remplie**.
- S3 n'est pas gardé et passe dans les limites (section 8.6).

Fichiers : `results/maroc_v2_s2_vs_ref_s1.json` (1re version), `results/maroc_v2_s2v2_vs_ref_s1.json`, `results/maroc_v2_s3_vs_s2v2.json`. Planche WW : `results/exploration/maroc_val_ww_s2.png`.

**Décision du binôme (25/12/2026) : S2 (2e version) est gardée et activée.** La chaîne est ensuite **figée** avec S1 (seuil 2,5) et S2, et rien d'autre (section 8.8).

#### Plaques marocaines : résultats de la chaîne figée

**Test marocain (53 plaques, les 12 exclues restent exclues) : pas de score de lecture.** Les 53 textes du test n'étaient pas annotés au moment de l'évaluation finale (`data/morocco_test_labels.csv` vide). Comme prévu dans ce cas :
- la chaîne figée a lu les 53 plaques **une seule fois**, et les lectures sont enregistrées (`results/maroc_test_lectures.json`) ;
- **galerie visuelle sans score** : `results/maroc_test_galerie_sans_score.png` ;
- **52/53 plaques détectées** (IoU ≥ 0,5 avec la vraie boîte ; IC 95 % : 90 % à 99,7 %). La plaque manquée est `20200614_130954`, dont la boîte de référence ne contient aucune plaque visible (section 8.1) ;
- types lus : 16 « Maroc normale », **36 « Latine »**, 1 non détectée. Sur 4 plaques détectées, aucun caractère n'est gardé. À l'œil, la galerie montre surtout des barres « | » lues comme des chiffres ou des lettres et des plaques sombres illisibles : ce sont les mêmes causes que sur la validation ;
- si les textes sont saisis plus tard, `python -m src.evaluation_finale maroc-score` calcule le score sur ces lectures enregistrées, sans relancer la chaîne.

**Rappel de la détection YOLO sur le test marocain** (évaluation unique de la phase 2a, 65 images ; IC 95 % par bootstrap sur les images) : précision 0,984 [0,954 ; 1,000], **rappel 0,966** [0,954 ; 1,000], **mAP@0.5 0,972** [0,931 ; 1,000], mAP@0.5:0.95 0,608 [0,553 ; 0,658].

**Score de lecture sur la validation marocaine : OPTIMISTE.** S1, S2 et les règles marocaines ont été réglées sur ces photos ; le vrai score sur des plaques nouvelles est probablement plus bas.

| Validation marocaine, chaîne figée | Nombre | Entièrement justes [IC 95 %] | CER [IC 95 %] |
|---|---|---|---|
| Photos lisibles | 60 | 10/60 = 16,7 % [9,3 ; 28,0] | 0,513 [0,420 ; 0,602] |
| **Plaques uniques** | 35 | **17,5 %** [6,1 ; 30,9] | **0,494** [0,392 ; 0,603] |
| dont normales (photos) | 50 | 4/50 | 0,589 |
| dont provisoires WW (photos) | 9 | 6/9 | 0,139 |
| dont étrangère (photo) | 1 | 0/1 | 0,429 |

Les intervalles sont très larges : 35 plaques uniques, c'est peu. Le type est juste pour 20 photos sur 60. Causes d'échec (photos) : 33 « mauvaise segmentation », 17 « caractère mal lu ».

**Traits verticaux à la bonne place** (validation, chaîne figée) :

| Annoté | Nombre | Bonne place | Lu comme un autre trait | Lu comme autre chose | Perdu | Lu en trop (ailleurs) |
|---|---|---|---|---|---|---|
| barre « \| » | 99 | 18 | 15 (13 « 1 », 2 « أ ») | 28 | 38 | 0 |
| chiffre « 1 » | 41 | 28 | 2 (« أ ») | 6 | 5 | 9 |
| lettre أ | 20 | 5 | 1 (« 1 ») | 5 | 9 | 0 |

Fichiers : `results/maroc_validation_chaine_figee.json` et `.csv`. Ces chiffres redonnent exactement ceux de la mesure de S2 (contrôle du gel).

### 8.6 Limites connues

- **La segmentation est la 1re cause d'échec.** Sur le test HF, elle explique 358 des 580 plaques ratées (62 %), contre 159 pour un caractère mal lu et 48 pour une plaque non détectée. Sur la validation marocaine, elle explique 33 des 50 photos ratées. L'approche « contours + règles de taille » se trompe sur les plaques à 2 lignes, sur les caractères collés au cadre ou cassés, et sur les plaques penchées.
- **Mots imprimés sur la plaque** : plaques de Dubaï (« DUBAI » et écriture arabe), plaques américaines (« TEXAS », dessins, slogans). Ces mots ont la taille de caractères et sont segmentés comme tels. C'est une limite de l'approche « contours + règles de taille ».
- **Petites plaques** : sous environ 30 px de large, elles sont illisibles (section 8.2 ; 15 plaques du test HF). Entre 30 et 60 px, la détection rate encore 1 plaque sur 4 (section 8.1).
- **Alphabets non gérés** : chinois, persan, chiffres arabes orientaux (٠١٢٣…), lettres arabes autres que les 6 codées (une classe sera ajoutée si l'annotation en trouve une, avec le code choisi par le binôme).
- **Plaques très penchées, sombres ou avec des reflets** : la binarisation échoue souvent.
  - Sur une plaque très penchée, l'angle n'est pas estimé (trop peu de caractères trouvés), donc la plaque n'est pas redressée.
  - Un essai d'estimation par les bords de la plaque (S3, section 8.5 bis) les redresse bien. Mais il ne rend aucune plaque marocaine entièrement juste, et il fait passer les plaques latines prises pour marocaines à 22/1343, au-dessus de notre limite : il n'est pas gardé.
  - Les **plaques sombres** n'ont pas été traitées : sur la galerie du test marocain, plusieurs plaques sombres ne donnent aucun caractère ou un texte sans rapport.
- **Série spéciale marocaine « W18 »** : aucun exemple dans la validation marocaine annotée (63 photos), donc pas de règle de lecture.
- **Plaques provisoires WW : très peu d'exemples.** La validation marocaine ne contient que 9 photos WW, de **3 voitures** seulement (6/9 photos exactes). La règle S2 et le score WW reposent donc sur 3 voitures : ils ne prouvent pas que la lecture des WW marche en général.
- **Test marocain sans score de lecture** : les textes du test n'ont pas été annotés à temps (section 8.5 bis). Le seul score de lecture marocain est celui de la validation, qui est optimiste.
- **Caractères synthétiques** : on perd 6 à 10 points entre le test synthétique (0,963) et de vrais caractères (0,860 à 0,903). Les vrais caractères de test sont tous latins : il n'existe aucune mesure sur de vraies lettres arabes découpées.
- **Plaques sur 2 lignes** : seulement 2,3 % de plaques entièrement justes sur la validation Hugging Face (section 8.5).
- **Barres « | » marocaines pâles** : la binarisation les casse en petits morceaux (9 à 26 % de la hauteur des chiffres), qui sont écartés comme « trop petits ». C'est le cas de 14 des 44 barres de la validation marocaine (section 8.5 bis). Nous ne les recollons pas, car ces morceaux ne se distinguent pas du bruit, des vis ou du point d'une lettre arabe. Ce choix ne coûte rien au score : **une barre perdue ne coûte rien, car les barres sont retirées avant la comparaison ; une barre mal lue, par exemple prise pour un « 1 », coûte une erreur.** C'est donc la lecture des barres trouvées que nous corrigeons (S1), pas la récupération des barres perdues.
- **Métadonnées des poids YOLO** : `models/yolo_plaques.pt` (figé) et les deux poids de `models/yolo_runs/` gardent, dans leurs arguments d'entraînement écrits par Ultralytics, le chemin local d'entraînement (nom du compte Windows) ; ils sont laissés tels quels pour ne pas casser le gel.

### 8.7 Perspectives

- **Nouvelles plaques marocaines (à partir de 2027)** : elles ajoutent **l'équivalent latin de la lettre arabe** et le code pays **« MA »**. Les anciennes plaques restent valables : le système devra donc lire **les deux formats**. Il faudra ajouter un 4e type de plaque à la reconstruction (lettre arabe + lettre latine + « MA »), et vérifier que la lettre latine et la lettre arabe correspondent (ex. ب et B). Cette double écriture serait même une aide : si l'une des deux lettres est mal lue, l'autre permet de la corriger.
- **OCR de bout en bout (type CRNN)** : un réseau convolutif suivi d'un réseau récurrent, entraîné avec une perte CTC, lit toute la plaque d'un coup, **sans segmentation**. Il supprimerait donc la 1re cause d'échec (plaques à 2 lignes, caractères collés ou cassés). Il faut pour cela des milliers de plaques annotées : par exemple le train Hugging Face (après nettoyage des textes faux) et des plaques synthétiques complètes.
- **Plus de plaques marocaines annotées** : 63 photos de validation (35 voitures), c'est trop peu pour régler et mesurer de façon fiable (intervalles de ± 12 points). Il faudrait aussi annoter les 53 plaques du test, puis lancer `maroc-score`, ainsi que des plaques du train. Cela permettrait d'entraîner le classifieur sur de **vraies** lettres arabes et de vraies barres.
- **Classifieur entraîné aussi sur de vrais caractères** : les 3267 caractères réels de la validation HF, découpés automatiquement, réduiraient le fossé entre synthétique et réel (il faudrait alors une autre validation).
- **Binarisation adaptative** (seuil local) pour les plaques sombres ou avec reflets, et barres « | » pâles.

### 8.8 Évaluation finale unique : gel de la chaîne et marges

1. **Gel (25/12/2026, 15:24).** Réglages et empreintes SHA-256 des 8 fichiers `src/` de la chaîne, des 5 modèles et du jeu synthétique : `results/configuration_figee_v1.json` (gel des tests, archivé ; le gel v2 de la section 8.10 le remplace pour l'usage). Options retenues : A1 (cisaillement), A2, C, S1 (seuil 2,5) et S2. Options non retenues : rotation, B, S1-bis et S3.
2. **Contrôle avant le test** : avec la chaîne figée, la validation redonne exactement les chiffres déjà mesurés. On retrouve 291/1467 plaques HF et 10/60 photos marocaines, avec un CER de 0,4941 sur les plaques uniques.
3. **Une seule exécution par test**, dans l'ordre : test HF (733 plaques + 100 vérifiées), caractères (3 graines), test marocain (lectures enregistrées). Chaque étape refuse de tourner si la chaîne a changé ou si elle a déjà tourné (`src/evaluation_finale.py`).
4. **Marges** : intervalle de Wilson pour les pourcentages, et bootstrap pour le CER et les scores de détection (2000 tirages avec remise des plaques, des voitures ou des images, graine 42).
   - Pour la détection, le modèle figé a été relancé sur les 111 images du test pour obtenir les confiances de chaque boîte. Aucun réglage n'a été fait. Les scores recalculés sont très proches des scores officiels (mAP@0.5 : 0,931 contre 0,934), et ce sont les scores officiels qui sont gardés. Fichier : `results/detection_test_marges.json`.
5. **Tous les chiffres finaux** : `results/scores_finaux.json` (lu par le dashboard).

| Détection (test, IC 95 %) | Images | Précision | Rappel | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| Global | 111 | 0,935 [0,879 ; 0,991] | 0,904 [0,861 ; 0,974] | 0,934 [0,874 ; 0,980] | 0,559 [0,507 ; 0,606] |
| Latines (Kaggle) | 46 | 0,863 [0,771 ; 1,000] | 0,820 [0,700 ; 0,940] | 0,880 [0,766 ; 0,970] | 0,501 [0,415 ; 0,587] |
| Marocaines | 65 | 0,984 [0,954 ; 1,000] | 0,966 [0,954 ; 1,000] | 0,972 [0,931 ; 1,000] | 0,608 [0,553 ; 0,658] |
| Latines **sans les 3 doublons** (audit, section 4.2) | 43 | 0,850 [0,745 ; 1,000] | 0,804 [0,681 ; 0,954] | 0,863 [0,738 ; 0,967] | 0,480 [0,395 ; 0,580] |

L'écart entre plaques latines et marocaines (0,880 contre 0,972) est à peine plus grand que les marges : il vient surtout de la taille des plaques (section 8.1).

### 8.9 Choix retenus et essais abandonnés

| Étape | Retenu | Essayé puis abandonné (raison, mesurée sur la validation) |
|---|---|---|
| Données | Découpage par groupe de photos (Maroc), par image unique (Kaggle), filtre 4-10 caractères (HF) | — |
| Segmentation | CLAHE, Otsu sur le centre, deux sens, A1 **cisaillement**, A2 bande vide, C fusion des cassés | Retrait du cadre (faux « 1 ») ; barres par taux de remplissage ; A1 par **rotation** (19,4 % → 15,6 %) ; **B** caractères collés au cadre (faux « 1 », 2 essais) |
| Caractères | SVM + HOG, 150 par classe, 1/3 de « 1 » et « 4 » dessinés | 300 par classe (pas de gain net) ; K-NN, pixels bruts (moins robustes sur de vrais caractères) |
| Reconstruction | Type par structure, classes autorisées, correction 0/O, 1/I, 8/B à deux voisins | Correction à un seul voisin (faisait plus de mal que de bien) |
| Segmentation v2 (après le test) | **bout_rangee** : un caractère collé au cadre au bout de la rangée (section 8.10) | — |
| Marocaines v2 | **S1** (structure, seuil 2,5), **S2** (WW recoupé, 2e version avec l'espace) | Seuil S1 à 2,00876 (sur-ajusté sur une photo) ; **S1-bis** (traits fins, CER en hausse) ; S2 1re version (34 latines → WW) ; **S3** (angle par les bords, condition 3 non remplie) ; recoller les barres pâles (non tenté : une barre perdue ne coûte rien) |

### 8.10 Version 2, après le test final : un caractère collé au cadre au bout de la rangée

**D'où vient la correction.** Une vraie plaque marocaine, **54598 | أ | 6**, photographiée avec l'application, a été lue « 54598 | أ ». Le « 6 », dernier caractère, touchait le bord du bas du cadre : la forme « 6 + cadre » était trop grande pour un caractère, et elle était jetée.

**La règle (option `bout_rangee`, `src/segmentation.recuperer_bout_rangee`).** Sur une plaque à une ligne d'au moins 3 caractères, on regarde seulement **juste après le dernier caractère et juste avant le premier**, à un écart normal du voisin. Parmi les formes jetées parce qu'elles touchaient le bord ou parce qu'elles étaient trop grandes, on ne garde que la bande des autres caractères (haut et bas médians, ± 10 % de hauteur). On accepte le plus grand morceau s'il ressemble à un caractère « plein » :
- hauteur entre 75 % et 120 % de la hauteur médiane des caractères ;
- largeur / hauteur entre 0,35 et 1,0 : **jamais un trait fin**, qui pourrait être le bord vertical du cadre (c'était le défaut de l'option B, qui créait de faux « 1 ») ;
- ne touche pas le bord gauche ou droit de l'image, remplissage entre 15 % et 85 %.

Au plus un caractère est ajouté de chaque côté.

**Mesure, sur la validation seulement** (`results/segmentation_v2_bout_rangee_val.json`) :

| Validation | Plaques | v1 (gel des tests) | v2 |
|---|---|---|---|
| Hugging Face, plaques exactes | 1467 | 19,84 % ; CER 0,506 | **20,52 %** ; CER 0,5039 |
| Vietnamiennes 1 ligne, exactes | 570 | 45,44 % ; CER 0,1514 | **46,67 %** ; CER 0,1487 |
| Marocaines, photos exactes | 60 | 16,67 % ; CER 0,5126 | 16,67 % ; CER 0,5103 |
| Marocaines, plaques uniques (score OPTIMISTE) | 35 | 17,52 % ; CER 0,4941 | 17,52 % ; CER 0,4921 |

- Plaque par plaque (HF) : 45 textes changent, **10 plaques deviennent justes, aucune juste ne devient fausse**. Exemple : 1G37307 devient 51G37307, le « 5 » collé au cadre revient. Une seule photo marocaine change, et elle reste fausse.
- Le gain est petit (+0,7 point, soit 10 plaques sur 1467) : il est du même ordre que les marges de la section 4.6.

**Ce que cela change pour l'évaluation.** Le test n'est **pas relancé** : il ne tourne qu'une fois, et la règle a été ajoutée après. Les scores de test de ce document restent ceux du gel v1 (`results/configuration_figee_v1.json`, `results/scores_finaux.json`). Le gel v2 (`results/configuration_figee.json`, 28/12/2026) ne diffère du v1 que par `src/segmentation.py`. Le cas exact du « 6 » n'a pas pu être revérifié : la photo d'origine reste dans l'application.

## 9. Application mobile PlaqueScan

**PlaqueScan** est une application Android. Elle fait tourner **la chaîne figée sur le téléphone**, sans connexion et sans aucun nouvel entraînement ni réglage. Détails complets : [mobile/README.md](mobile/README.md).

- **Portage.**
  - YOLOv8n est exporté en ONNX et lancé par ONNX Runtime.
  - La segmentation est portée en Kotlin avec OpenCV 5.0.0, la même version que sur le PC.
  - HOG et SVM sont réécrits en Kotlin et donnent les mêmes résultats que scikit (identiques au bit près pour HOG, scores à 3e-14 près pour le SVM).
  - Les règles de reconstruction (types, S1, S2) sont aussi portées.
  - Aucun fichier figé n'a changé : le gel est vérifié avant et après l'export (`mobile/outils/exporter_modeles.py`).
- **Écrans** :
  - bienvenue, avec une animation qui résume la chaîne ;
  - accueil : photo, galerie et les 4 exemples du dashboard ;
  - caméra ;
  - résultat avec les étapes (plaque rognée, segmentation, caractères 20 × 20, texte et type).
- **Installation.**
  - Le fichier `PlaqueScan.apk` (49 Mo, Android 8.0 ou plus, processeur arm64) est publié dans une *Release* GitHub ; il suffit de l'ouvrir sur le téléphone.
  - Téléphone branché en USB : `mobile\installer_apk.bat` construit l'APK et l'installe. Il faut le JDK 17 et le SDK Android.
  - Testé sur Samsung Galaxy A52 (Android 14) et Galaxy A35 (Android 17).
- **Parité PC / téléphone**, sur 214 images de validation (aucune image de test), Galaxy A52 :

| Contrôle | Résultat |
|---|---|
| Boîtes YOLO identiques au pixel près | 225 / 225 |
| Texte identique à la chaîne figée du PC | 180 / 225 |
| Texte identique au PC quand Intel IPP est désactivé | **224 / 225** |
| Plaques justes, images étiquetées (PC / téléphone) | 26 / 144 et **27 / 144** |

**Version 1.2 (gel v2, section 8.10)**, parité refaite sur le Galaxy A35 avec le même lot : texte identique 180 / 225 (224 / 225 sans IPP, le même seul écart qu'avant) ; plaques justes 27 / 144 sur le PC et **28 / 144** sur le téléphone.

Sur Windows, OpenCV agrandit les petites plaques à 93 px avec Intel IPP, qui arrondit autrement que le téléphone (±1 niveau de gris). CLAHE amplifie ensuite cet écart, et Otsu bascule quelques pixels. Avec IPP désactivé sur le PC, le téléphone lit le même texte sur 224 plaques sur 225 : le portage est exact. Les écarts ne changent pas la précision : les 26/144 du PC sont exactement les scores de validation officiels.

- **Temps de lecture** : environ **130 ms par image** en médiane sur le Galaxy A52, YOLO compris (build de test). Le PC met 81 ms sur le même lot.

# Résumé du projet : détection et reconnaissance de plaques d'immatriculation

**Sujet 6 : License Plate Detection and Recognition (Image)**
Module **Vision Artificielle**, Prof. **Houda Orchi**, EMSI, **2026-2027**
Binôme : **Chouaib Iktache**, **Salah-Eddine Haitam**

## Objectif

Détecter les plaques d'immatriculation de tout pays sur une photo, puis lire leur texte. Le système lit deux familles de plaques :
- les plaques **latines** (chiffres et lettres latines) ;
- les plaques **marocaines** : « numéro | lettre arabe | région » et plaques provisoires « WW ».

## Méthode (4 phases)

1. **Prétraitement** : l'image est réduite en 320 × 320 sans déformation. Ce format sert **uniquement à YOLO** : la boîte trouvée est remise à l'échelle et la plaque est rognée dans l'image d'origine. On applique ensuite une ouverture et une fermeture morphologiques.
2. **Extraction**
   - Détection par **YOLOv8-nano sur CPU** (40 époques, 33,5 min).
   - Segmentation des caractères par **contours OpenCV** : CLAHE, puis Otsu, ouverture/fermeture, contours et filtres de taille.
   - Les plaques penchées sont redressées par cisaillement.
3. **Apprentissage** : **K-NN et SVM, sur pixels bruts et sur HOG**. Ils sont entraînés sur des caractères **synthétiques** (43 classes, dont 6 lettres arabes et la barre « | »).
4. **Reconnaissance**
   - Le type de plaque est déduit de sa structure.
   - Chaque caractère est relu parmi les classes possibles pour ce type.
   - Les confusions 0/O, 1/I, 8/B sont corrigées d'après la position du caractère.

Tous les réglages ont été choisis sur la **validation**. La chaîne a ensuite été **figée** (empreintes SHA-256 du code et des modèles), puis évaluée **une seule fois** sur les tests.

## Résultats finaux (test)

Entre crochets : intervalle de confiance à 95 %.

| Étape | Test | Score |
|---|---|---|
| Détection | Plaques latines (46 images) | mAP@0.5 = **0,880** [0,766 ; 0,970] |
| | Plaques latines sans les 3 doublons trouvés à l'audit (43 images) | mAP@0.5 = **0,863** [0,738 ; 0,967] |
| | Plaques marocaines (65 images) | mAP@0.5 = **0,972** [0,931 ; 1,000] ; rappel 0,966 |
| Caractères | Vrais caractères du test, modèle SVM + HOG | **0,860 ± 0,011** (toutes classes) [0,843 ; 0,876] ; **0,903 ± 0,003** (classes latines) [0,888 ; 0,916], sur 3 graines |
| Plaque complète, latines | Test complet (733 plaques) | **20,9 %** exactes [18,1 ; 24,0] ; CER 0,496 |
| | Plaques vietnamiennes d'une ligne (textes fiables, 291) | **48,1 %** exactes [42,4 ; 53,8] ; CER 0,139 |
| | 82 plaques vérifiées à la main | **29,3 %** exactes [20,5 ; 39,9] ; CER 0,328 |
| Plaque complète, marocaines | Test (53 plaques) | **pas de score** : textes du test non annotés (52/53 plaques détectées) |
| | Validation (35 plaques uniques) | 17,5 % exactes [6,1 ; 30,9] ; CER 0,494 (**score optimiste**, réglages faits dessus) |
| Temps | Chaîne complète, CPU | **45 ms par image** en moyenne |

Comparaison des 4 classifieurs sur les vrais caractères du test (moyenne sur 3 graines, toutes classes) :
- K-NN + pixels : 0,755 ;
- K-NN + HOG : 0,778 ;
- SVM + pixels : 0,826 ;
- **SVM + HOG : 0,860**.

Les scores du test sont proches de ceux de la validation : les réglages ne sont pas sur-ajustés.

## Qualité des données : quatre pièges corrigés, un cinquième mesuré à l'audit

- **Fuite train/test dans la base marocaine** : il n'y a que 434 photos d'origine, chacune copiée 6 fois avec une retouche, et les copies étaient réparties entre train et test. Nous avons découpé **par groupe de photos**.
- **Rafales** : la même voiture est souvent photographiée à quelques secondes d'écart. Les photos prises à moins de 15 s d'écart sont regroupées.
- **Doublons Kaggle** : 433 fichiers pour **299 images différentes**. Le découpage a été fait par image unique, repérée par l'empreinte MD5 des fichiers (302 images). L'**audit final** a comparé les pixels eux-mêmes et une empreinte visuelle (dHash) : **3 images du test ont une jumelle en train ou en val**. Sans elles, le modèle figé obtient mAP@0.5 = 0,863 au lieu de 0,880 sur les plaques latines, un écart bien plus petit que la marge.
- **Textes Hugging Face faux** : sur 100 plaques vérifiées à la main, **40 % des textes lisibles sont faux**. Les scores sur toutes les plaques HF sont donc une borne basse. C'est pourquoi nous donnons aussi le score sur les plaques vérifiées.

## Choix retenus et essais abandonnés

- **Retenus** :
  - segmentation : redressement par **cisaillement**, découpage en 2 lignes seulement s'il y a une vraie bande vide, recollage des caractères cassés ;
  - classifieur : **SVM + HOG**, avec 1/3 de « 1 » et de « 4 » dessinés à la main ;
  - reconstruction : type de plaque d'après sa structure ;
  - plaques marocaines : reconnaissance de la structure sans barres (**S1**) et recoupe des « WW » (**S2**).
- **Abandonnés**, parce qu'ils faisaient moins bien sur la validation :
  - redressement par **rotation** : les traits verticaux penchent ;
  - récupération des caractères collés au cadre (**B**) : faux « 1 » ;
  - récupération des traits fins (**S1-bis**) : CER en hausse ;
  - angle d'après les bords de la plaque (**S3**) : trop de plaques latines prises pour marocaines ;
  - un seuil de S1 sur-ajusté sur une seule photo.

## Limites

- **La segmentation est la 1re cause d'échec** : elle explique 62 % des plaques ratées du test. Elle échoue surtout sur les plaques à 2 lignes, les caractères collés au cadre et les plaques penchées.
- **Petites plaques** : sous 30 px de large, les plaques sont illisibles.
- **Barres « | » marocaines pâles** : elles sont cassées par la binarisation. De plus, « | », « 1 » et أ se ressemblent.
- **Plaques sombres** : elles n'ont pas été traitées.
- **Alphabets non gérés** : chinois, persan, chiffres arabes orientaux, et lettres arabes autres que les 6 codées.
- **Série marocaine W18** : aucun exemple annoté.
- **Plaques WW** : seulement 9 photos de 3 voitures dans la validation ; la règle WW n'est donc pas prouvée en général.
- **Pas de score de lecture sur le test marocain** : ses textes n'ont pas été annotés à temps.

## Perspectives

- **OCR de bout en bout (type CRNN + CTC)** : il lit la plaque entière sans segmentation et supprimerait donc la 1re cause d'échec.
- **Nouvelles plaques marocaines (2027)** : elles ajoutent une lettre latine et « MA ». Il faudra un 4e type de plaque, et la lettre latine aidera à vérifier la lettre arabe.
- **Plus de plaques marocaines annotées** : le score marocain deviendrait fiable, et le classifieur pourrait apprendre sur de vraies lettres arabes.

## Livrables

- Code : `src/`.
- Notebook exécuté : `notebooks/projet_plaques.ipynb`.
- Dashboard Streamlit : `app/app.py`, avec 3 pages (Démo, Résultats, Erreurs) ; il se lance aussi avec `docker compose up`.
- **Application Android PlaqueScan** (`mobile/`) : la chaîne figée, portée en Kotlin, lit les plaques sur le téléphone, sans connexion, en environ 130 ms par image (Galaxy A52). Sur 214 images de validation, elle trouve les mêmes boîtes que le PC et atteint la même précision de lecture (27/144 plaques justes contre 26/144) ; détails dans `mobile/README.md`.
- Documents : `README.md` (détails et tous les chiffres) et `REPARTITION.md`.

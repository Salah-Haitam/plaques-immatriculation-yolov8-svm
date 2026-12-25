"""
preprocessing.py — PHASE 1 : Prétraitement
(responsable : Chouaib Iktache)

Contenu :
  A. Redimensionnement 320x320 pour YOLO (+ retour aux coordonnées d'origine)
  B. Opérations morphologiques : ouverture et fermeture
  C. Conversion des annotations Kaggle (XML Pascal VOC) vers le format YOLO
  D. Construction de la base fusionnée (Kaggle + Maroc) avec 1 classe "plate"
"""
import csv
import hashlib
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src import config

# ===========================================================================
# A. Redimensionnement 320 x 320
# ===========================================================================
# Pourquoi des bandes grises ("letterbox") au lieu d'écraser l'image ?
# Une photo 600x300 écrasée en 320x320 rendrait les voitures toutes hautes
# et maigres. On réduit donc l'image en GARDANT ses proportions, puis on
# complète avec des bandes grises, comme un film large vu sur une télé carrée.
# C'est aussi exactement ce que fait YOLO pendant son entraînement.

def redimensionner_320(image, taille=config.IMG_SIZE):
    """Réduit l'image en taille x taille sans la déformer.

    Retourne :
      - l'image 320x320
      - infos = (echelle, decalage_x, decalage_y), nécessaires pour remettre
        plus tard les boîtes dans l'image d'origine.
    """
    h, w = image.shape[:2]
    echelle = min(taille / w, taille / h)              # facteur de réduction
    nw, nh = round(w * echelle), round(h * echelle)    # nouvelle taille
    reduite = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)

    # On centre l'image réduite sur un fond gris
    dx, dy = (taille - nw) // 2, (taille - nh) // 2
    if image.ndim == 3:
        fond = np.full((taille, taille, image.shape[2]), config.COULEUR_BANDES, dtype=image.dtype)
    else:
        fond = np.full((taille, taille), config.COULEUR_BANDES, dtype=image.dtype)
    fond[dy:dy + nh, dx:dx + nw] = reduite
    return fond, (echelle, dx, dy)


def boite_vers_originale(boite_320, infos, taille_originale):
    """Remet une boîte trouvée dans l'image 320x320 à l'échelle de l'ORIGINALE.

    C'est indispensable : certaines plaques ne font que ~10 px de large dans
    la photo d'origine. On rogne donc la plaque dans l'original, jamais dans
    l'image 320x320 (où elle ne ferait plus que 5 px).
    """
    echelle, dx, dy = infos
    h, w = taille_originale
    x1, y1, x2, y2 = boite_320
    # 1) on enlève les bandes grises  2) on divise par le facteur de réduction
    x1, x2 = (x1 - dx) / echelle, (x2 - dx) / echelle
    y1, y2 = (y1 - dy) / echelle, (y2 - dy) / echelle
    # On reste à l'intérieur de l'image
    x1, x2 = int(max(0, np.floor(x1))), int(min(w, np.ceil(x2)))
    y1, y2 = int(max(0, np.floor(y1))), int(min(h, np.ceil(y2)))
    return x1, y1, x2, y2


# ===========================================================================
# B. Opérations morphologiques
# ===========================================================================
# On travaille sur une image binaire (noir/blanc) où les caractères sont en
# BLANC. Le "noyau" est un petit carré (2x2 pixels, choisi après essais
# visuels : 3x3 cassait les traits fins) qui glisse sur l'image.
#   - Ouverture = érosion puis dilatation : efface les petites taches
#     (vis, points, poussières) comme une gomme fine.
#   - Fermeture = dilatation puis érosion : rebouche les petits trous et
#     recolle un caractère cassé en deux, comme un coup de colle.

HAUTEUR_PLAQUE = 80    # toutes les plaques rognées sont mises à 80 px de haut


def normaliser_hauteur(plaque, hauteur=HAUTEUR_PLAQUE):
    """Agrandit (ou réduit) la plaque rognée à une hauteur fixe.

    Une plaque peut faire 14 px ou 200 px de haut. Si on applique le même
    noyau 3x3 aux deux, il est énorme pour la petite et minuscule pour la
    grande. En ramenant toutes les plaques à 80 px de haut (largeur
    proportionnelle), un seul réglage convient à toutes.
    """
    h, w = plaque.shape[:2]
    nw = max(1, round(w * hauteur / h))
    interpolation = cv2.INTER_CUBIC if h < hauteur else cv2.INTER_AREA
    return cv2.resize(plaque, (nw, hauteur), interpolation=interpolation)


def binariser_otsu(gris):
    """Seuillage d'Otsu : choisit automatiquement le seuil noir/blanc.

    Les plaques ont soit du texte foncé sur fond clair (cas le plus courant),
    soit du texte clair sur fond foncé. On veut TOUJOURS des caractères
    blancs.
    Pour savoir de quelle couleur est le fond, on regarde seulement le CENTRE
    de la plaque (les bords contiennent souvent la carrosserie). Le fond y
    occupe la plus grande surface : s'il y a plus de blanc que de noir au
    centre, le fond est blanc, donc on inverse.
    """
    _, binaire = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binaire.shape
    centre = binaire[int(0.2 * h):int(0.8 * h), int(0.1 * w):int(0.9 * w)]
    if np.mean(centre) > 127:           # fond blanc au centre -> on inverse
        binaire = cv2.bitwise_not(binaire)
    return binaire


def ouverture(binaire, taille_noyau=(2, 2)):
    """Érosion puis dilatation : enlève les petits points isolés."""
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, taille_noyau)
    return cv2.morphologyEx(binaire, cv2.MORPH_OPEN, noyau)


def fermeture(binaire, taille_noyau=(2, 2)):
    """Dilatation puis érosion : recolle les morceaux de caractères."""
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, taille_noyau)
    return cv2.morphologyEx(binaire, cv2.MORPH_CLOSE, noyau)


# ===========================================================================
# C. Conversion Pascal VOC (Kaggle) -> YOLO
# ===========================================================================
# Pascal VOC donne la boîte en pixels : (xmin, ymin, xmax, ymax).
# YOLO veut : classe  x_centre  y_centre  largeur  hauteur, le tout divisé
# par la taille de l'image (donc entre 0 et 1).
# Exemple : image 500x268, boîte (226,125)-(419,173)
#   -> x_centre = (226+419)/2/500 = 0.645 ; largeur = (419-226)/500 = 0.386

def voc_vers_yolo(chemin_xml):
    """Lit un XML Pascal VOC et retourne (nom_image, lignes au format YOLO)."""
    racine = ET.parse(chemin_xml).getroot()
    nom_image = racine.find("filename").text
    w = int(racine.find("size/width").text)
    h = int(racine.find("size/height").text)
    lignes = []
    for obj in racine.findall("object"):
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        # On garde la boîte à l'intérieur de l'image
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue                       # boîte vide : on l'ignore
        xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        # Une seule classe dans tout le projet : 0 = "plate"
        lignes.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return nom_image, lignes


def decouper(liste, proportions=config.SPLIT, seed=config.SEED):
    """Mélange une liste (toujours de la même façon) et la coupe en 3."""
    liste = sorted(liste)                  # point de départ identique
    random.Random(seed).shuffle(liste)
    n = len(liste)
    n_train = round(proportions[0] * n)
    n_val = round(proportions[1] * n)
    return {"train": liste[:n_train],
            "val": liste[n_train:n_train + n_val],
            "test": liste[n_train + n_val:]}


def grouper_doublons_kaggle(dossier=config.KAGGLE_DIR):
    """Regroupe les images Kaggle STRICTEMENT identiques (même empreinte MD5).

    Constat : la base Kaggle contient 433 fichiers mais seulement 302 images
    différentes. La même photo a été annotée 2 à 5 fois, sous des noms
    différents (ex. Cars0.png = Cars147.png), avec des boîtes légèrement
    différentes. L'empreinte MD5 est comme une empreinte digitale du fichier :
    deux fichiers identiques ont la même.
    Retourne une liste de groupes, chaque groupe = liste de noms de XML.
    """
    groupes = defaultdict(list)
    for xml in sorted((Path(dossier) / "annotations").glob("*.xml")):
        nom_image = ET.parse(xml).getroot().find("filename").text
        empreinte = hashlib.md5((Path(dossier) / "images" / nom_image).read_bytes()).hexdigest()
        groupes[empreinte].append(xml.name)
    return [sorted(g) for g in groupes.values()]


def decouper_kaggle(groupes_doublons, seed=config.SEED):
    """Découpe 70/15/15 PAR IMAGE UNIQUE (et non par fichier).

    - train : tous les exemplaires d'un doublon si config.KAGGLE_DOUBLONS_EN_TRAIN
      est True (modèle actuel), sinon un seul (choix pour un réentraînement) ;
    - val / test : un seul exemplaire, pour ne pas compter deux fois la même
      image dans les scores.
    """
    par_cle = {g[0]: g for g in groupes_doublons}
    split_uniques = decouper(list(par_cle), seed=seed)
    if config.KAGGLE_DOUBLONS_EN_TRAIN:
        train = [x for cle in split_uniques["train"] for x in par_cle[cle]]
    else:
        train = sorted(split_uniques["train"])
    return {"train": train,
            "val": sorted(split_uniques["val"]),
            "test": sorted(split_uniques["test"])}


# ===========================================================================
# D. Base marocaine : regroupement des copies d'une même photo
# ===========================================================================
# Constat de l'exploration : la base Roboflow ne contient AUCUNE photo
# d'origine, seulement 6 copies retouchées de chacune des 434 photos :
#   contrast, noise, shear (cisaillement), trans (décalage),
#   flip (miroir), flip_vert (à l'envers).
# Et les copies d'une même photo sont réparties entre train, valid et test :
# YOLO serait évalué sur des photos qu'il a déjà vues (= triche involontaire).
# Solution, en 2 niveaux :
#  1) on regroupe les copies par photo d'origine ;
#  2) on regroupe aussi les photos prises en RAFALE : l'auteur a souvent pris
#     la même voiture 2 ou 3 fois à 1-5 secondes d'écart (le nom du fichier
#     contient l'heure, ex. 20200614_130313 = 13h03min13s). Deux photos à
#     moins de 15 s d'écart vont dans le même groupe.
# Puis on découpe PAR GROUPE : une voiture et toutes ses copies restent dans
# un seul split. (Un groupe peut contenir plusieurs voitures voisines : ce
# n'est pas grave, l'important est de ne jamais couper une même voiture.)
ECART_RAFALE_S = 15   # 10 s laissait passer une paire douteuse à 11 s

TYPES_COPIES = ("contrast", "noise", "shear", "trans", "flip", "flip_vert")
_MOTIF = re.compile(r"^(?P<base>.+)_(?P<type>contrast|flip_vert|flip|shear|noise|trans)_jpg\.rf\.[0-9a-f]+\.jpg$")

# Copies gardées pour l'entraînement, par ordre de préférence.
# On écarte "flip" (texte en miroir) et "flip_vert" (image à l'envers) :
# ces situations n'existent pas dans la réalité.
COPIES_TRAIN = ("contrast", "noise", "shear", "trans")
# Pour val/test : UNE seule copie par photo, la plus proche de l'original.
COPIES_EVAL = ("contrast", "noise", "trans", "shear")


def grouper_maroc(dossier=config.MAROC_DIR):
    """Retourne {photo_origine: {type_copie: chemin_image}}."""
    groupes = defaultdict(dict)
    for chemin in sorted(Path(dossier).glob("*/images/*.jpg")):
        m = _MOTIF.match(chemin.name)
        if m is None:
            raise ValueError(f"Nom inattendu : {chemin.name}")
        groupes[m["base"]][m["type"]] = chemin
    return dict(groupes)


def _heure_photo(base):
    """'20200614_130313' -> date et heure de la photo."""
    m = re.match(r"(\d{8})_(\d{6})", base)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def grouper_rafales(bases, ecart_s=ECART_RAFALE_S):
    """Regroupe les photos prises à moins de `ecart_s` secondes d'écart."""
    rafales, precedente = [], None
    for base in sorted(bases, key=lambda b: (_heure_photo(b), b)):
        t = _heure_photo(base)
        if precedente is None or (t - precedente).total_seconds() > ecart_s:
            rafales.append([])                 # nouvelle rafale
        rafales[-1].append(base)
        precedente = t
    return rafales


def decouper_par_groupes(groupes_photos, proportions=config.SPLIT, seed=config.SEED):
    """Mélange les groupes puis les répartit pour viser 70/15/15 en PHOTOS.

    On remplit d'abord le train jusqu'à 70 % des photos, puis la validation
    jusqu'à 15 %, le reste va au test.
    """
    groupes_photos = sorted(groupes_photos)
    random.Random(seed).shuffle(groupes_photos)
    total = sum(len(g) for g in groupes_photos)
    seuils = (proportions[0] * total, (proportions[0] + proportions[1]) * total)
    resultat = {"train": [], "val": [], "test": []}
    cumul = 0
    for g in groupes_photos:
        s = "train" if cumul < seuils[0] else ("val" if cumul < seuils[1] else "test")
        resultat[s].extend(g)
        cumul += len(g)
    return resultat


def choisir_copies_maroc(groupes, max_train=config.MAX_IMAGES_MAROC, seed=config.SEED):
    """Découpe PAR RAFALE puis choisit les copies à utiliser dans chaque split."""
    split_photos = decouper_par_groupes(grouper_rafales(groupes), seed=seed)
    choix = {"train": [], "val": [], "test": []}

    # val / test : une copie par photo
    for s in ("val", "test"):
        for base in split_photos[s]:
            for t in COPIES_EVAL:
                if t in groupes[base]:
                    choix[s].append((base, t, groupes[base][t]))
                    break

    # train : on prend d'abord 1 copie de chaque photo, puis une 2e, etc.,
    # jusqu'au plafond (pour ne pas écraser les 433 images Kaggle)
    for t in COPIES_TRAIN:
        for base in split_photos["train"]:
            if len(choix["train"]) >= max_train:
                break
            if t in groupes[base]:
                choix["train"].append((base, t, groupes[base][t]))
    return split_photos, choix


# ===========================================================================
# E. Construction de la base fusionnée pour YOLO
# ===========================================================================
def construire_base_yolo(sortie=config.YOLO_DATASET_DIR):
    """Crée data/yolo_dataset/ avec images/ et labels/ pour train, val, test.

    Les noms commencent par "kg_" (Kaggle, plaques latines) ou "ma_" (Maroc),
    pour pouvoir calculer des scores séparés ensuite.
    Un fichier manifest.csv garde la trace de l'origine de chaque image.
    """
    sortie = Path(sortie)
    if sortie.exists():
        shutil.rmtree(sortie)                  # on repart de zéro
    for s in ("train", "val", "test"):
        (sortie / "images" / s).mkdir(parents=True)
        (sortie / "labels" / s).mkdir(parents=True)
    manifeste = []

    # --- Kaggle : conversion VOC -> YOLO puis découpage 70/15/15 par image unique ---
    for s, noms in decouper_kaggle(grouper_doublons_kaggle()).items():
        for nom_xml in noms:
            nom_image, lignes = voc_vers_yolo(config.KAGGLE_DIR / "annotations" / nom_xml)
            dest = "kg_" + Path(nom_image).stem
            shutil.copy(config.KAGGLE_DIR / "images" / nom_image, sortie / "images" / s / (dest + Path(nom_image).suffix))
            (sortie / "labels" / s / (dest + ".txt")).write_text("\n".join(lignes))
            manifeste.append({"fichier": dest, "source": "kaggle", "split": s,
                              "origine": nom_image, "copie": "", "nb_plaques": len(lignes)})

    # --- Maroc : découpage par photo d'origine ---
    _, choix = choisir_copies_maroc(grouper_maroc())
    for s, elements in choix.items():
        for base, t, chemin in elements:
            dest = f"ma_{base}_{t}"
            label = chemin.parent.parent / "labels" / (chemin.stem + ".txt")
            lignes = [l for l in label.read_text().splitlines() if l.strip()]
            # la classe marocaine "LP" (0) devient "plate" (0) : rien à changer
            lignes = ["0 " + " ".join(l.split()[1:]) for l in lignes]
            shutil.copy(chemin, sortie / "images" / s / (dest + ".jpg"))
            (sortie / "labels" / s / (dest + ".txt")).write_text("\n".join(lignes))
            manifeste.append({"fichier": dest, "source": "maroc", "split": s,
                              "origine": base, "copie": t, "nb_plaques": len(lignes)})

    # --- Fichier de configuration lu par YOLO ---
    (sortie / "data.yaml").write_text(
        f"path: {sortie.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames: ['plate']\n", encoding="utf-8")

    with open(sortie / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifeste[0]))
        w.writeheader()
        w.writerows(manifeste)
    return manifeste


if __name__ == "__main__":
    config.fixer_seeds()
    m = construire_base_yolo()
    print(f"{len(m)} images écrites dans {config.YOLO_DATASET_DIR}")

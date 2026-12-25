"""
features.py — PHASE 3a : Caractères synthétiques et descripteurs
(responsable : Salah-Eddine Haitam)

Contenu :
  A. Génération de caractères synthétiques (on n'a pas de base de caractères
     découpés et étiquetés : on les FABRIQUE en écrivant chaque caractère
     avec des polices proches de celles des plaques, puis en l'abîmant un peu
     pour qu'il ressemble à un vrai caractère photographié).
  B. Descripteurs : pixels bruts et HOG.

Classes (43) : 0-9, A-Z, les 6 lettres arabes codées (أ ب د هـ و ط) et la
barre séparatrice "|" des plaques marocaines.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import config
from src.segmentation import normaliser_caractere

POLICES_DIR = Path("C:/Windows/Fonts") if Path("C:/Windows/Fonts").exists() else Path("/usr/share/fonts")

# Polices pour les chiffres et lettres latines : proches des plaques
# (Bahnschrift ressemble à la police DIN des plaques européennes).
POLICES_LATINES = ["bahnschrift.ttf", "arialbd.ttf", "ARIALNB.TTF", "ARIALN.TTF", "framd.ttf",
                   "FRAMDCN.TTF", "GOTHICB.TTF", "DUBAI-BOLD.TTF", "DUBAI-MEDIUM.TTF",
                   "verdanab.ttf", "tahomabd.ttf", "consolab.ttf", "segoeuib.ttf", "impact.ttf"]
# Polices qui contiennent les lettres arabes (vérifié : pas de rectangle vide)
POLICES_ARABES = ["tahoma.ttf", "tahomabd.ttf", "arial.ttf", "arialbd.ttf", "segoeui.ttf",
                  "segoeuib.ttf", "micross.ttf", "DUBAI-REGULAR.TTF", "DUBAI-MEDIUM.TTF", "DUBAI-BOLD.TTF"]

# Lettres arabes : code latin -> caractère à dessiner.
# هـ est dessiné sous sa forme "début de mot" (U+FEEB), comme sur les plaques.
GLYPHES_ARABES = {"A": "\u0623", "B": "\u0628", "D": "\u062F", "H": "\uFEEB", "W": "\u0648", "T": "\u0637"}

CHIFFRES = list("0123456789")
LETTRES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
# Nom des classes : les lettres arabes sont notées "ar_A", "ar_B"... pour ne
# pas les confondre avec les lettres latines A, B...
CLASSES = CHIFFRES + LETTRES + [f"ar_{c}" for c in GLYPHES_ARABES] + ["|"]


def classe_vers_texte(classe):
    """'ar_B' -> 'B' (code de saisie) ; '7' -> '7' ; '|' -> '|'."""
    return classe[3:] if classe.startswith("ar_") else classe


# ===========================================================================
# A. Génération
# ===========================================================================
def _dessiner(texte, police, taille=72):
    """Écrit le caractère en blanc sur fond noir, et rogne autour de l'encre."""
    font = ImageFont.truetype(str(POLICES_DIR / police), taille)
    img = Image.new("L", (3 * taille, 3 * taille), 0)
    ImageDraw.Draw(img).text((taille // 2, taille // 2), texte, font=font, fill=255)
    a = np.array(img)
    ys, xs = np.where(a > 0)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _barre(rng, hauteur=56):
    """Barre séparatrice "|" : un rectangle fin (largeur 6 à 16 % de la hauteur)."""
    largeur = max(2, int(round(hauteur * rng.uniform(0.06, 0.16))))
    return np.full((hauteur, largeur), 255, np.uint8)


def _un_sans_pied(rng, hauteur=72):
    """« 1 » dessiné à la main : un trait vertical avec un petit crochet en
    haut à gauche, SANS pied. C'est le « 1 » des plaques vietnamiennes et de
    beaucoup de plaques européennes (nos polices ont souvent un pied)."""
    H = hauteur
    e = max(3, int(round(H * rng.uniform(0.10, 0.18))))         # épaisseur du trait
    img = np.zeros((H + 2 * e, H + 2 * e), np.uint8)
    xc, haut, bas = H // 2 + e, e, H + e
    cv2.line(img, (xc, haut), (xc, bas), 255, e, cv2.LINE_AA)
    longueur = H * rng.uniform(0.0, 0.35)                        # 0 = trait tout droit
    if longueur > e:
        angle = np.deg2rad(rng.uniform(20, 55))                  # crochet vers le bas à gauche
        x2, y2 = int(xc - longueur * np.cos(angle)), int(haut + longueur * np.sin(angle))
        cv2.line(img, (xc, haut), (x2, y2), 255, max(2, int(e * rng.uniform(0.7, 1.0))), cv2.LINE_AA)
    ys, xs = np.where(img > 127)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _quatre_ouvert(rng, hauteur=72):
    """« 4 » à sommet ouvert dessiné à la main : le trait de gauche ne rejoint
    pas le trait vertical en haut (police des plaques vietnamiennes)."""
    H = hauteur
    W = int(H * rng.uniform(0.50, 0.70))
    e = max(3, int(round(H * rng.uniform(0.10, 0.17))))
    img = np.zeros((H + 2 * e, W + 2 * e), np.uint8)
    o = e                                                        # décalage (marge)
    y_barre = int(H * rng.uniform(0.60, 0.75)) + o
    x_vert = int(W * rng.uniform(0.62, 0.80)) + o
    y_haut_vert = int(H * rng.uniform(0.25, 0.50)) + o            # le trait vertical peut commencer plus bas
    x_gauche_haut = int(W * rng.uniform(0.12, 0.35)) + o         # haut du trait de gauche (penché)
    cv2.line(img, (x_vert, y_haut_vert), (x_vert, H + o), 255, e, cv2.LINE_AA)
    cv2.line(img, (x_gauche_haut, o), (o, y_barre), 255, e, cv2.LINE_AA)
    cv2.line(img, (o, y_barre), (W + o, y_barre), 255, e, cv2.LINE_AA)
    ys, xs = np.where(img > 127)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# Variantes dessinées à la main (proposition 2 validée par le binôme)
VARIANTES = {"1": _un_sans_pied, "4": _quatre_ouvert}


def _abimer(car, rng):
    """Augmentations : comme si le caractère avait été photographié.

    - étirement horizontal (polices étroites, images Roboflow étirées)
    - rotation de -10° à +10° (plaque un peu penchée)
    - perte de résolution (petites plaques agrandies)
    - flou + bruit (mise au point, capteur)
    - épaisseur du trait (érosion / dilatation)
    - décalage (la boîte du caractère n'est pas toujours centrée pile)
    """
    # 1. Mise à une hauteur d'environ 56 px (comme un caractère sur une plaque de 80 px)
    h = 56
    w = max(2, int(round(car.shape[1] * h / car.shape[0] * rng.uniform(0.75, 1.15))))
    car = cv2.resize(car, (w, h), interpolation=cv2.INTER_AREA)
    # 2. Marge noire puis rotation
    car = cv2.copyMakeBorder(car, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=0)
    H, W = car.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-10, 10), 1.0)
    car = cv2.warpAffine(car, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    # 3. Perte de résolution : on réduit (hauteur 14 à 56 px) puis on ré-agrandit
    f = rng.uniform(14, 56) / 56
    if f < 0.95:
        petit = cv2.resize(car, (max(1, int(W * f)), max(1, int(H * f))), interpolation=cv2.INTER_AREA)
        car = cv2.resize(petit, (W, H), interpolation=cv2.INTER_LINEAR)
    # 4. Flou et bruit
    sigma = rng.uniform(0, 1.5)
    if sigma > 0.3:
        car = cv2.GaussianBlur(car, (0, 0), sigma)
    car = np.clip(car.astype(np.float32) + rng.normal(0, rng.uniform(0, 25), car.shape), 0, 255).astype(np.uint8)
    # 5. Binarisation (comme sur la plaque) puis épaisseur du trait
    _, car = cv2.threshold(car, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = rng.integers(-1, 2)          # -1 : plus fin, 0 : inchangé, +1 : plus épais
    noyau = np.ones((3, 3), np.uint8)
    if k < 0:
        fin = cv2.erode(car, noyau)
        car = fin if fin.sum() > 0.3 * car.sum() else car     # on ne fait pas disparaître le caractère
    elif k > 0:
        car = cv2.dilate(car, noyau)
    # 6. Boîte autour de toute l'encre (le point d'un ب reste avec sa lettre)
    ys, xs = np.where(car > 0)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # 7. Décalage : 0 à 3 px de marge en plus d'un côté ou de l'autre
    d = rng.integers(0, 4, size=4)
    y0, x0 = max(0, y0 - d[0]), max(0, x0 - d[1])
    y1, x1 = min(car.shape[0], y1 + d[2]), min(car.shape[1], x1 + d[3])
    return normaliser_caractere(car[y0:y1, x0:x1])


def generer_caracteres(n_par_classe=config.IMAGES_PAR_CLASSE, seed=config.SEED,
                       part_variantes=config.PART_VARIANTES_1_4):
    """Fabrique n_par_classe images 20x20 par classe.

    part_variantes : pour les classes "1" et "4", part des images remplacées
    par les variantes dessinées à la main (« 1 » sans pied, « 4 » ouvert).
    Le nombre d'images par classe ne change pas (classes équilibrées).
    Avec part_variantes = 0, on retrouve exactement le jeu de la version 1.
    Retourne X (N, 20, 20) uint8, y (N,) noms de classes, polices (N,)."""
    rng = np.random.default_rng(seed)
    X, y, polices = [], [], []
    for classe in CLASSES:
        if classe == "|":
            liste = ["(barre)"]
        elif classe.startswith("ar_"):
            liste = POLICES_ARABES
        else:
            liste = POLICES_LATINES
        texte = GLYPHES_ARABES.get(classe[3:], None) if classe.startswith("ar_") else classe
        n_variantes = int(round(part_variantes * n_par_classe)) if classe in VARIANTES else 0
        k = 0
        while k < n_par_classe:
            police = liste[k % len(liste)]                  # on fait tourner les polices
            if k >= n_par_classe - n_variantes:             # les dernières images : variantes
                police = "(dessin)"
                brut = VARIANTES[classe](rng)
            else:
                brut = _barre(rng) if classe == "|" else _dessiner(texte, police)
            car = _abimer(brut, rng)
            if car is None:
                continue
            X.append(car)
            y.append(classe)
            polices.append(police)
            k += 1
    return np.array(X), np.array(y), np.array(polices)


# ===========================================================================
# B. Descripteurs
# ===========================================================================
def descripteur_pixels(images):
    """Pixels bruts : l'image 20x20 "dépliée" en 400 nombres entre 0 et 1."""
    images = np.asarray(images, dtype=np.float32)
    return images.reshape(len(images), -1) / 255.0


def descripteur_hog(images):
    """HOG (Histogramme des Gradients Orientés).

    Idée : au lieu de regarder chaque pixel, on regarde dans quelle DIRECTION
    vont les bords, par petits carrés de 5x5 pixels. Un "1" a surtout des
    bords verticaux, un "0" des bords dans toutes les directions...
    C'est un peu comme décrire une lettre par ses traits plutôt que par ses
    points d'encre : un léger décalage ou un trait plus épais change peu la
    description.
    Réglages : 9 directions, cellules 5x5 px, blocs 2x2 cellules -> 324 nombres.
    """
    from skimage.feature import hog
    return np.array([hog(im, orientations=9, pixels_per_cell=(5, 5), cells_per_block=(2, 2),
                         block_norm="L2-Hys") for im in images], dtype=np.float32)


DESCRIPTEURS = {"pixels": descripteur_pixels, "hog": descripteur_hog}


def sauver_jeu(X, y, polices, chemin=config.DATA_DIR / "caracteres_synthetiques.npz"):
    np.savez_compressed(chemin, X=X, y=y, polices=polices)
    return chemin


def charger_jeu(chemin=config.DATA_DIR / "caracteres_synthetiques.npz"):
    d = np.load(chemin, allow_pickle=False)
    return d["X"], d["y"], d["polices"]

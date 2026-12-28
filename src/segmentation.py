"""
segmentation.py — PHASE 2b : Segmentation des caractères par contours OpenCV
(responsable : Chouaib Iktache)

Idée : sur une plaque binarisée (caractères en BLANC, fond NOIR), chaque
caractère forme une "tache" blanche. findContours trouve le contour de chaque
tache, et on garde seulement les taches qui ont la taille et la forme d'un
caractère.

Étapes (une fonction par étape, pour pouvoir les montrer une par une) :
  1. rogner la plaque dans l'image ORIGINALE avec une marge de 8 %
  2. ramener la plaque à 80 px de haut
  3. niveaux de gris -> Otsu (texte clair OU foncé) -> ouverture -> fermeture
  4. plaque sur 2 lignes ? (motos, plaques carrées) -> on coupe en 2 lignes
  5. findContours -> boîtes candidates
  6. fusion des morceaux qui se chevauchent horizontalement
     (lettres arabes avec points : ب = un trait + un point)
  7. filtres : hauteur entre 35 et 90 % de la ligne, forme, bords, bande
     bleue européenne, barres séparatrices marocaines
  8. tri : ligne du haut puis ligne du bas, chacune de gauche à droite
  9. chaque caractère -> image 20 x 20
"""
import cv2
import numpy as np

from src import config
from src.preprocessing import HAUTEUR_PLAQUE, fermeture, normaliser_hauteur, ouverture

# --- Réglages de forme d'un caractère (choisis après essais visuels) ---
RATIO_MIN = 0.40      # hauteur / largeur minimum (lettres arabes larges : ب ≈ 0,5)
RATIO_MAX = 10.0      # hauteur / largeur maximum (le "1" est très fin)
BARRE_MAX = 0.12      # largeur / hauteur en dessous = barre séparatrice marocaine
HAUTEUR_MIN_LARGE = 0.25  # hauteur minimum d'une forme large (lettre arabe)
RATIO_2_LIGNES = 2.2  # plaque plus étroite que 2,2 x sa hauteur -> 2 lignes possibles

# --- Améliorations de la segmentation (tour d'amélioration validé par le binôme,
#     chacune mesurée sur la VALIDATION Hugging Face, voir README 8.3) ---
OPTIONS = {
    "redresser": True,         # A1 : redresser les plaques penchées (gardé : +0,3 point)
    "cisailler": True,         # A1 : ... par cisaillement (une rotation faisait baisser le score)
    "redresser_si_mieux": False,  # A1, variante écartée : redresser seulement si le score de segmentation monte
    "bande_vide": True,        # A2 : couper en 2 lignes seulement s'il y a une vraie bande vide (gardé)
    "recuperer_cadre": False,  # B  : récupérer les caractères collés au cadre (ÉCARTÉ : faisait baisser le score)
    "fusion_casses": True,     # C  : fusionner les morceaux d'un caractère cassé (gardé)
    "angle_bords": False,      # S3 : angle d'après les bords de la plaque (essai unique, NON retenu : condition 3)
    "bout_rangee": True,       # V2 : récupérer UN caractère collé au cadre au bout de la rangée (ajouté le
                               #      28/12/2026, APRÈS le test final : mesuré sur la validation seulement, README 8.10)
}
ANGLE_MIN = 4.0       # A1 : on redresse si la plaque penche d'au moins 4°
BANDE_VIDE_MAX = 0.05  # A2 : la rangée de coupe doit avoir moins de 5 % de blanc


# ===========================================================================
# 1. Rognage avec marge
# ===========================================================================
def rogner_avec_marge(image, boite, marge=config.MARGE_PLAQUE):
    """Rogne la plaque dans l'image ORIGINALE en ajoutant une marge autour.

    Les boîtes de YOLO ne collent pas parfaitement à la plaque : sans marge,
    on risquerait de couper le bord du premier ou du dernier caractère.
    """
    H, W = image.shape[:2]
    x1, y1, x2, y2 = boite
    mx, my = marge * (x2 - x1), marge * (y2 - y1)
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(W, x2 + mx)), int(min(H, y2 + my))
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


# ===========================================================================
# 2-3. Normalisation, binarisation, morphologie
# ===========================================================================
def renforcer_contraste(gris):
    """CLAHE : renforce le contraste par petites zones.

    Sur une plaque sombre ou à l'ombre, les caractères et le fond ont des
    gris très proches. CLAHE étire les gris zone par zone (comme régler la
    luminosité séparément sur chaque morceau de la photo) pour mieux les
    séparer, sans exagérer (limite "clipLimit").
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 8))
    return clahe.apply(gris)


def binariser_centre(gris, texte_clair, marge=config.MARGE_PLAQUE):
    """Otsu dont le seuil est calculé sur le CENTRE de la plaque (sans la marge).

    Pourquoi ? Avec la marge, l'image contient aussi de la carrosserie. Un
    Otsu calculé sur toute l'image séparerait "plaque claire" et "carrosserie
    sombre", et non "caractères" et "fond de plaque". On calcule donc le seuil
    sur la zone de la plaque seule, puis on l'applique à toute l'image.

    texte_clair = True  : texte clair sur fond foncé (gardé tel quel)
    texte_clair = False : texte foncé sur fond clair (on inverse)
    -> dans les deux cas, les caractères sortent en BLANC.
    """
    H, W = gris.shape
    f = marge / (1 + 2 * marge)                       # part de la marge de chaque côté
    centre = gris[int(f * H):int((1 - f) * H), int(f * W):int((1 - f) * W)]
    seuil, _ = cv2.threshold(centre, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, binaire = cv2.threshold(gris, seuil, 255, cv2.THRESH_BINARY)
    return binaire if texte_clair else cv2.bitwise_not(binaire)


def effacer_bords(binaire):
    """Efface toutes les taches blanches qui touchent le bord de l'image.

    Un caractère est À L'INTÉRIEUR de la plaque (grâce à la marge, il ne
    touche jamais le bord). Ce qui touche le bord, c'est la carrosserie, le
    cadre de la plaque ou une ombre : on l'efface, comme on gommerait le
    tour d'un dessin.
    """
    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(binaire, connectivity=8)
    H, W = binaire.shape
    sortie = binaire.copy()
    for k in range(1, n):
        x, y, w, h = stats[k, :4]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            sortie[etiquettes == k] = 0
    return sortie


def binariser_plaque(plaque_bgr, texte_clair, marge=config.MARGE_PLAQUE):
    """Plaque couleur -> image binaire nettoyée. Retourne aussi les étapes."""
    # La plaque elle-même doit faire 80 px de haut : on compte la marge en plus
    hauteur = round(HAUTEUR_PLAQUE * (1 + 2 * marge))
    couleur = normaliser_hauteur(plaque_bgr, hauteur)
    gris = renforcer_contraste(cv2.cvtColor(couleur, cv2.COLOR_BGR2GRAY))
    binaire = binariser_centre(gris, texte_clair, marge)
    ouv = ouverture(binaire)      # enlève les petits points (vis, poussière)
    ferm = fermeture(ouv)         # recolle les caractères cassés
    sans_bords = effacer_bords(ferm)
    return {"couleur": couleur, "gris": gris, "binaire": binaire,
            "ouverture": ouv, "fermeture": ferm, "sans_bords": sans_bords}


# ===========================================================================
# 4. Une ou deux lignes ?
# ===========================================================================
def couper_en_lignes(binaire, ratio_plaque):
    """Retourne la liste des bandes horizontales (y_debut, y_fin) à analyser.

    Une plaque large (voiture européenne) n'a qu'une ligne. Une plaque plus
    carrée (moto, plaque arrière vietnamienne) peut en avoir deux : on cherche
    alors, au milieu de la plaque, la rangée de pixels la plus "vide"
    (le moins de blanc) : c'est l'espace entre les deux lignes.
    """
    H = binaire.shape[0]
    if ratio_plaque >= RATIO_2_LIGNES:
        return [(0, H)]
    profil = (binaire > 0).mean(axis=1)              # % de blanc par rangée
    haut, bas = int(0.35 * H), int(0.65 * H)
    y_coupe = haut + int(np.argmin(profil[haut:bas]))
    # Vraie séparation seulement si cette rangée est presque vide
    if profil[y_coupe] >= 0.5 * np.median(profil[int(0.15 * H):int(0.85 * H)]) + 1e-6:
        return [(0, H)]
    # A2 : et seulement si c'est une VRAIE bande vide (moins de 5 % de blanc).
    # Sur une plaque d'une ligne vue en biais, la rangée "la plus vide" passe
    # au milieu des caractères : on ne coupe pas.
    if OPTIONS["bande_vide"] and profil[y_coupe] > BANDE_VIDE_MAX:
        return [(0, H)]
    return [(0, y_coupe), (y_coupe, H)]


# ===========================================================================
# 5-6. Contours et fusion
# ===========================================================================
def boites_contours(binaire):
    """findContours -> liste de boîtes [x, y, w, h] (une par tache blanche)."""
    contours, _ = cv2.findContours(binaire, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [list(cv2.boundingRect(c)) for c in contours]


def fusionner_chevauchements(boites, seuil=0.5, empilement=0.3):
    """Fusionne les morceaux EMPILÉS d'un même caractère.

    Exemple : la lettre arabe ب = un trait courbé + un point en dessous.
    findContours voit 2 taches. Elles sont l'une AU-DESSUS de l'autre : elles
    se recouvrent sur l'axe x (horizontal) mais presque pas sur l'axe y
    (vertical). On les réunit alors en une seule boîte. Même chose pour un
    "8" cassé en deux morceaux (haut et bas).
    Règles :
      - recouvrement horizontal > 50 % de la largeur du plus étroit ;
      - recouvrement vertical < 30 % de la hauteur du plus petit
        (sinon ce sont deux caractères côte à côte, ex. un point décimal
        posé à côté d'un chiffre : on ne fusionne pas).
    """
    boites = sorted([b[:] for b in boites], key=lambda b: b[0])
    fusion = True
    while fusion:
        fusion = False
        for i in range(len(boites)):
            for j in range(i + 1, len(boites)):
                a, b = boites[i], boites[j]
                rec_x = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                rec_y = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                if rec_x > seuil * min(a[2], b[2]) and rec_y < empilement * min(a[3], b[3]):
                    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
                    x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    boites[i] = [x1, y1, x2 - x1, y2 - y1]
                    del boites[j]
                    fusion = True
                    break
            if fusion:
                break
    return boites


def hauteur_reference(boites, h_ligne, taille):
    """Hauteur de la ligne de texte à utiliser pour les filtres (35-90 %).

    En principe, c'est la hauteur de la plaque. Mais si la plaque est très
    penchée, la boîte est bien plus haute que la plaque, et tous les
    caractères paraîtraient "trop petits". On estime donc aussi la hauteur
    à partir des caractères eux-mêmes : les caractères font environ 65 % de
    la hauteur d'une plaque. On garde la plus petite des deux estimations.
    """
    H, W = taille
    candidats = sorted(b[3] for b in boites
                       if b[0] > 0 and b[1] > 0 and b[0] + b[2] < W and b[1] + b[3] < H
                       and 0.12 <= b[2] / b[3] <= 2.5 and b[3] >= 0.15 * h_ligne)
    if len(candidats) < 3:
        return h_ligne
    grands = candidats[len(candidats) // 2:]          # la moitié la plus haute
    return min(h_ligne, float(np.median(grands)) / 0.65)


def couper_boites_larges(boites, binaire, h_ligne):
    """Coupe les boîtes qui contiennent probablement 2 caractères collés.

    Si une boîte est aussi haute qu'un chiffre mais beaucoup plus large que
    les autres caractères de la ligne, c'est que deux caractères se touchent
    (flou, saleté, fermeture). On la coupe en k morceaux, à l'endroit où il y
    a le moins de pixels blancs (le "pointillé" entre deux timbres).
    Les lettres arabes, larges mais courtes, ne sont pas concernées
    (seulement les boîtes de plus de 60 % de la hauteur de ligne).
    """
    # largeur "normale" d'un caractère : médiane des formes hautes,
    # sans les formes très fines (1, I, barres) qui la fausseraient
    hautes = [b for b in boites if b[3] >= 0.6 * h_ligne and b[2] / b[3] > 0.35]
    if len(hautes) < 2:
        return boites
    l_med = float(np.median([b[2] for b in hautes]))
    sortie = []
    for b in boites:
        x, y, w, h = b
        k = int(round(w / l_med)) if l_med > 0 else 1
        if h < 0.6 * h_ligne or w < 1.6 * l_med or k < 2:
            sortie.append(b)
            continue
        colonnes = (binaire[y:y + h, x:x + w] > 0).sum(axis=0)     # blanc par colonne
        coupes, rayon = [0], max(1, int(0.25 * w / k))
        for i in range(1, k):
            attendu = int(i * w / k)
            debut = max(0, attendu - rayon)
            zone = colonnes[debut:attendu + rayon + 1]
            # on coupe seulement si le "pont" entre les deux est mince
            # (< 25 % de la hauteur) ; dans un W, le milieu est épais
            if len(zone) and zone.min() <= 0.25 * h:
                coupes.append(debut + int(np.argmin(zone)))
        coupes.append(w)
        for a, c in zip(coupes, coupes[1:]):
            morceau = binaire[y:y + h, x + a:x + c] > 0
            lignes_pleines = np.where(morceau.any(axis=1))[0]
            if c - a < 2 or len(lignes_pleines) == 0:
                continue
            y0, y1 = lignes_pleines[0], lignes_pleines[-1] + 1
            sortie.append([x + a, y + int(y0), c - a, int(y1 - y0)])
    return sortie


def fusionner_casses(boites, h_ligne):
    """C : réunit les 2 morceaux d'un caractère cassé en deux, côte à côte.

    Exemple : un « 0 » ou un « 8 » dont le trait est coupé (flou, reflet)
    donne 2 moitiés qui se CHEVAUCHENT un peu horizontalement.
    On fusionne deux morceaux voisins seulement si :
      - ils se chevauchent horizontalement (plus de 10 % du plus étroit) ;
      - ils sont tous les deux assez hauts (au moins 40 % de la ligne) :
        un point ou un tiret n'est jamais collé à un chiffre ;
      - la boîte réunie a la largeur d'UN caractère normal (au plus 1,2 fois
        la largeur habituelle) : deux vrais caractères seraient trop larges.
    Deux morceaux qui se touchent sans se chevaucher (ex. « 11 ») ne sont
    pas fusionnés, ni une barre « | » marocaine (vérifié sur les plaques
    marocaines du train : sans cette règle, une barre collée à un chiffre
    disparaissait dans sa boîte).
    """
    hautes = [b for b in boites if b[3] >= 0.6 * h_ligne and b[2] / b[3] > 0.35]
    if len(hautes) < 2:
        return boites
    l_med = float(np.median([b[2] for b in hautes]))
    boites = sorted([b[:] for b in boites], key=lambda b: b[0])
    i = 0
    while i < len(boites) - 1:
        a, b = boites[i], boites[i + 1]
        rec_x = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        x1, y1 = min(a[0], b[0]), min(a[1], b[1])
        x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
        barre = min(a[2] / a[3], b[2] / b[3]) < BARRE_MAX    # barre « | » marocaine : jamais fusionnée
        if (not barre and rec_x > 0.1 * min(a[2], b[2]) and min(a[3], b[3]) >= 0.4 * h_ligne
                and x2 - x1 <= 1.2 * l_med):
            boites[i] = [x1, y1, x2 - x1, y2 - y1]
            del boites[i + 1]
        else:
            i += 1
    return boites


def recuperer_colles(fermeture_img, propre, garde, rejets_ligne, ya, yb, bleu):
    """B : récupère un caractère collé au cadre de la plaque.

    Un caractère qui touche le cadre ne forme qu'une seule tache avec lui :
    la tache est effacée (elle touche le bord) ou rejetée (« trop grand »).
    On reprend SEULEMENT ces taches rejetées, et :
      1. on garde la bande horizontale où sont les autres caractères ;
      2. on enlève les colonnes où l'encre dépasse à la fois au-dessus ET
         au-dessous de cette bande : c'est le trait vertical du cadre ;
      3. on accepte un morceau seulement s'il a la taille d'un caractère et
         qu'il est au bout de la rangée, ou dans un trou de la taille d'un
         caractère.
    Retourne la liste des boîtes récupérées et l'image de leurs pixels.
    """
    H, W = propre.shape
    vide = np.zeros_like(propre)
    if len(garde) < 2:
        return [], vide
    h_med = float(np.median([b[3] for b in garde]))
    w_med = float(np.median([b[2] for b in garde if b[2] / b[3] > 0.35] or [b[2] for b in garde]))
    t0 = max(ya, int(np.median([b[1] for b in garde]) - 0.1 * h_med))
    t1 = min(yb, int(np.median([b[1] + b[3] for b in garde]) + 0.1 * h_med) + 1)
    candidat = ((fermeture_img > 0) & (propre == 0)).astype(np.uint8) * 255   # effacé par le bord
    for (x, y, w, h), r in rejets_ligne:
        if r == "trop grand":
            candidat[y:y + h, x:x + w] = np.maximum(candidat[y:y + h, x:x + w], propre[y:y + h, x:x + w])
    cadre = candidat[:t0].any(axis=0) & candidat[t1:].any(axis=0)   # traits verticaux du cadre
    bande = np.zeros_like(candidat)
    bande[t0:t1] = candidat[t0:t1]
    bande[:, cadre] = 0
    n, etiq, stats, _ = cv2.connectedComponentsWithStats(bande, connectivity=8)
    xs = sorted(garde, key=lambda b: b[0])
    trous = [(a[0] + a[2], b[0]) for a, b in zip(xs, xs[1:]) if b[0] - (a[0] + a[2]) >= 0.8 * w_med]
    recup, pixels = [], np.zeros_like(propre)
    for k in range(1, n):
        x, y, w, h = (int(v) for v in stats[k, :4])
        remplissage = stats[k, 4] / float(w * h)
        if not (0.75 * h_med <= h <= 1.2 * h_med and 0.12 <= w / h <= 1.0 and remplissage >= 0.15):
            continue
        if w / h > 0.3 and remplissage > 0.85:
            continue                                   # rectangle plein : morceau de cadre ou de bande
        if x < 0.25 * W and bleu[y:y + h, x:x + w].mean() > 0.3:
            continue                                   # bande bleue européenne
        if any(min(x + w, b[0] + b[2]) - max(x, b[0]) > 0.2 * min(w, b[2]) for b in garde):
            continue                                   # recouvre un caractère déjà trouvé
        if x <= 0 or x + w >= W:
            continue                                   # bord vertical du cadre (au bord de l'image)
        ecarts = [b[0] - (a[0] + a[2]) for a, b in zip(xs, xs[1:])]
        ecart_max = 1.5 * max(2.0, float(np.median(ecarts))) if ecarts else 0.5 * w_med
        if x + w <= xs[0][0] + 2 and xs[0][0] - (x + w) > ecart_max:
            continue                                   # trop loin du 1er caractère
        if x >= xs[-1][0] + xs[-1][2] - 2 and x - (xs[-1][0] + xs[-1][2]) > ecart_max:
            continue                                   # trop loin du dernier caractère
        au_bout = x + w <= xs[0][0] + 2 or x >= xs[-1][0] + xs[-1][2] - 2
        dans_trou = any(g <= x and x + w <= d for g, d in trous)
        if not (au_bout or dans_trou):
            continue
        recup.append([x, y, w, h])
        pixels[etiq == k] = 255
    # au plus un caractère récupéré de chaque côté (sécurité)
    gauche = [b for b in recup if b[0] < xs[0][0]]
    droite = [b for b in recup if b[0] > xs[-1][0]]
    milieu = [b for b in recup if b not in gauche and b not in droite]
    recup = sorted(gauche, key=lambda b: -b[0])[:1] + sorted(droite, key=lambda b: b[0])[:1] + milieu
    garder = np.zeros_like(propre)
    for x, y, w, h in recup:
        garder[y:y + h, x:x + w] = pixels[y:y + h, x:x + w]
    return recup, garder


# ===========================================================================
# 7. Filtres
# ===========================================================================
def masque_bleu(couleur_bgr):
    """Pixels bleus (bande européenne) : teinte entre 100 et 130 dans HSV."""
    hsv = cv2.cvtColor(couleur_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (95, 90, 40), (135, 255, 255)) > 0


def raison_rejet(boite, h_ligne, taille, bleu, binaire):
    """Dit pourquoi une boîte n'est PAS un caractère (None = c'est un caractère)."""
    x, y, w, h = boite
    H, W = taille
    if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
        return "touche le bord"                    # carrosserie, cadre de plaque
    # Les lettres arabes (ب, د, و, ه...) sont plus courtes que les chiffres :
    # pour une forme large (largeur >= 0,7 x hauteur) on accepte dès 25 %.
    h_min = HAUTEUR_MIN_LARGE if w / h >= 0.7 else config.HAUTEUR_CAR_MIN
    if h < h_min * h_ligne:
        return "trop petit"                        # vis, point, saleté
    if h > config.HAUTEUR_CAR_MAX * h_ligne:
        return "trop grand"                        # cadre, ombre
    if w / h < BARRE_MAX:
        return "barre séparatrice"                 # | des plaques marocaines
    if h / w < RATIO_MIN:
        return "trop large"                        # trait horizontal, cadre
    if h / w > RATIO_MAX:
        return "trop fin"
    if x < 0.25 * W and bleu[y:y + h, x:x + w].mean() > 0.3:
        return "bande bleue"                       # bande européenne (F, D, GB...)
    return None


# ===========================================================================
# 9. Caractère -> 20 x 20
# ===========================================================================
def normaliser_caractere(binaire_car, taille=config.TAILLE_CAR):
    """Caractère binaire (blanc sur noir) -> carré 20 x 20.

    On garde les proportions : un "1" reste fin et ne devient pas un carré
    plein. On centre le caractère dans un carré noir, avec une petite marge,
    puis on réduit en 20 x 20. (Les caractères synthétiques de la phase 3
    passeront par cette MÊME fonction.)
    """
    h, w = binaire_car.shape[:2]
    cote = int(max(h, w) * 1.15) + 2
    carre = np.zeros((cote, cote), np.uint8)
    y0, x0 = (cote - h) // 2, (cote - w) // 2
    carre[y0:y0 + h, x0:x0 + w] = binaire_car
    return cv2.resize(carre, (taille, taille), interpolation=cv2.INTER_AREA)


# ===========================================================================
# Fonction principale
# ===========================================================================
def _segmenter_un_sens(plaque_bgr, texte_clair, marge):
    """Segmentation complète pour UN sens de binarisation."""
    etapes = binariser_plaque(plaque_bgr, texte_clair, marge)
    propre = etapes["sans_bords"]
    H, W = propre.shape
    bleu = masque_bleu(etapes["couleur"])
    lignes = couper_en_lignes(propre, W / H)   # marge proportionnelle : même rapport que la plaque

    gardees, rejets, recuperes = [], [], []
    source = propre.copy()                 # image d'où on découpe les caractères
    for num_ligne, (ya, yb) in enumerate(lignes):
        bande = np.zeros_like(propre)
        bande[ya:yb] = propre[ya:yb]
        # hauteur de la ligne de texte (sans la marge si une seule ligne)
        h_ligne = (yb - ya) / (1 + 2 * marge) if len(lignes) == 1 else (yb - ya)
        boites = fusionner_chevauchements(boites_contours(bande))
        h_ligne = hauteur_reference(boites, h_ligne, (H, W))
        boites = couper_boites_larges(boites, propre, h_ligne)
        if OPTIONS["fusion_casses"]:
            boites = fusionner_casses(boites, h_ligne)
        garde_ligne, rejets_ligne = [], []
        for b in boites:
            r = raison_rejet(b, h_ligne, (H, W), bleu, propre)
            if r is None:
                garde_ligne.append(b)
            else:
                rejets_ligne.append((b, r))
        if OPTIONS["recuperer_cadre"]:
            recup, pixels = recuperer_colles(etapes["fermeture"], propre, garde_ligne, rejets_ligne,
                                             ya, yb, bleu)
            source = np.maximum(source, pixels)
            garde_ligne += recup
            recuperes += recup
        gardees += [(num_ligne, b) for b in garde_ligne]
        rejets += rejets_ligne
    gardees.sort(key=lambda t: (t[0], t[1][0]))      # par ligne, puis de gauche à droite
    if OPTIONS["bout_rangee"] and len(lignes) == 1 and len(gardees) >= 3:
        ajout, source = recuperer_bout_rangee(etapes["fermeture"], propre, [b for _, b in gardees], rejets, source)
        gardees = sorted(gardees + [(0, b) for b in ajout], key=lambda t: (t[0], t[1][0]))
        recuperes += ajout
    etapes["caracteres_source"] = source
    return {"caracteres": [normaliser_caractere(source[y:y + h, x:x + w]) for _, (x, y, w, h) in gardees],
            "recuperes": recuperes,
            "boites": [b for _, b in gardees],
            "lignes": [l for l, _ in gardees],
            "nb_lignes": len(lignes),
            "rejets": rejets,
            "etapes": etapes,
            "texte_clair": texte_clair}


def recuperer_bout_rangee(fermeture_img, propre, garde, rejets, source):
    """V2 : le premier ou le dernier caractère d'une plaque à 1 ligne touche parfois le cadre (exemple :
    le « 6 » de 54598 | أ | 6, collé au bord du bas). La forme « caractère + cadre » est alors jetée
    (« trop grand » ou « touche le bord »). On regarde seulement juste après le dernier caractère et juste
    avant le premier, on ne garde que la bande des autres caractères, et on accepte le plus grand morceau
    s'il a la taille d'un caractère « plein » : jamais un trait fin, qui pourrait être le bord vertical du
    cadre (c'était le défaut de l'option B). Au plus un caractère de chaque côté.
    Retourne (boîtes ajoutées, image source complétée)."""
    H, W = propre.shape
    h_med = float(np.median([b[3] for b in garde]))
    larges = [b[2] for b in garde if b[2] / b[3] > 0.35] or [b[2] for b in garde]
    w_med = float(np.median(larges))
    t0 = max(0, int(np.median([b[1] for b in garde]) - 0.1 * h_med))
    t1 = min(H, int(np.median([b[1] + b[3] for b in garde]) + 0.1 * h_med) + 1)
    xs = sorted(garde, key=lambda b: b[0])
    ecarts = [b[0] - (a[0] + a[2]) for a, b in zip(xs, xs[1:])]
    ecart_max = 1.5 * max(2.0, float(np.median(ecarts))) + 0.5 * w_med
    # candidats : encre effacée parce qu'elle touchait le bord + taches rejetées « trop grand »
    cand = ((fermeture_img > 0) & (propre == 0)).astype(np.uint8) * 255
    for (x, y, w, h), raison in rejets:
        if raison == "trop grand":
            cand[y:y + h, x:x + w] = np.maximum(cand[y:y + h, x:x + w], propre[y:y + h, x:x + w])
    bande = np.zeros_like(cand)
    bande[t0:t1] = cand[t0:t1]
    n, etiq, st, _ = cv2.connectedComponentsWithStats(bande, connectivity=8)
    fin_dernier, debut_premier = xs[-1][0] + xs[-1][2], xs[0][0]
    ajout = []
    for cote in ("droite", "gauche"):
        meilleurs = []
        for k in range(1, n):
            x, y, w, h, aire = (int(v) for v in st[k])
            if cote == "droite" and not (x >= fin_dernier - 2 and x - fin_dernier <= ecart_max):
                continue
            if cote == "gauche" and not (x + w <= debut_premier + 2 and debut_premier - (x + w) <= ecart_max):
                continue
            if not (0.75 * h_med <= h <= 1.2 * h_med and 0.35 <= w / h <= 1.0):
                continue
            if x <= 0 or x + w >= W or not 0.15 <= aire / float(w * h) <= 0.85:
                continue
            meilleurs.append((aire, k, [x, y, w, h]))
        if meilleurs:
            _, k, b = max(meilleurs)
            ajout.append((k, b))
    if not ajout:
        return [], source
    source = source.copy()
    for k, (x, y, w, h) in ajout:
        source[y:y + h, x:x + w] = np.where(etiq[y:y + h, x:x + w] == k, 255, source[y:y + h, x:x + w])
    return [b for _, b in ajout], source


def _score(resultat):
    """Plus le résultat ressemble à une rangée de caractères, plus le score est haut :
    nombre de caractères, et des hauteurs régulières (même taille de police)."""
    hs = [b[3] for b in resultat["boites"]]
    if not hs:
        return 0.0
    regularite = 1.0 - min(1.0, float(np.std(hs) / (np.mean(hs) + 1e-6)))
    return len(hs) + regularite


def segmenter(plaque_bgr, marge=config.MARGE_PLAQUE):
    """Plaque rognée (avec marge) -> caractères 20x20 dans l'ordre de lecture.

    On ne sait pas à l'avance si le texte est foncé sur fond clair (cas le
    plus courant) ou clair sur fond foncé. On essaie donc LES DEUX sens et
    on garde celui qui donne le plus de caractères plausibles, de hauteurs
    régulières. (C'est plus fiable que de deviner la couleur du fond quand la
    boîte contient aussi de la carrosserie.)

    Retourne un dictionnaire avec :
      - "caracteres" : liste d'images 20x20 (ordre de lecture)
      - "boites"     : boîte de chaque caractère dans la plaque normalisée
      - "lignes"     : numéro de ligne de chaque caractère (0 = haut)
      - "rejets"     : boîtes écartées avec la raison (pour les figures)
      - "etapes"     : images intermédiaires (gris, binaire, ouverture...)
    """
    resultat = _meilleur_sens(plaque_bgr, marge)
    resultat["angle"] = 0.0
    if OPTIONS["redresser"]:
        angle = estimer_angle(resultat["etapes"]["sans_bords"])
        if angle is None and OPTIONS["angle_bords"]:          # S3
            angle = estimer_angle_bords(resultat["etapes"]["fermeture"])
        if angle is not None and abs(angle) >= ANGLE_MIN:
            redresse = _meilleur_sens((cisailler if OPTIONS["cisailler"] else tourner)(plaque_bgr, angle), marge)
            redresse["angle"] = angle
            if not OPTIONS["redresser_si_mieux"] or _score(redresse) > _score(resultat):
                resultat = redresse
    return resultat


def _meilleur_sens(plaque_bgr, marge):
    fonce = _segmenter_un_sens(plaque_bgr, False, marge)   # texte foncé (le plus courant)
    clair = _segmenter_un_sens(plaque_bgr, True, marge)    # texte clair
    return clair if _score(clair) > _score(fonce) else fonce


def estimer_angle(binaire):
    """A1 : angle (en degrés) de la rangée de caractères.

    On prend les taches qui ont la taille d'un caractère, et on trace la
    droite qui passe au mieux par le BAS de chacune (comme poser une règle
    sous les caractères). Les taches trop loin de la droite sont retirées,
    puis on recalcule. Retourne None s'il y a moins de 4 taches.
    """
    H = binaire.shape[0]
    pts = [(x + w / 2, y + h) for x, y, w, h in boites_contours(binaire)
           if 0.25 * H <= h <= 0.9 * H and 0.1 <= w / h <= 1.5]
    if len(pts) < 4:
        return None
    xs, ys = np.array(pts).T
    pente, origine = np.polyfit(xs, ys, 1)
    ecart = np.abs(ys - (pente * xs + origine))
    garde = ecart <= max(2.0, 2 * np.median(ecart))
    if garde.sum() >= 4:
        pente, _ = np.polyfit(xs[garde], ys[garde], 1)
    return float(np.degrees(np.arctan(pente)))


def estimer_angle_bords(fermeture):
    """S3 : angle (en degrés) d'après les bords HAUT et BAS de la plaque.

    Utilisé seulement quand estimer_angle n'a pas assez de caractères (plaque
    très penchée : l'image rognée est alors bien plus haute que la rangée de
    caractères). Le fond de la plaque est la plus grande zone noire derrière le
    texte blanc. Pour chaque colonne du milieu de la plaque (10 à 90 % de sa
    largeur), on prend son pixel le plus haut et le plus bas, puis on trace une
    droite par chaque bord ; l'angle est la moyenne des deux pentes.
    Retourne None si le fond de plaque n'est pas trouvé clairement."""
    fond = (fermeture == 0).astype(np.uint8)
    H, W = fond.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fond)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < 0.2 * H * W or stats[k, cv2.CC_STAT_WIDTH] < 0.5 * W:
        return None
    masque = lab == k
    cols = np.where(masque.any(axis=0))[0]
    x0, x1 = cols[0], cols[-1]
    cols = cols[(cols >= x0 + 0.1 * (x1 - x0)) & (cols <= x1 - 0.1 * (x1 - x0))]
    if len(cols) < 10:
        return None
    haut = np.array([np.argmax(masque[:, c]) for c in cols])
    bas = np.array([H - 1 - np.argmax(masque[::-1, c]) for c in cols])
    pentes = [np.polyfit(cols, bord, 1)[0] for bord in (haut, bas)]
    return float(np.degrees(np.arctan(np.mean(pentes))))


def tourner(image, angle):
    """Tourne l'image de `angle` degrés pour remettre la rangée à l'horizontale.

    L'image garde la MÊME taille. (1re version : image agrandie pour ne pas
    couper les coins. Mais une fois ramenée à 80 px de haut, les caractères
    devenaient plus petits et moins nets : le score baissait, voir README.)
    Les coins coupés ne contiennent que la marge ; les bords sont recopiés."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def cisailler(image, angle):
    """Remet la rangée à l'horizontale en décalant chaque colonne vers le haut
    ou le bas (cisaillement), SANS pencher les traits verticaux.

    Une plaque vue de côté n'est pas tournée : sa ligne de base descend, mais
    les traits des caractères restent verticaux. Une rotation les pencherait
    (comme de l'italique) ; le cisaillement les garde droits."""
    h, w = image.shape[:2]
    pente = np.tan(np.radians(angle))
    M = np.float32([[1, 0, 0], [-pente, 1, pente * w / 2]])
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def dessiner_contours(resultat):
    """Image couleur : caractères gardés en VERT, boîtes rejetées en ROUGE."""
    img = cv2.cvtColor(resultat["etapes"]["sans_bords"], cv2.COLOR_GRAY2BGR)
    for (x, y, w, h), _ in resultat["rejets"]:
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 1)
    for k, (x, y, w, h) in enumerate(resultat["boites"]):
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (0, 200, 0), 2)
        cv2.putText(img, str(k + 1), (x, max(10, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    return img


# ===========================================================================
# Évaluation de la segmentation (données Hugging Face : boîtes + textes)
# ===========================================================================
# Texte au format vietnamien (ex. 51G-513.32) : ces textes sont presque
# toujours justes (vérification visuelle), contrairement aux autres textes
# Hugging Face. Ils donnent une mesure plus fiable.
import re as _re
FORMAT_VN = _re.compile(r"\d{2}[A-Z][A-Z0-9]?[- ]?\d{3}\.?\d{2}")


def evaluer_segmentation_hf(split="validation", source="vraies_boites", limite=None):
    """Segmentation "correcte" = autant de caractères trouvés que de caractères
    dans le vrai texte (condition nécessaire pour bien lire la plaque).

    source = "vraies_boites" : plaque rognée avec la boîte annotée
             -> mesure la segmentation SEULE
    source = "yolo"          : plaque rognée avec la boîte trouvée par YOLO
             -> mesure détection + segmentation (plaque non détectée = échec)

    Retourne une ligne par plaque (textes filtrés 4-10 caractères uniquement).
    """
    from src import recognition
    from src.detection import detecter_plaques, iou

    plaques = [p for p in recognition.charger_hf(split) if p["rejet"] is None]
    if limite:
        plaques = plaques[:limite]
    cache_yolo = {}
    lignes = []
    for p in plaques:
        image = recognition.decoder_image(p["image_bytes"])
        vraie = p["boite"]
        largeur = vraie[2] - vraie[0]
        hauteur = max(1, vraie[3] - vraie[1])
        ligne = {"image_id": p["image_id"], "indice": p["indice"], "texte": p["texte"],
                 "largeur_px": largeur, "hauteur_px": hauteur,
                 "deux_lignes_probable": largeur / hauteur < RATIO_2_LIGNES,
                 "format_vn": bool(FORMAT_VN.fullmatch(p["texte_original"].strip())),
                 "detectee": True, "iou": 1.0}
        if source == "yolo":
            if p["image_id"] not in cache_yolo:
                cache_yolo[p["image_id"]] = detecter_plaques(image)["plaques"]
            candidats = [(iou(vraie, d["boite"]), d["boite"]) for d in cache_yolo[p["image_id"]]]
            meilleur, boite = max(candidats, default=(0.0, None))
            ligne["iou"] = round(meilleur, 3)
            if meilleur < 0.5:
                ligne.update({"detectee": False, "nb_trouves": 0, "correcte": False})
                lignes.append(ligne)
                continue
        else:
            boite = vraie
        plaque, _ = rogner_avec_marge(image, boite)
        if plaque.size == 0:
            ligne.update({"nb_trouves": 0, "correcte": False})
        else:
            r = segmenter(plaque)
            ligne.update({"nb_trouves": len(r["caracteres"]),
                          "correcte": len(r["caracteres"]) == len(p["texte"])})
        lignes.append(ligne)
    return lignes


def resumer(lignes):
    """Pourcentages de segmentation correcte, global et par catégorie."""
    def pct(L):
        return f"{sum(l['correcte'] for l in L) / len(L):.1%} ({sum(l['correcte'] for l in L)}/{len(L)})" if L else "-"
    det = [l for l in lignes if l["detectee"]]
    return {"toutes": pct(lignes),
            "detectees": pct(det),
            "taux_detection": f"{len(det) / len(lignes):.1%}" if lignes else "-",
            "format vietnamien, 1 ligne": pct([l for l in det if l["format_vn"] and not l["deux_lignes_probable"]]),
            "1 ligne": pct([l for l in det if not l["deux_lignes_probable"]]),
            "2 lignes": pct([l for l in det if l["deux_lignes_probable"]]),
            "< 30 px": pct([l for l in det if l["largeur_px"] < 30]),
            "30-60 px": pct([l for l in det if 30 <= l["largeur_px"] < 60]),
            ">= 60 px": pct([l for l in det if l["largeur_px"] >= 60])}


def comparer_sources(split="test", prefixe="kg_"):
    """Kaggle et Maroc n'ont pas (encore) de texte : on ne peut pas dire si la
    segmentation est juste. On peut en revanche mesurer l'effet de la
    DÉTECTION : pour chaque vraie plaque, on segmente la plaque rognée avec la
    vraie boîte, puis avec la boîte de YOLO, et on regarde si on trouve le
    même nombre de caractères.
    """
    from src.detection import detecter_plaques, iou
    R = config.YOLO_DATASET_DIR
    lignes = []
    for chemin in sorted((R / "images" / split).glob(prefixe + "*")):
        image = cv2.imread(str(chemin))
        H, W = image.shape[:2]
        predites = [d["boite"] for d in detecter_plaques(image)["plaques"]]
        for l in (R / "labels" / split / (chemin.stem + ".txt")).read_text().splitlines():
            if not l.strip():
                continue
            _, xc, yc, w, h = map(float, l.split())
            vraie = ((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)
            n_vraie = len(segmenter(rogner_avec_marge(image, vraie)[0])["caracteres"])
            meilleur, boite = max([(iou(vraie, p), p) for p in predites], default=(0.0, None))
            n_yolo = len(segmenter(rogner_avec_marge(image, boite)[0])["caracteres"]) if meilleur >= 0.5 else None
            lignes.append({"fichier": chemin.name, "largeur_px": round(vraie[2] - vraie[0]),
                           "nb_car_vraie_boite": n_vraie, "detectee": meilleur >= 0.5,
                           "nb_car_yolo": n_yolo, "iou": round(meilleur, 3)})
    return lignes

"""
pipeline.py — PHASE 4 : de l'image au texte de la plaque
(responsable : Salah-Eddine Haitam)

Chaîne complète :
  image -> 320x320 -> YOLO -> boîte remise à l'échelle de l'ORIGINALE
        -> plaque rognée (avec marge) -> binarisation, morphologie, contours
        -> caractères 20x20 -> SVM + HOG -> reconstruction du texte.

Reconstruction (décisions du binôme) :
  1. On lit chaque caractère avec TOUTES les classes.
  2. On décide le TYPE de plaque d'après sa structure :
       - "Maroc normale"         : chiffres | lettre arabe | chiffres
       - "Maroc provisoire (WW)" : 1 à 6 chiffres + WW, sans barres
       - "Latine"                : tous les autres cas
  3. On relit chaque caractère parmi les classes AUTORISÉES pour ce type
     (ex. pas de lettre arabe sur une plaque latine).
  4. Correction légère par position : 0/O, 1/I, 8/B. Un caractère entre deux
     chiffres est un chiffre, un caractère entre deux lettres est une lettre.
     (Comme quand on lit « 1O5 » : on comprend « 105 ».)
"""
import csv
import time

import cv2
import numpy as np

from src import config
from src.classifier import (CLASSES_LATINES, CLASSES_MAROC, charger_modele as charger_classifieur,
                            predire, scores_classes)
from src.features import CLASSES, classe_vers_texte
from src.recognition import codes_vers_affichage
from src.segmentation import normaliser_caractere, rogner_avec_marge, segmenter

MODELE_CARACTERES = config.MODELS_DIR / "caracteres_svm_hog.joblib"   # modèle retenu en phase 3

TYPE_MAROC = "Maroc normale"
TYPE_WW = "Maroc provisoire (WW)"
TYPE_LATINE = "Latine"
CLASSES_PAR_TYPE = {TYPE_MAROC: CLASSES_MAROC, TYPE_WW: CLASSES_LATINES, TYPE_LATINE: CLASSES_LATINES}

# Paires de formes presque identiques : version chiffre <-> version lettre
CHIFFRE_VERS_LETTRE = {"0": "O", "1": "I", "8": "B"}
LETTRE_VERS_CHIFFRE = {v: k for k, v in CHIFFRE_VERS_LETTRE.items()}

_CACHE = {}


def _classifieur():
    if "svm" not in _CACHE:
        _CACHE["svm"] = charger_classifieur(MODELE_CARACTERES)
    return _CACHE["svm"]


# ---------------------------------------------------------------------------
# Type de plaque
# ---------------------------------------------------------------------------
def _est_chiffre(c):
    return c.isdigit()


def _est_lettre_latine(c):
    return len(c) == 1 and c.isalpha()


def sequence_avec_barres(classes, boites, lignes, barres):
    """Caractères + barres écartées par la segmentation, dans l'ordre de lecture.
    Retourne une liste par ligne, ex. [["1","2","|","ar_B","|","6"]]."""
    elements = [(l, b[0], c) for c, b, l in zip(classes, boites, lignes)]
    for b in barres:     # ligne de la barre = ligne du caractère le plus proche en hauteur
        if boites:
            cy = b[1] + b[3] / 2
            k = int(np.argmin([abs(cy - (bb[1] + bb[3] / 2)) for bb in boites]))
            elements.append((lignes[k], b[0], "|"))
    elements.sort(key=lambda e: (e[0], e[1]))
    return [[e[2] for e in elements if e[0] == num] for num in sorted({e[0] for e in elements})]


def est_maroc_normale(sequence):
    """Structure « chiffres | lettre arabe | chiffres » reconnue si, sur une ligne :
      (a) une lettre arabe touche une barre « | », ou
      (b) deux barres sont séparées par 1 ou 2 caractères (la lettre).
    Une lettre arabe seule, sans barre à côté, ne suffit pas : sur les plaques
    latines, un « 1 » est parfois lu « أ »."""
    for seq in sequence:
        for i, c in enumerate(seq):
            if c.startswith("ar_") and "|" in seq[max(0, i - 1):i + 2]:
                return True
        barres = [i for i, c in enumerate(seq) if c == "|"]
        if any(1 <= j - i - 1 <= 2 for i, j in zip(barres, barres[1:])):
            return True
    return False


def est_ww(classes_latines):
    """1 à 6 chiffres puis deux W (lecture parmi chiffres + lettres latines)."""
    n = len(classes_latines)
    if n < 3 or n > 8 or classes_latines[-2:] != ["W", "W"]:
        return False
    debut = [LETTRE_VERS_CHIFFRE.get(c, c) for c in classes_latines[:-2]]   # O -> 0, I -> 1...
    return all(_est_chiffre(c) for c in debut)


# ---------------------------------------------------------------------------
# Version 2 marocaine : S1 et S2 retenues ; S1-bis et S3 non retenues.
# Réglées et mesurées UNIQUEMENT sur la validation marocaine
# (règle de décision : README 8.5 bis).
# CHAÎNE FIGÉE le 25/12/2026 : plus aucun réglage ne change
# (configuration et empreintes : results/configuration_figee.json).
# ---------------------------------------------------------------------------
OPTIONS_MAROC = {
    "structure": True,              # S1 : type marocain d'après la structure (retenue le 25/12/2026)
    "seuil_confiance_arabe": 2.5,   # S1 : réglé sur la validation marocaine (entre 2 et 3 « duels » SVM)
    "traits_fins": False,           # S1-bis : essai négatif (CER en hausse), NON retenu
    "hauteur_min_trait": 0.40,      # S1-bis : fixé par le binôme (>= 40 % de la hauteur des chiffres)
    "largeur_max_trait": 0.5,       # S1-bis : « fin » = largeur < moitié de la hauteur (définition)
    "ww_recoupe": True,             # S2 : « WW » coupé en 3-4 morceaux -> recoupé en 2 (retenue, 2e version)
}
CHIFFRES = [str(i) for i in range(10)]
ARABES = [c for c in CLASSES if c.startswith("ar_")]
NON_ARABES = [c for c in CLASSES if not c.startswith("ar_")]   # lettres latines, chiffres, « | »
TRAITS_S1BIS = ["|", "1", "ar_A"]


def ecart_arabe(scores, classes):
    """Confiance « lettre arabe » de chaque caractère : meilleur score parmi les
    lettres arabes MOINS meilleur score parmi les autres classes (lettres latines,
    chiffres, « | »). Positif = le classifieur préfère une lettre arabe."""
    ia = [classes.index(c) for c in ARABES]
    ina = [classes.index(c) for c in NON_ARABES if c in classes]
    return scores[:, ia].max(axis=1) - scores[:, ina].max(axis=1)


def _meilleure_parmi(score, classes, autorisees):
    idx = [classes.index(c) for c in autorisees if c in classes]
    return classes[idx[int(np.argmax(score[idx]))]]


def structure_maroc(scores, classes, lignes, seuil):
    """S1 : cherche la structure « 1 à 5 chiffres + 1 lettre arabe + 1 ou 2 chiffres »,
    même si aucune barre n'a été trouvée (plaque d'UNE ligne).

    Pour chaque position possible de la lettre (confiance arabe >= seuil) :
      - la lettre est relue parmi les lettres arabes seulement ;
      - ses deux voisins immédiats parmi les chiffres + « | » (barre épaisse gardée
        comme caractère) ;
      - tous les autres parmi les chiffres seulement.
    On garde la position la plus sûre qui respecte les nombres de chiffres.
    Retourne (classes relues ou None, infos)."""
    n = len(lignes)
    if n < 3 or len(set(lignes)) != 1:
        return None, {"structure": False, "raison": "il faut une seule ligne d'au moins 3 caractères"}
    ecarts = ecart_arabe(scores, classes)
    meilleur = None
    for p in range(1, n - 1):
        if ecarts[p] < seuil:
            continue
        lu = [_meilleure_parmi(scores[i], classes,
                               ARABES if i == p else CHIFFRES + ["|"] if abs(i - p) == 1 else CHIFFRES)
              for i in range(n)]
        gauche = sum(c != "|" for c in lu[:p])
        droite = sum(c != "|" for c in lu[p + 1:])
        if 1 <= gauche <= 5 and 1 <= droite <= 2 and (meilleur is None or ecarts[p] > meilleur[0]):
            meilleur = (float(ecarts[p]), p, lu)
    if meilleur is None:
        return None, {"structure": False, "ecart_max": float(ecarts.max())}
    return meilleur[2], {"structure": True, "position_lettre": meilleur[1], "ecart": float(meilleur[0])}


def relire_ww(seg, latines, boites, lignes, modele):
    """S2 : plaque WW dont les deux W, collés, ont été coupés en 3 ou 4 morceaux
    (la coupe des boîtes larges se règle sur la largeur d'un CHIFFRE, or un W est
    bien plus large). Exemple : « 573470WVV », « 573470NNNN ».

    Pour chaque coupure possible (1 à 6 caractères avant, au plus 1 qui n'est pas
    un chiffre ; au moins 2 morceaux après, qui se touchent presque) :
    on réunit les morceaux de la fin, on les recoupe en DEUX à la colonne la moins
    blanche du milieu, et si les deux moitiés sont lues « W », c'est une WW.
    Retourne (classes, boites, lignes) ou None."""
    n = len(latines)
    if n < 4 or len(set(lignes)) != 1:
        return None
    source = seg["etapes"]["caracteres_source"]
    h_med = float(np.median([b[3] for b in boites]))
    for k in range(min(6, n - 2), 0, -1):                       # le plus de chiffres d'abord
        debut = [LETTRE_VERS_CHIFFRE.get(c, c) for c in latines[:k]]
        if sum(not c.isdigit() for c in debut) > 1:
            continue
        # Version 2 : sur une plaque WW, un ESPACE sépare le numéro des W. Sans lui,
        # des chiffres collés de plaques latines étaient pris pour « WW » (34 cas, validation HF).
        ecarts_debut = [b2[0] - (b1[0] + b1[2]) for b1, b2 in zip(boites[:k], boites[1:k])]
        espace = boites[k][0] - (boites[k - 1][0] + boites[k - 1][2])
        if espace < 0.5 * h_med or espace < 2 * max(ecarts_debut, default=0):
            continue
        fin = boites[k:]
        if any(b2[0] - (b1[0] + b1[2]) > 0.5 * h_med for b1, b2 in zip(fin, fin[1:])):
            continue                                              # morceaux trop écartés
        x0, y0 = min(b[0] for b in fin), min(b[1] for b in fin)
        x1, y1 = max(b[0] + b[2] for b in fin), max(b[1] + b[3] for b in fin)
        if not (1.0 <= (x1 - x0) / max(1, y1 - y0) <= 4.0):
            continue                                              # pas la taille de deux W
        zone = source[y0:y1, x0:x1]
        w = x1 - x0
        a, b_ = int(0.35 * w), max(int(0.65 * w), int(0.35 * w) + 1)
        coupe = a + int(np.argmin((zone[:, a:b_] > 0).sum(axis=0)))
        moities = [(x0, y0, coupe, y1 - y0), (x0 + coupe, y0, w - coupe, y1 - y0)]
        images = [normaliser_caractere(source[y:y + h, x:x + ww]) for x, y, ww, h in moities]
        if list(predire(modele, images, CLASSES_LATINES)) == ["W", "W"]:
            chiffres = list(predire(modele, seg["caracteres"][:k], CHIFFRES))
            return chiffres + ["W", "W"], list(boites[:k]) + [list(m) for m in moities], [lignes[0]] * (k + 2)
    return None


def recuperer_traits_fins(seg, classes, boites, lignes, barres, modele):
    """S1-bis (plaque déjà reconnue marocaine) : reprend les formes FINES écartées
    « trop petit » qui font au moins 40 % de la hauteur des chiffres et se trouvent
    entre le numéro et la lettre, ou entre la lettre et la région. Chacune est
    relue parmi « | », « 1 » et أ. Une barre va dans la liste des barres, un « 1 »
    ou une أ devient un caractère. Retourne des listes NOUVELLES (seg n'est pas modifié)."""
    classes, boites, lignes, barres = list(classes), list(boites), list(lignes), list(barres)
    pos = [i for i, c in enumerate(classes) if c.startswith("ar_")]
    hauteurs = [b[3] for c, b in zip(classes, boites) if c.isdigit()]
    if len(pos) != 1 or len(set(lignes)) != 1 or not hauteurs:
        return classes, boites, lignes, barres, []
    p, h_ref = pos[0], float(np.median(hauteurs))
    avant = [i for i in range(p) if classes[i].isdigit()]
    apres = [i for i in range(p + 1, len(classes)) if classes[i].isdigit()]
    zones = []
    if avant:
        b = boites[avant[-1]]
        zones.append((b[0] + b[2], boites[p][0]))                  # numéro -> lettre
    if apres:
        zones.append((boites[p][0] + boites[p][2], boites[apres[0]][0]))   # lettre -> région
    candidats = [b for b, r in seg["rejets"] if r == "trop petit"
                 and b[3] >= OPTIONS_MAROC["hauteur_min_trait"] * h_ref
                 and b[2] < OPTIONS_MAROC["largeur_max_trait"] * b[3]
                 and any(xa <= b[0] + b[2] / 2 <= xb for xa, xb in zones)]
    if not candidats:
        return classes, boites, lignes, barres, []
    source = seg["etapes"]["caracteres_source"]
    images = [normaliser_caractere(source[y:y + h, x:x + w]) for x, y, w, h in candidats]
    lus = list(predire(modele, images, TRAITS_S1BIS))
    for b, c in zip(candidats, lus):
        if c == "|":
            barres.append(b)
        else:
            k = sum(bb[0] < b[0] for bb in boites)          # insertion à sa place (gauche -> droite)
            classes.insert(k, c); boites.insert(k, b); lignes.insert(k, lignes[0])
    return classes, boites, lignes, barres, [{"boite": [int(v) for v in b], "lu": str(c)} for b, c in zip(candidats, lus)]


# ---------------------------------------------------------------------------
# Correction par position (0/O, 1/I, 8/B)
# ---------------------------------------------------------------------------
def corriger_par_position(classes, lignes):
    """Remplace 0<->O, 1<->I, 8<->B selon les voisins de la même ligne.

    On regarde les DEUX voisins (gauche et droite). S'ils sont tous les deux
    des chiffres -> on prend la version chiffre ; tous les deux des lettres
    -> la version lettre ; un de chaque -> on ne touche à rien.
    Au bord de la plaque (1er ou dernier caractère), on regarde les deux
    caractères suivants (ou précédents).
    Exemple : « 51G1O209 » -> le O est entre 1 et 2 -> « 51G10209 » ;
              le 1 est entre G et O : un de chaque -> inchangé.

    (Réglé sur la validation Hugging Face : une 1re version qui se contentait
    d'un seul voisin faisait plus de mal que de bien, voir README.)
    """
    sortie, n = list(classes), len(classes)
    for i, c in enumerate(classes):
        if c not in CHIFFRE_VERS_LETTRE and c not in LETTRE_VERS_CHIFFRE:
            continue

        def meme_ligne(j):
            return 0 <= j < n and lignes[j] == lignes[i]
        if meme_ligne(i - 1) and meme_ligne(i + 1):
            voisins = [classes[i - 1], classes[i + 1]]
        elif not meme_ligne(i - 1) and meme_ligne(i + 1) and meme_ligne(i + 2):
            voisins = [classes[i + 1], classes[i + 2]]          # 1er caractère de la ligne
        elif not meme_ligne(i + 1) and meme_ligne(i - 1) and meme_ligne(i - 2):
            voisins = [classes[i - 1], classes[i - 2]]          # dernier caractère
        else:
            continue
        if all(_est_chiffre(v) for v in voisins):
            sortie[i] = LETTRE_VERS_CHIFFRE.get(c, c)
        elif all(_est_lettre_latine(v) for v in voisins):
            sortie[i] = CHIFFRE_VERS_LETTRE.get(c, c)
    return sortie


# ---------------------------------------------------------------------------
# Plaques marocaines normales : placer les barres
# ---------------------------------------------------------------------------
def _texte_maroc(classes, boites, lignes, barres):
    """Assemble « 12345|B|6 » (ou « B|6/12345 » sur 2 lignes).

    barres : boîtes des barres écartées par la segmentation (pas des caractères).
    Règle de secours (décision B) : un « | » lu au milieu des chiffres, loin
    de la lettre arabe, est probablement un « 1 ».
    """
    texte_lignes = []
    for seq in sequence_avec_barres(classes, boites, lignes, barres):
        # barres collées en double -> une seule
        seq = [c for i, c in enumerate(seq) if not (c == "|" and i > 0 and seq[i - 1] == "|")]
        pos_arabe = [i for i, c in enumerate(seq) if c.startswith("ar_")]
        for i, c in enumerate(seq):
            if c != "|" or not (0 < i < len(seq) - 1):
                continue
            voisin_arabe = any(abs(i - p) == 1 for p in pos_arabe)
            if not voisin_arabe and _est_chiffre(seq[i - 1]) and _est_chiffre(seq[i + 1]):
                seq[i] = "1"
        seq = [c for i, c in enumerate(seq) if not (c == "|" and (i == 0 or i == len(seq) - 1))]
        texte_lignes.append("".join(classe_vers_texte(c) for c in seq))
    return "/".join(t for t in texte_lignes if t)


# ---------------------------------------------------------------------------
# Lecture d'une plaque rognée
# ---------------------------------------------------------------------------
def lire_plaque(plaque_bgr, correction=True):
    """Plaque rognée (avec marge) -> texte, type, et toutes les étapes."""
    debut = time.perf_counter()
    seg = segmenter(plaque_bgr)
    cars, boites, lignes = seg["caracteres"], seg["boites"], seg["lignes"]
    barres = [b for b, r in seg["rejets"] if r == "barre séparatrice"]
    modele = _classifieur()
    toutes = list(predire(modele, cars)) if cars else []
    infos_v2 = {}
    if est_maroc_normale(sequence_avec_barres(toutes, boites, lignes, barres)):
        type_plaque = TYPE_MAROC
        finales = list(predire(modele, cars, CLASSES_MAROC))
    else:
        finales = list(predire(modele, cars, CLASSES_LATINES)) if cars else []
        type_plaque = TYPE_WW if est_ww(finales) else TYPE_LATINE
        # S2 : « WW » coupé en trop de morceaux (fait partie de la règle WW, donc avant S1)
        if type_plaque == TYPE_LATINE and OPTIONS_MAROC["ww_recoupe"] and cars:
            ww = relire_ww(seg, finales, boites, lignes, modele)
            if ww is not None:
                type_plaque = TYPE_WW
                finales, boites, lignes = ww
                infos_v2["S2"] = True
        # S1 : seulement si ce n'est pas une WW (la règle WW passe avant)
        if type_plaque == TYPE_LATINE and OPTIONS_MAROC["structure"] and cars:
            seuil = OPTIONS_MAROC["seuil_confiance_arabe"]
            if seuil is None:
                raise ValueError("S1 : le seuil de confiance arabe n'est pas encore choisi "
                                 "(il sera réglé sur la validation marocaine).")
            scores, noms = scores_classes(modele, cars)
            relu, infos_v2["S1"] = structure_maroc(scores, noms, lignes, seuil)
            if relu is not None:
                type_plaque, finales = TYPE_MAROC, relu
    if type_plaque == TYPE_MAROC and OPTIONS_MAROC["traits_fins"]:   # S1-bis (désactivée par défaut)
        finales, boites, lignes, barres, infos_v2["S1_bis"] = recuperer_traits_fins(
            seg, finales, boites, lignes, barres, modele)
    avant_correction = list(finales)
    if correction and type_plaque != TYPE_MAROC:
        finales = corriger_par_position(finales, lignes)
    if type_plaque == TYPE_WW:   # tout ce qui précède WW est un chiffre
        finales = [LETTRE_VERS_CHIFFRE.get(c, c) for c in finales[:-2]] + ["W", "W"]

    if type_plaque == TYPE_MAROC:
        texte = _texte_maroc(finales, boites, lignes, barres)
    else:
        texte = "".join(finales)
    return {"texte": texte, "affichage": codes_vers_affichage(texte) if type_plaque != TYPE_LATINE else texte,
            "type": type_plaque, "classes_toutes": toutes, "classes_avant_correction": avant_correction,
            "classes": finales, "segmentation": seg, "nb_barres": len(barres),
            "boites": boites,            # = seg["boites"], sauf si S1-bis a ajouté un trait
            "maroc_v2": infos_v2,        # infos de S1 / S2 (et S1-bis si activée)
            "duree_lecture_s": time.perf_counter() - debut}


def lire_image(image_bgr, correction=True):
    """Image originale -> toutes les plaques lues (la plus sûre en premier)."""
    from src.detection import detecter_plaques
    debut = time.perf_counter()
    det = detecter_plaques(image_bgr)
    plaques = []
    for p in det["plaques"]:
        plaque, boite_marge = rogner_avec_marge(image_bgr, p["boite"])
        if plaque.size == 0:
            continue
        lecture = lire_plaque(plaque, correction)
        lecture.update({"boite": p["boite"], "boite_avec_marge": boite_marge,
                        "confiance": p["confiance"], "plaque": plaque, "boite_320": p["boite_320"]})
        plaques.append(lecture)
    return {"plaques": plaques, "image_320": det["image_320"], "infos": det["infos"],
            "duree_yolo_s": det["duree_yolo_s"], "duree_totale_s": time.perf_counter() - debut}


# ---------------------------------------------------------------------------
# Évaluation sur Hugging Face (plaques latines : boîtes + textes)
# ---------------------------------------------------------------------------
def distance_edition(a, b):
    """Nombre minimum d'ajouts, suppressions ou remplacements pour passer de a à b
    (distance de Levenshtein)."""
    prec = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cour = [i]
        for j, cb in enumerate(b, 1):
            cour.append(min(prec[j] + 1, cour[j - 1] + 1, prec[j - 1] + (ca != cb)))
        prec = cour
    return prec[-1]


CAUSES = ["correcte", "trop petite (< 30 px)", "non détectée", "mauvaise segmentation", "caractère mal lu"]


def evaluer_hf(split="validation", limite=None):
    """Une ligne par plaque Hugging Face gardée (texte de 4 à 10 caractères).

    Chaque plaque reçoit UNE cause, dans cet ordre (pour ne compter chaque
    limite qu'une fois) :
      trop petite (< 30 px) > non détectée > mauvaise segmentation > caractère mal lu
    """
    from src import recognition
    from src.detection import iou
    from src.segmentation import FORMAT_VN, RATIO_2_LIGNES

    plaques = [p for p in recognition.charger_hf(split) if p["rejet"] is None]
    if limite:
        plaques = plaques[:limite]
    lectures, durees, lignes = {}, [], []
    for p in plaques:
        if p["image_id"] not in lectures:
            image = recognition.decoder_image(p["image_bytes"])
            lectures[p["image_id"]] = lire_image(image)
            durees.append(lectures[p["image_id"]]["duree_totale_s"])
        lu = lectures[p["image_id"]]
        vraie, vrai_texte = p["boite"], p["texte"]
        largeur, hauteur = vraie[2] - vraie[0], max(1, vraie[3] - vraie[1])
        ligne = {"split": split, "image_id": p["image_id"], "indice": p["indice"], "vrai_texte": vrai_texte,
                 "largeur_px": largeur, "format_vn": bool(FORMAT_VN.fullmatch(p["texte_original"].strip())),
                 "deux_lignes_probable": largeur / hauteur < RATIO_2_LIGNES}
        candidats = [(iou(vraie, q["boite"]), k) for k, q in enumerate(lu["plaques"])]
        meilleur, k = max(candidats, default=(0.0, None))
        if meilleur >= 0.5:
            q = lu["plaques"][k]
            lu_texte = recognition.normaliser_texte(q["texte"]) if q["type"] != TYPE_MAROC else q["texte"]
            sans_corr = "".join(q["classes_avant_correction"]) if q["type"] != TYPE_MAROC else q["texte"]
            ligne.update({"detectee": True, "iou": round(meilleur, 3), "texte_lu": lu_texte,
                          "texte_sans_correction": recognition.normaliser_texte(sans_corr),
                          "type": q["type"], "nb_caracteres": len(q["classes"]),
                          "classes_avant": "".join(q["classes_avant_correction"]),
                          "classes_apres": "".join(q["classes"]),
                          "lignes_caracteres": "".join(str(x) for x in q["segmentation"]["lignes"]),
                          "ecart_S1": q["maroc_v2"].get("S1", {}).get("ecart")})   # None si S1 désactivée
        else:
            ligne.update({"detectee": False, "iou": round(meilleur, 3), "texte_lu": "",
                          "texte_sans_correction": "", "type": "", "nb_caracteres": 0})
        ligne["distance"] = distance_edition(ligne["texte_lu"], vrai_texte)
        ligne["distance_sans_correction"] = distance_edition(ligne["texte_sans_correction"], vrai_texte)
        ligne["exacte"] = ligne["texte_lu"] == vrai_texte
        ligne["exacte_sans_correction"] = ligne["texte_sans_correction"] == vrai_texte
        if ligne["exacte"]:
            cause = "correcte"
        elif largeur < 30:
            cause = "trop petite (< 30 px)"
        elif not ligne["detectee"]:
            cause = "non détectée"
        elif ligne["nb_caracteres"] != len(vrai_texte):
            cause = "mauvaise segmentation"
        else:
            cause = "caractère mal lu"
        ligne["cause"] = cause
        lignes.append(ligne)
    return lignes, durees


def resumer_hf(lignes):
    """% de plaques entièrement justes et taux d'erreur caractère (CER)."""
    from collections import Counter

    def bloc(L):
        if not L:
            return None
        n_car = sum(len(l["vrai_texte"]) for l in L)
        return {"plaques": len(L),
                "exactes": round(sum(l["exacte"] for l in L) / len(L), 4),
                "exactes_sans_correction": round(sum(l["exacte_sans_correction"] for l in L) / len(L), 4),
                "CER": round(sum(l["distance"] for l in L) / n_car, 4),
                "CER_sans_correction": round(sum(l["distance_sans_correction"] for l in L) / n_car, 4),
                "causes": dict(Counter(l["cause"] for l in L))}
    return {"toutes": bloc(lignes),
            "format vietnamien, 1 ligne": bloc([l for l in lignes if l["format_vn"] and not l["deux_lignes_probable"]]),
            "1 ligne": bloc([l for l in lignes if not l["deux_lignes_probable"]]),
            "2 lignes": bloc([l for l in lignes if l["deux_lignes_probable"]]),
            "types_lus": dict(Counter(l["type"] or "non détectée" for l in lignes))}


def galerie_erreurs(lignes, split, chemin, n_par_cause=6, seed=config.SEED):
    """Figure : quelques plaques par cause d'échec (vrai texte / texte lu).
    Les plaques sont tirées au hasard (graine fixe) parmi chaque cause."""
    import random

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src import recognition
    causes = [c for c in CAUSES if c != "correcte"]
    rng = random.Random(seed)
    choix = {c: rng.sample([l for l in lignes if l["cause"] == c],
                           min(n_par_cause, sum(l["cause"] == c for l in lignes))) for c in causes}
    voulues = {(str(l["image_id"]), int(l["indice"])) for L in choix.values() for l in L}
    images = {(str(p["image_id"]), p["indice"]): p for p in recognition.charger_hf(split)
              if (str(p["image_id"]), p["indice"]) in voulues}
    fig, axes = plt.subplots(len(causes), n_par_cause, figsize=(2.6 * n_par_cause, 1.9 * len(causes)))
    for i, c in enumerate(causes):
        total = sum(l["cause"] == c for l in lignes)
        for j in range(n_par_cause):
            ax = axes[i, j]
            ax.axis("off")
            if j >= len(choix[c]):
                continue
            l = choix[c][j]
            p = images[(str(l["image_id"]), int(l["indice"]))]
            plaque, _ = rogner_avec_marge(recognition.decoder_image(p["image_bytes"]), p["boite"])
            if plaque.size:
                ax.imshow(cv2.cvtColor(plaque, cv2.COLOR_BGR2RGB))
            ax.set_title(f"vrai : {l['vrai_texte']}\nlu : {l['texte_lu'] or '—'}  ({l['largeur_px']} px)", fontsize=7)
        axes[i, 0].text(-0.08, 0.5, f"{c}\n({total})", transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0.1, 0, 1, 1))
    fig.savefig(chemin, dpi=80)
    plt.close(fig)
    return chemin


# ---------------------------------------------------------------------------
# Évaluation sur les plaques marocaines annotées à la main
# ---------------------------------------------------------------------------
def normaliser_maroc(texte):
    """Pour comparer : on garde seulement les caractères (sans espaces, « | » ni « / »).
    Les barres sont des séparateurs : la plaque est identifiée par ses chiffres et sa lettre."""
    import re
    return re.sub(r"[ |/]", "", texte.strip().upper())


def en_classes(texte_normalise, lettre_arabe):
    """« 68254H6 » -> ["6","8","2","5","4","ar_H","6"] si lettre_arabe, sinon "H" latin.
    Sert à comparer CLASSE par classe : un « H » latin lu à la place de la lettre
    arabe هـ ne doit pas compter comme juste."""
    return [f"ar_{c}" if (c.isalpha() and lettre_arabe) else c for c in texte_normalise]


def evaluer_maroc(chemin_csv, split):
    """Une ligne par plaque annotée. Les plaques « ? » (illisibles) sont exclues
    du score et comptées à part ; les lignes encore vides sont « non annotées ».
    Même ordre de causes que pour Hugging Face.
    Comparaison stricte : sur une plaque normale, la lettre doit être lue comme
    une classe ARABE (type « Maroc normale ») ; sur une WW, comme des W latins."""
    from src.detection import iou
    from src.recognition import FORMAT_WW, plus_grande_boite
    lignes = []
    for r in csv.DictReader(open(chemin_csv, encoding="utf-8-sig")):
        vrai = normaliser_maroc(r["texte"])
        chemin = config.YOLO_DATASET_DIR / "images" / split / r["image"]
        ligne = {"image": r["image"], "texte_annote": r["texte"], "vrai_texte": vrai}
        if not vrai:
            ligne.update({"cause": "non annotée", "exacte": None})
            lignes.append(ligne)
            continue
        if vrai == "?":
            ligne.update({"cause": "illisible (exclue)", "exacte": None})
            lignes.append(ligne)
            continue
        image = cv2.imread(str(chemin))
        boite, _ = plus_grande_boite(chemin, image)
        lu = lire_image(image)
        candidats = [(iou(boite, q["boite"]), k) for k, q in enumerate(lu["plaques"])]
        meilleur, k = max(candidats, default=(0.0, None))
        largeur = boite[2] - boite[0]
        # genre annoté : WW, normale (avec barres), ou latine (plaque étrangère dans la base marocaine)
        genre = "provisoire WW" if FORMAT_WW.fullmatch(vrai) else "normale" if "|" in r["texte"] else "latine"
        ligne.update({"genre": genre,
                      "largeur_px": round(largeur), "iou": round(meilleur, 3)})
        if meilleur >= 0.5:
            q = lu["plaques"][k]
            ligne.update({"detectee": True, "texte_lu": q["texte"], "lu_normalise": normaliser_maroc(q["texte"]),
                          "type": q["type"], "nb_caracteres": len([c for c in q["classes"] if c != "|"]),
                          "nb_barres": q["nb_barres"], "angle": round(q["segmentation"].get("angle", 0), 1),
                          "ecart_S1": q["maroc_v2"].get("S1", {}).get("ecart"),
                          "traits_S1_bis": len(q["maroc_v2"].get("S1_bis", []))})
        else:
            ligne.update({"detectee": False, "texte_lu": "", "lu_normalise": "", "type": "", "nb_caracteres": 0})
        vrai_cl = en_classes(vrai, lettre_arabe=ligne["genre"] == "normale")
        lu_cl = en_classes(ligne["lu_normalise"], lettre_arabe=ligne["type"] == TYPE_MAROC)
        ligne["distance"] = distance_edition(lu_cl, vrai_cl)
        ligne["exacte"] = lu_cl == vrai_cl
        if ligne["exacte"]:
            cause = "correcte"
        elif largeur < 30:
            cause = "trop petite (< 30 px)"
        elif not ligne["detectee"]:
            cause = "non détectée"
        elif ligne["nb_caracteres"] != len(vrai):
            cause = "mauvaise segmentation"
        else:
            cause = "caractère mal lu"
        ligne["cause"] = cause
        lignes.append(ligne)
    return lignes


def score_plaques_uniques(L):
    """Une voiture photographiée plusieurs fois ne compte qu'une fois.
    Même texte annoté = même voiture (les « ? » sont exclus avant, jamais regroupés).
    Chaque voiture pèse 1 : sa part de photos exactes et son CER (erreurs / caractères
    sur ses photos), puis moyenne sur les voitures."""
    from collections import defaultdict
    groupes = defaultdict(list)
    for l in L:
        groupes[l["vrai_texte"]].append(l)
    ex = [sum(l["exacte"] for l in g) / len(g) for g in groupes.values()]
    cer = [sum(l["distance"] for l in g) / sum(len(l["vrai_texte"]) for l in g) for g in groupes.values()]
    n = max(1, len(groupes))
    return {"plaques_uniques": len(groupes),
            "photos_par_plaque_max": max((len(g) for g in groupes.values()), default=0),
            "exactes": round(sum(ex) / n, 4), "CER": round(sum(cer) / n, 4)}


def resumer_maroc(lignes):
    from collections import Counter
    L = [l for l in lignes if l["exacte"] is not None]
    n_car = sum(len(l["vrai_texte"]) for l in L)
    return {"plaques_lisibles": len(L),
            "illisibles_exclues": sum(l["cause"] == "illisible (exclue)" for l in lignes),
            "non_annotees": sum(l["cause"] == "non annotée" for l in lignes),
            "uniques": score_plaques_uniques(L),
            "exactes": round(sum(l["exacte"] for l in L) / max(1, len(L)), 4),
            "CER": round(sum(l["distance"] for l in L) / max(1, n_car), 4),
            "causes": dict(Counter(l["cause"] for l in L)),
            "types_lus": dict(Counter(l["type"] or "non détectée" for l in L)),
            "genres": dict(Counter(l["genre"] for l in L)),
            "type_juste": sum(l["type"] == {"provisoire WW": TYPE_WW, "normale": TYPE_MAROC,
                                            "latine": TYPE_LATINE}[l["genre"]] for l in L)}


# ---------------------------------------------------------------------------
# Traits verticaux : barre « | », chiffre « 1 », lettre أ (ar_A)
# ---------------------------------------------------------------------------
TRAITS = ["|", "1", "ar_A"]


def _jetons(texte, lettre_arabe):
    """« 1071|A|72 » -> ["1","0","7","1","|","ar_A","|","7","2"] (barres gardées)."""
    import re
    t = re.sub(r"[ /]", "", (texte or "").strip().upper())
    return [f"ar_{c}" if (c.isalpha() and lettre_arabe) else c for c in t]


def aligner(lu, vrai):
    """Alignement de Levenshtein : liste de paires (jeton vrai ou None, jeton lu ou None)."""
    n, m = len(vrai), len(lu)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (vrai[i - 1] != lu[j - 1]))
    paires, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (vrai[i - 1] != lu[j - 1]):
            paires.append((vrai[i - 1], lu[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            paires.append((vrai[i - 1], None)); i -= 1
        else:
            paires.append((None, lu[j - 1])); j -= 1
    return paires[::-1]


def compter_traits(lignes):
    """Pour chaque trait vertical annoté (« | », « 1 », أ) : lu à la bonne place,
    lu comme un autre trait, lu comme autre chose, ou perdu. Et les traits lus en trop.
    Photos lisibles et détectées seulement."""
    from collections import Counter
    res = {t: Counter() for t in TRAITS}
    for l in lignes:
        if l["exacte"] is None:
            continue
        vrai = _jetons(l["texte_annote"], l.get("genre") == "normale")
        lu = _jetons(l.get("texte_lu", ""), l.get("type") == TYPE_MAROC)
        for v, p in aligner(lu, vrai):
            if v in TRAITS:
                res[v]["annotes"] += 1
                if p == v:
                    res[v]["bonne place"] += 1
                elif p in TRAITS:
                    res[v][f"lu « {p} »"] += 1
                elif p is None:
                    res[v]["perdu"] += 1
                else:
                    res[v]["lu autre caractère"] += 1
            elif p in TRAITS:
                res[p]["lu en trop"] += 1
    return {t: dict(c) for t, c in res.items()}

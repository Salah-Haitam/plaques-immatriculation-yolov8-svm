"""
recognition.py — PHASE 4 : Reconnaissance et évaluation de la plaque complète
(responsable : Salah-Eddine Haitam)

Pour l'instant : chargement et filtrage des données de test Hugging Face.
(La reconstruction de la chaîne sera ajoutée en phase 4.)
"""
import io
import json
import re
from collections import Counter

import numpy as np

from src import config

LONGUEUR_MIN, LONGUEUR_MAX = 4, 10
# Plaque marocaine provisoire (véhicule neuf) : 1 à 6 chiffres puis "WW", sans barres
FORMAT_WW = re.compile(r"\d{1,6}WW")


def normaliser_texte(texte):
    """Garde seulement lettres et chiffres, en majuscules.
    Exemple : '51G-513.32' -> '51G51332'  ;  'MH 20 EE 7598' -> 'MH20EE7598'
    """
    return re.sub(r"[^A-Z0-9]", "", texte.upper())


def raison_rejet(texte_normalise):
    """Pourquoi une plaque est retirée du test (None = gardée)."""
    if len(texte_normalise) < LONGUEUR_MIN:
        return f"trop court (< {LONGUEUR_MIN} caractères)"
    if len(texte_normalise) > LONGUEUR_MAX:
        return f"trop long (> {LONGUEUR_MAX} caractères)"
    return None


def charger_hf(split="test", avec_images=True):
    """Lit le fichier parquet Hugging Face avec polars.

    (La librairie "datasets" ne peut pas être utilisée sur notre machine
    Windows : une règle de sécurité bloque sa dépendance pyarrow. Le
    contenu lu est exactement le même.)

    Retourne une liste de plaques : 1 élément = 1 plaque (une image peut en
    contenir plusieurs), avec son texte d'origine, son texte normalisé et
    la raison éventuelle de rejet.
    """
    import polars as pl
    colonnes = ["image_id", "width", "height", "bbox", "target"] + (["image"] if avec_images else [])
    df = pl.read_parquet(config.HF_DIR / f"{split}.parquet", columns=colonnes)
    plaques = []
    for ligne in df.iter_rows(named=True):
        nb = len(ligne["target"])
        for k, (boite, texte) in enumerate(zip(ligne["bbox"], ligne["target"])):
            norm = normaliser_texte(texte)
            p = {"image_id": ligne["image_id"], "indice": k, "nb_plaques_image": nb,
                 "boite": [int(round(v)) for v in boite], "texte_original": texte,
                 "texte": norm, "rejet": raison_rejet(norm)}
            if avec_images:
                p["image_bytes"] = ligne["image"]["bytes"]
            plaques.append(p)
    return plaques


def decoder_image(image_bytes):
    """Octets PNG/JPG -> image OpenCV (BGR)."""
    import cv2
    return cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)


def bilan_filtre_hf(split="test"):
    """Compte les plaques gardées / retirées et pourquoi (pour le rapport)."""
    plaques = charger_hf(split, avec_images=False)
    raisons = Counter(p["rejet"] or "gardée" for p in plaques)
    exemples = {}
    for p in plaques:
        if p["rejet"] and len(exemples.setdefault(p["rejet"], [])) < 12:
            exemples[p["rejet"]].append(p["texte_original"])
    return {"split": split, "plaques_total": len(plaques),
            "images_total": len({p["image_id"] for p in plaques}),
            "plaques_gardees": raisons["gardée"],
            "plaques_retirees": len(plaques) - raisons["gardée"],
            "raisons": {k: v for k, v in raisons.items() if k != "gardée"},
            "exemples_retires": exemples}


def codes_vers_affichage(texte):
    """Texte saisi avec les codes latins -> affichage avec les lettres arabes.

    Exemples :  "12345|B|6"   -> "12345 | ب | 6"
                "B|6/12345"   -> "ب | 6  /  12345"   (2 lignes)
                "AL652AE"     -> "AL652AE"           (plaque étrangère)
                "609008WW"    -> "609008 WW"         (marocaine provisoire)
    Seules les plaques marocaines (avec des barres "|") sont traduites : un
    W entre deux barres est la lettre arabe و ; un W sans barres (plaque WW,
    plaque étrangère) est la lettre latine W.
    """
    if FORMAT_WW.fullmatch(texte):
        return texte[:-2] + " WW"
    if "|" not in texte:
        return texte
    lignes = []
    for ligne in texte.split("/"):
        morceaux = [m.strip() for m in ligne.split("|")]
        morceaux = [config.LETTRES_ARABES.get(m, m) for m in morceaux]
        lignes.append(" | ".join(morceaux))
    return "  /  ".join(lignes)


def plaques_test_maroc_officiel():
    """Images marocaines du test officiel = toutes, sauf les 12 exclues
    (regardées pendant le réglage de la segmentation)."""
    exclues = {l.strip() for l in config.MAROC_TEST_EXCLUES.read_text(encoding="utf-8").splitlines()
               if l.strip() and not l.startswith("#")}
    images = sorted((config.YOLO_DATASET_DIR / "images" / "test").glob("ma_*.jpg"))
    return [p for p in images if p.name not in exclues]


def plaques_val_maroc(n=30, seed=config.SEED):
    """30 images marocaines de la validation, tirées au hasard (graine fixe)."""
    import random
    images = sorted((config.YOLO_DATASET_DIR / "images" / "val").glob("ma_*.jpg"))
    return sorted(random.Random(seed).sample(images, n))


def plus_grande_boite(chemin_image, image):
    """Vraie boîte (pixels) de la plus grande plaque de l'image."""
    H, W = image.shape[:2]
    label = chemin_image.parent.parent.parent / "labels" / chemin_image.parent.name / (chemin_image.stem + ".txt")
    boites = [list(map(float, l.split()[1:])) for l in label.read_text().splitlines() if l.strip()]
    x, y, w, h = max(boites, key=lambda b: b[2] * b[3])
    return ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H), len(boites)


def preparer_annotation(ecraser=False):
    """Prépare les fichiers à remplir PAR LE BINÔME (jamais par le programme) :
      - data/morocco_val_labels.csv  (30 plaques de validation)
      - data/morocco_test_labels.csv (53 plaques du test officiel)
    colonnes : image,texte (texte vide), encodage UTF-8 ;
    et, pour chaque plaque, l'image rognée (vraie boîte + marge de 8 %) dans
    results/a_annoter/val/ et results/a_annoter/test/.
    Si une image contient plusieurs plaques, on prend la plus grande.
    """
    import csv
    import cv2
    from src.segmentation import rogner_avec_marge

    bilan = {}
    for nom, images, csv_path in (("val", plaques_val_maroc(), config.MAROC_VAL_LABELS_CSV),
                                  ("test", plaques_test_maroc_officiel(), config.MAROC_LABELS_CSV)):
        if csv_path.exists() and not ecraser:
            deja = [r for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")) if r.get("texte", "").strip()]
            if deja:
                raise FileExistsError(f"{csv_path} contient déjà {len(deja)} textes : on ne l'écrase pas")
        dossier = config.A_ANNOTER_DIR / nom
        dossier.mkdir(parents=True, exist_ok=True)
        for ancien in dossier.glob("*.png"):
            ancien.unlink()
        plusieurs = []
        for chemin in images:
            image = cv2.imread(str(chemin))
            boite, nb = plus_grande_boite(chemin, image)
            if nb > 1:
                plusieurs.append(chemin.name)
            plaque, _ = rogner_avec_marge(image, boite)
            cv2.imwrite(str(dossier / (chemin.stem + ".png")), plaque)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "texte"])
            for chemin in images:
                w.writerow([chemin.name, ""])
        bilan[nom] = {"plaques": len(images), "images_a_plusieurs_plaques": plusieurs}
    return bilan


def completer_val_maroc():
    """Ajoute à data/morocco_val_labels.csv TOUTES les photos marocaines de la
    validation qui n'y sont pas encore (texte vide, à remplir par le binôme).

    Les lignes déjà présentes (et leurs textes) ne sont pas touchées : les
    nouvelles sont ajoutées à la fin, pour ne pas décaler les plages déjà
    réparties. Les images rognées (vraie boîte + 8 %) vont dans
    results/a_annoter/val/.
    """
    import csv
    import os

    import cv2
    from src.segmentation import rogner_avec_marge

    chemin = config.MAROC_VAL_LABELS_CSV
    lignes = list(csv.DictReader(open(chemin, encoding="utf-8-sig")))
    deja = {l["image"] for l in lignes}
    nouvelles = [p for p in sorted((config.YOLO_DATASET_DIR / "images" / "val").glob("ma_*.jpg"))
                 if p.name not in deja]
    dossier = config.A_ANNOTER_DIR / "val"
    for p in nouvelles:
        image = cv2.imread(str(p))
        boite, _ = plus_grande_boite(p, image)
        cv2.imwrite(str(dossier / (p.stem + ".png")), rogner_avec_marge(image, boite)[0])
        lignes.append({"image": p.name, "texte": ""})
    temporaire = chemin.with_suffix(".tmp")
    with open(temporaire, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "texte"])
        w.writeheader()
        w.writerows(lignes)
    os.replace(temporaire, chemin)
    return {"avant": len(deja), "ajoutees": len(nouvelles), "total": len(lignes)}


def preparer_verification_hf(n=100, seed=config.SEED, ecraser=False):
    """Prépare la vérification À LA MAIN de n textes du TEST Hugging Face.

    On tire n plaques au hasard (graine fixe) parmi les plaques gardées
    (texte de 4 à 10 caractères). Pour chacune : l'image rognée avec la
    VRAIE boîte (+ 8 % de marge) et le texte Hugging Face. AUCUNE prédiction
    du système n'est calculée ni montrée : la vérification ne doit pas être
    influencée par ce que le système lit.
    Fichiers : data/hf_test_verification.csv (verdict et correction vides)
               results/a_verifier_hf_test/<image_id>_<indice>.png
    """
    import csv
    import random

    import cv2
    from src.segmentation import rogner_avec_marge

    chemin_csv = config.HF_VERIF_CSV
    if chemin_csv.exists() and not ecraser:
        deja = [r for r in csv.DictReader(open(chemin_csv, encoding="utf-8-sig")) if r.get("verdict", "").strip()]
        if deja:
            raise FileExistsError(f"{chemin_csv} contient déjà {len(deja)} verdicts : on ne l'écrase pas")
    plaques = [p for p in charger_hf("test") if p["rejet"] is None]
    tirage = sorted(random.Random(seed).sample(range(len(plaques)), n))
    dossier = config.A_VERIFIER_HF_DIR
    dossier.mkdir(parents=True, exist_ok=True)
    for ancien in dossier.glob("*.png"):
        ancien.unlink()
    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "indice", "texte_hf", "texte_hf_normalise", "verdict", "correction"])
        for k in tirage:
            p = plaques[k]
            plaque, _ = rogner_avec_marge(decoder_image(p["image_bytes"]), p["boite"])
            cv2.imwrite(str(dossier / f"{p['image_id']}_{p['indice']}.png"), plaque)
            w.writerow([p["image_id"], p["indice"], p["texte_original"], p["texte"], "", ""])
    return {"plaques": n, "parmi": len(plaques), "csv": str(chemin_csv), "images": str(dossier)}


if __name__ == "__main__":
    bilan = bilan_filtre_hf("test")
    (config.RESULTS_DIR / "hf_filtre_test.json").write_text(
        json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(bilan, ensure_ascii=False, indent=2))

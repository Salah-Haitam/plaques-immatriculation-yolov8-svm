"""
detection.py — PHASE 2a : Détection de la plaque avec YOLOv8-nano
(responsable : Chouaib Iktache)

Contenu :
  - entrainer()          : entraîne YOLOv8n sur la base fusionnée (CPU par défaut)
  - evaluer()            : mAP@0.5, mAP@0.5:0.95, précision, rappel
                           (scores séparés plaques latines / marocaines)
  - detecter_plaques()   : image -> 320x320 -> YOLO -> boîtes dans l'image ORIGINALE
"""
import time
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.preprocessing import boite_vers_originale, redimensionner_320

DOSSIER_RUNS = config.MODELS_DIR / "yolo_runs"
NOM_RUN = "plaques_yolov8n"
POIDS_FINAUX = config.MODELS_DIR / "yolo_plaques.pt"   # copie du meilleur modèle


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
def entrainer(epoques=config.YOLO_EPOQUES, batch=config.YOLO_BATCH):
    """Entraîne YOLOv8n en partant de poids déjà entraînés sur COCO.

    "Transfer learning" : le modèle sait déjà reconnaître des formes, des
    bords, des voitures... On lui apprend seulement à repérer les plaques,
    comme un dessinateur expérimenté à qui on apprend un nouveau sujet.
    """
    from ultralytics import YOLO
    config.fixer_seeds()
    modele = YOLO(str(config.MODELS_DIR / config.YOLO_MODELE_BASE))
    modele.train(
        data=str(config.YOLO_YAML),
        epochs=epoques,
        imgsz=config.IMG_SIZE,        # 320 x 320, comme imposé par le sujet
        batch=batch,
        device=config.DEVICE,         # "cpu" par défaut
        seed=config.SEED,
        deterministic=True,
        workers=2,
        project=str(DOSSIER_RUNS),
        name=NOM_RUN,
        exist_ok=True,
        plots=True,                   # courbes d'entraînement + exemples
        verbose=True,
    )
    meilleur = DOSSIER_RUNS / NOM_RUN / "weights" / "best.pt"
    POIDS_FINAUX.write_bytes(meilleur.read_bytes())
    return POIDS_FINAUX


# ---------------------------------------------------------------------------
# Évaluation (scores globaux, latins, marocains)
# ---------------------------------------------------------------------------
def _yaml_sous_ensemble(split, prefixe, nom):
    """Crée un petit data.yaml qui ne contient qu'une source (kg_ ou ma_)."""
    images = sorted((config.YOLO_DATASET_DIR / "images" / split).glob(prefixe + "*"))
    liste = config.YOLO_DATASET_DIR / f"{split}_{nom}.txt"
    liste.write_text("\n".join(p.as_posix() for p in images), encoding="utf-8")
    yaml = config.YOLO_DATASET_DIR / f"data_{split}_{nom}.yaml"
    yaml.write_text(f"path: {config.YOLO_DATASET_DIR.as_posix()}\n"
                    f"train: {liste.as_posix()}\nval: {liste.as_posix()}\n"
                    "nc: 1\nnames: ['plate']\n", encoding="utf-8")
    return yaml, len(images)


def evaluer(poids=POIDS_FINAUX, split="test"):
    """Retourne un tableau de scores : tout / latines (Kaggle) / marocaines."""
    from ultralytics import YOLO
    modele = YOLO(str(poids))
    lignes = []
    for nom, prefixe in (("toutes", ""), ("latines", "kg_"), ("marocaines", "ma_")):
        yaml, n = _yaml_sous_ensemble(split, prefixe, nom)
        r = modele.val(data=str(yaml), split="val", imgsz=config.IMG_SIZE,
                       batch=config.YOLO_BATCH, device=config.DEVICE,
                       conf=0.001, plots=False, verbose=False,
                       project=str(DOSSIER_RUNS), name=f"eval_{split}_{nom}", exist_ok=True)
        lignes.append({"jeu": nom, "images": n,
                       "precision": r.box.mp, "rappel": r.box.mr,
                       "mAP50": r.box.map50, "mAP50_95": r.box.map})
    return lignes


# ---------------------------------------------------------------------------
# Détection sur une image (utilisée par le pipeline complet)
# ---------------------------------------------------------------------------
_MODELE_CACHE = {}


def charger_modele(poids=POIDS_FINAUX):
    """Charge YOLO une seule fois (le chargement prend du temps)."""
    from ultralytics import YOLO
    cle = str(poids)
    if cle not in _MODELE_CACHE:
        _MODELE_CACHE[cle] = YOLO(cle)
    return _MODELE_CACHE[cle]


def detecter_plaques(image_bgr, poids=POIDS_FINAUX, conf=config.YOLO_CONF):
    """Image originale -> liste de plaques détectées.

    Étapes :
      1. on réduit l'image en 320x320 (phase 1)
      2. YOLO cherche les plaques dans l'image 320x320
      3. on remet chaque boîte à l'échelle de l'image ORIGINALE
      4. on rogne la plaque dans l'ORIGINALE (meilleure résolution)
    """
    modele = charger_modele(poids)
    image_320, infos = redimensionner_320(image_bgr)
    debut = time.perf_counter()
    resultat = modele.predict(image_320, imgsz=config.IMG_SIZE, conf=conf,
                              device=config.DEVICE, verbose=False)[0]
    duree = time.perf_counter() - debut

    plaques = []
    for boite, score in zip(resultat.boxes.xyxy.cpu().numpy(), resultat.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = boite_vers_originale(boite, infos, image_bgr.shape[:2])
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        plaques.append({"boite_320": [float(v) for v in boite],
                        "boite": (x1, y1, x2, y2),
                        "confiance": float(score),
                        "plaque": image_bgr[y1:y2, x1:x2].copy()})
    # la plus sûre en premier
    plaques.sort(key=lambda p: -p["confiance"])
    return {"image_320": image_320, "infos": infos, "plaques": plaques, "duree_yolo_s": duree}


# ---------------------------------------------------------------------------
# Analyse plaque par plaque : lesquelles sont ratées (faux négatifs) ?
# ---------------------------------------------------------------------------
def iou(a, b):
    """Recouvrement entre 2 boîtes (0 = aucun, 1 = identiques).
    IoU = surface commune / surface totale couverte par les deux boîtes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def analyser_plaques(split="test", poids=POIDS_FINAUX, seuil_iou=0.5, conf=config.YOLO_CONF):
    """Passe chaque image du split dans detecter_plaques() (le vrai pipeline :
    320x320 -> YOLO -> retour à l'original) et dit, pour chaque vraie plaque,
    si elle a été trouvée (IoU >= 0,5 avec une boîte prédite) ou ratée.

    Retourne (plaques, images) :
      - plaques : 1 ligne par vraie plaque (source, taille en px, trouvée ?)
      - images  : 1 ligne par image (temps YOLO, nb de fausses détections)
    """
    R = config.YOLO_DATASET_DIR
    plaques, images = [], []
    for chemin in sorted((R / "images" / split).glob("*")):
        im = cv2.imread(str(chemin))
        H, W = im.shape[:2]
        vraies = []
        for l in (R / "labels" / split / (chemin.stem + ".txt")).read_text().splitlines():
            if l.strip():
                _, xc, yc, w, h = map(float, l.split())
                vraies.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
        res = detecter_plaques(im, poids=poids, conf=conf)
        predites = [p["boite"] for p in res["plaques"]]
        utilisees = set()
        for v in vraies:
            # on associe la vraie plaque à la boîte prédite qui la recouvre le mieux
            scores = [(iou(v, p), j) for j, p in enumerate(predites) if j not in utilisees]
            meilleur, j = max(scores, default=(0.0, None))
            trouvee = meilleur >= seuil_iou
            if trouvee:
                utilisees.add(j)
            plaques.append({"fichier": chemin.name, "source": "kaggle" if chemin.name.startswith("kg_") else "maroc",
                            "largeur_px": round(v[2] - v[0]), "hauteur_px": round(v[3] - v[1]),
                            "largeur_img": W, "hauteur_img": H, "iou": round(meilleur, 3),
                            "trouvee": trouvee, "boite": [round(c) for c in v]})
        images.append({"fichier": chemin.name, "duree_yolo_s": res["duree_yolo_s"],
                       "fausses_detections": len(predites) - len(utilisees)})
    return plaques, images


if __name__ == "__main__":
    t0 = time.time()
    entrainer()
    print(f"Entraînement terminé en {(time.time() - t0) / 60:.1f} min")

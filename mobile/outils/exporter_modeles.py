"""
exporter_modeles.py — Prépare les modèles FIGÉS pour l'application Android.

Lancer depuis la racine du projet, avec un Python qui a onnx + onnxruntime :
    python mobile/outils/exporter_modeles.py

Ce que fait le script (aucun réentraînement, aucun réglage changé) :
  1. vérifie le gel (configuration_figee.json) AVANT ;
  2. YOLO figé (models/yolo_plaques.pt) -> ONNX 320x320, même poids ;
  3. SVM figé (models/caracteres_svm_hog.joblib) -> fichier binaire simple
     (vecteurs de support, coefficients, constantes) lisible en Kotlin ;
  4. contrôles :
       - ONNX contre PyTorch sur des images de VALIDATION (mêmes boîtes) ;
       - HOG + SVM NumPy (reference_numpy.py, plan du code Kotlin) contre
         scikit-image + scikit-learn ;
  5. écrit assets/modele.json (contrat d'entrée/sortie + empreintes SHA-256) ;
  6. vérifie le gel APRÈS (les fichiers figés n'ont pas bougé).
"""
import hashlib
import json
import shutil
import struct
import sys
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config                                    # noqa: E402
from src.evaluation_finale import verifier_gel            # noqa: E402
import reference_numpy as R                               # noqa: E402

ASSETS = RACINE / "mobile" / "PlaquesMobile" / "app" / "src" / "main" / "assets"
POIDS_YOLO = config.MODELS_DIR / "yolo_plaques.pt"
MODELE_SVM = config.MODELS_DIR / "caracteres_svm_hog.joblib"

def reglages_nms_ultralytics():
    """Seuil d'IoU et nombre maximal de boîtes RÉELLEMENT utilisés par detecter_plaques() (predict d'Ultralytics,
    réglages par défaut non modifiés) : lus dans Ultralytics, pas supposés. Ultralytics 8.4 : IoU 0,5, 1000 boîtes."""
    from src.detection import charger_modele
    modele = charger_modele()
    modele.predict(np.full((config.IMG_SIZE, config.IMG_SIZE, 3), 114, np.uint8), imgsz=config.IMG_SIZE,
                   conf=config.YOLO_CONF, device="cpu", verbose=False)
    return float(modele.predictor.args.iou), int(modele.predictor.args.max_det)


IOU_NMS, MAX_DET = reglages_nms_ultralytics()


def sha256(chemin):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# YOLO : même post-traitement que l'application (ml/Detecteur.kt)
# ---------------------------------------------------------------------------
def nms_comme_ultralytics(sortie, conf=config.YOLO_CONF, iou=None, max_det=None):
    """Sortie ONNX (1, 5, 2100) -> boîtes xyxy dans l'image 320x320 + confiances.
    Même règles qu'Ultralytics : score > conf, tri décroissant stable, NMS glouton (une boîte est supprimée si
    son IoU, calculé en float64, dépasse le seuil), au plus max_det boîtes, ramenées dans [0, 320]."""
    iou = IOU_NMS if iou is None else iou
    max_det = MAX_DET if max_det is None else max_det
    p = sortie[0].T                                   # (2100, 5) : cx, cy, w, h, score
    garde = p[:, 4] > conf
    p = p[garde]
    p = p[np.argsort(-p[:, 4], kind="stable")]
    boites = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                       p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], axis=1)
    retenues = []
    b64 = boites.astype(np.float64)
    for k in range(len(p)):
        b = b64[k]
        ok = True
        for r in retenues:
            a = b64[r]
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if union > 0 and inter / union > iou:
                ok = False
                break
        if ok:
            retenues.append(k)
        if len(retenues) == max_det:
            break
    b = np.clip(boites[retenues], 0, config.IMG_SIZE)
    return b, p[retenues, 4]


def entree_yolo(image_320_bgr):
    """320x320 BGR uint8 -> tenseur 1x3x320x320 RGB float32 dans [0, 1]."""
    rgb = image_320_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def exporter_yolo():
    from ultralytics import YOLO
    chemin = Path(YOLO(str(POIDS_YOLO)).export(format="onnx", imgsz=config.IMG_SIZE, simplify=True,
                                                dynamic=False, device="cpu", verbose=False))
    cible = ASSETS / "yolo_plaques.onnx"
    shutil.move(str(chemin), cible)
    retirer_chemins_locaux(cible)
    return cible


def retirer_chemins_locaux(onnx_chemin):
    """Ultralytics écrit dans les métadonnées de l'ONNX le chemin absolu du data.yaml d'entraînement
    (C:\\Users\\<nom d'utilisateur>\\…). On le remplace par le chemin relatif au projet : seules les métadonnées
    changent, pas le graphe ni les poids (lectures identiques)."""
    import onnx
    modele = onnx.load(str(onnx_chemin))
    racines = {str(RACINE), str(RACINE).replace("\\", "/")}
    for prop in modele.metadata_props:
        for r in racines:
            prop.value = prop.value.replace(r + "\\", "").replace(r + "/", "").replace(r, ".")
        if "\\" in prop.value and "data" in prop.value:
            prop.value = prop.value.replace("\\", "/")
    onnx.save(modele, str(onnx_chemin))
    contenu = Path(onnx_chemin).read_bytes()
    assert Path.home().name.encode() not in contenu, "chemin local encore présent dans l'ONNX"


def controler_yolo(onnx_chemin, n=None):
    """ONNX (onnxruntime) contre PyTorch (detecter_plaques) sur des images de validation."""
    import onnxruntime as ort
    from src.detection import detecter_plaques
    from src.preprocessing import boite_vers_originale, redimensionner_320
    session = ort.InferenceSession(str(onnx_chemin), providers=["CPUExecutionProvider"])
    nom = session.get_inputs()[0].name
    images = sorted((config.YOLO_DATASET_DIR / "images" / "val").glob("*"))   # toute la validation YOLO
    if n:
        images = images[:n]
    ecart_boite, ecart_conf, memes_nombres = 0, 0.0, 0
    for chemin in images:
        im = cv2.imread(str(chemin))
        pt = detecter_plaques(im)["plaques"]
        im320, infos = redimensionner_320(im)
        b320, conf = nms_comme_ultralytics(session.run(None, {nom: entree_yolo(im320)})[0])
        ox = [boite_vers_originale(b, infos, im.shape[:2]) for b in b320]
        ox = [b for b in ox if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
        memes_nombres += len(ox) == len(pt)
        for a, q in zip(ox, pt):
            ecart_boite = max(ecart_boite, max(abs(u - v) for u, v in zip(a, q["boite"])))
        for c, q in zip(conf, pt):
            ecart_conf = max(ecart_conf, abs(float(c) - q["confiance"]))
    return {"images_validation": len(images), "meme_nombre_de_plaques": memes_nombres,
            "ecart_max_boite_px_image_originale": int(ecart_boite), "ecart_max_confiance": round(ecart_conf, 6)}


# ---------------------------------------------------------------------------
# SVM -> binaire
# ---------------------------------------------------------------------------
def exporter_svm():
    sauve = joblib.load(MODELE_SVM)
    assert sauve["descripteur"] == "hog"
    svc = sauve["modele"]
    sv = np.asarray(svc.support_vectors_, dtype=np.float64)
    sv32 = sv.astype(np.float32)
    assert np.array_equal(sv32.astype(np.float64), sv), "vecteurs non représentables en float32"
    n_classes, (n_sv, dim) = len(svc.classes_), sv.shape
    cible = ASSETS / "svm_hog.bin"
    with open(cible, "wb") as f:
        f.write(b"SVMHOG01")
        f.write(struct.pack("<iiid", n_classes, n_sv, dim, float(svc._gamma)))
        f.write(np.asarray(svc.n_support_, dtype="<i4").tobytes())
        f.write(sv32.astype("<f4").tobytes())                                   # sans perte (vérifié)
        f.write(np.asarray(svc._dual_coef_, dtype="<f8").tobytes())             # (n_classes - 1) x n_SV
        f.write(np.asarray(svc._intercept_, dtype="<f8").tobytes())             # une valeur par paire
    return cible, svc, [str(c) for c in svc.classes_]


def controler_svm(svc):
    """HOG + SVM NumPy (plan du code Kotlin) contre scikit-image + scikit-learn."""
    from src.features import descripteur_hog
    X = np.concatenate([np.load(config.DATA_DIR / "caracteres_reels_hf_validation.npz")["X"][:300],
                        np.load(config.DATA_DIR / "caracteres_synthetiques.npz")["X"][::60]])
    F = descripteur_hog(X)
    hog_np = np.array([R.hog(im) for im in X])
    svm = R.SvmRbf(svc)
    n = 150
    sk_s, sk_p = svc.decision_function(F[:n]), svc.predict(F[:n])
    np_s = np.array([svm.scores(f) for f in F[:n]])
    return {"hog_caracteres": len(X), "hog_identiques_au_bit": int((np.abs(F - hog_np).max(axis=1) == 0).sum()),
            "svm_caracteres": n, "svm_predict_identiques": int(sum(a == svm.predire(f) for a, f in zip(sk_p, F[:n]))),
            "svm_ecart_max_scores": float(np.abs(sk_s - np_s).max())}


def main():
    gel = verifier_gel()
    ASSETS.mkdir(parents=True, exist_ok=True)
    print("gel valide (avant) :", gel["date"])
    onnx_chemin = exporter_yolo()
    svm_chemin, svc, classes = exporter_svm()
    ctrl_yolo = controler_yolo(onnx_chemin)
    ctrl_svm = controler_svm(svc)
    print("YOLO ONNX contre PyTorch :", ctrl_yolo)
    print("HOG + SVM NumPy contre scikit :", ctrl_svm)
    contrat = {
        "date_export": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "chaine_figee_le": gel["date"],
        "yolo": {"fichier": onnx_chemin.name, "sha256": sha256(onnx_chemin),
                 "source": "models/yolo_plaques.pt", "source_sha256": sha256(POIDS_YOLO),
                 "entree": "1x3x320x320 float32, RGB, pixels / 255, image réduite avec bandes grises 114",
                 "sortie": "1x5x2100 : cx, cy, w, h, score (repère 320x320)",
                 "confiance_min": config.YOLO_CONF, "iou_nms": IOU_NMS, "max_det": MAX_DET,
                 "nms": "réglages par défaut de predict() d'Ultralytics, lus dans Ultralytics"},
        "svm": {"fichier": svm_chemin.name, "sha256": sha256(svm_chemin),
                "source": "models/caracteres_svm_hog.joblib", "source_sha256": sha256(MODELE_SVM),
                "noyau": "rbf", "gamma": float(svc._gamma), "C": float(svc.C), "classes": classes,
                "descripteur": "HOG 9 orientations, cellules 5x5, blocs 2x2, L2-Hys (324 valeurs)"},
        "reglages": {k: gel["reglages"][k] for k in ("IMG_SIZE", "YOLO_CONF", "MARGE_PLAQUE", "HAUTEUR_CAR_MIN",
                                                    "HAUTEUR_CAR_MAX", "TAILLE_CAR", "BARRE_MAX",
                                                    "HAUTEUR_MIN_LARGE", "ANGLE_MIN", "BANDE_VIDE_MAX")},
        "options_segmentation": gel["options_segmentation"],
        "options_maroc": gel["options_maroc"],
        "controles": {"yolo_onnx_contre_pytorch": ctrl_yolo, "hog_svm_numpy_contre_scikit": ctrl_svm},
    }
    (ASSETS / "modele.json").write_text(json.dumps(contrat, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")   # LF, comme le reste du dépôt
    print("gel valide (après) :", verifier_gel()["date"])
    print("assets écrits dans", ASSETS)


if __name__ == "__main__":
    main()

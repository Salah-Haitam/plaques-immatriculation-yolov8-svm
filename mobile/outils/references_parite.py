"""
references_parite.py — Lot de parité PC <-> téléphone (images de VALIDATION uniquement).

Lancer depuis la racine du projet :
    python mobile/outils/references_parite.py

  1. copie les images du lot dans l'application de test Android
     (app/src/androidTest/assets/parite/), octet pour octet (aucune ré-encodage) :
       - les 63 photos marocaines et les 45 photos Kaggle de la VALIDATION YOLO ;
       - les 100 premières images de la VALIDATION Hugging Face ;
       - les 6 images d'exemple de la démo (validation HF, train/validation marocains) ;
     aucune image de TEST : le test reste réservé à l'évaluation unique ;
  2. lit chaque image avec la chaîne FIGÉE du PC (src/pipeline.lire_image),
     après un décodage cv2.imdecode identique à celui de l'application ;
  3. écrit mobile/parite/references_pc.json (lectures du PC + SHA-256 des images).

Le téléphone relit le même lot (PariteTest.kt) ; comparer_parite.py compare les deux.

Option --sans-ipp : refait les lectures du PC avec Intel IPP désactivé (cv2.ipp.setUseIPP(False)) et les
écrit dans references_pc_sans_ipp.json, sans recopier les images. Sur Windows, OpenCV accélère le
redimensionnement cubique avec IPP, qui arrondit autrement que le code ARM du téléphone : cette référence
sert à vérifier le portage avec le MÊME code OpenCV des deux côtés. Les références officielles restent celles
avec IPP (réglage par défaut, celui de la chaîne figée).
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))

from src import config                                    # noqa: E402
from src.evaluation_finale import verifier_gel            # noqa: E402

DOSSIER_TEST = RACINE / "mobile" / "PlaquesMobile" / "app" / "src" / "androidTest" / "assets" / "parite"
SORTIE = RACINE / "mobile" / "parite" / "references_pc.json"
N_HF = 100


def lot():
    """Liste (nom dans le lot, octets de l'image)."""
    images = []
    val = config.YOLO_DATASET_DIR / "images" / "val"
    for chemin in sorted(val.glob("ma_*")) + sorted(val.glob("kg_*")):
        images.append((chemin.name, chemin.read_bytes()))
    import polars as pl
    hf = pl.read_parquet(config.HF_DIR / "validation.parquet", columns=["image", "image_id"])
    vus = set()
    for ligne in hf.iter_rows(named=True):
        if ligne["image_id"] in vus:
            continue
        vus.add(ligne["image_id"])
        octets = ligne["image"]["bytes"]
        ext = ".png" if octets[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        images.append((f"hf_val_{ligne['image_id']}{ext}", octets))
        if len(vus) == N_HF:
            break
    for chemin in sorted((RACINE / "app" / "exemples").glob("*.jpg")):
        images.append((f"exemple_{chemin.name}", chemin.read_bytes()))
    return images


def en_liste(b):
    return [int(v) for v in b]


def resume_plaque(q):
    seg = q["segmentation"]
    return {"boite": en_liste(q["boite"]), "boite_avec_marge": en_liste(q["boite_avec_marge"]),
            "boite_320": [round(float(v), 3) for v in q["boite_320"]],
            "confiance": round(float(q["confiance"]), 6),
            "texte": q["texte"], "affichage": q["affichage"], "type": q["type"],
            "classes_toutes": [str(c) for c in q["classes_toutes"]],
            "classes": [str(c) for c in q["classes"]],
            "segmentation": {"boites": [en_liste(b) for b in seg["boites"]], "lignes": [int(l) for l in seg["lignes"]],
                             "nb_lignes": int(seg["nb_lignes"]), "texte_clair": bool(seg["texte_clair"]),
                             "angle": round(float(seg.get("angle", 0.0)), 6),
                             "rejets": [[en_liste(b), r] for b, r in seg["rejets"]]},
            "nb_barres": int(q["nb_barres"]),
            "S2": bool(q["maroc_v2"].get("S2", False)),
            "S1": bool(q["maroc_v2"].get("S1", {}).get("structure", False))}


def main():
    gel = verifier_gel()
    from src.pipeline import lire_image
    sans_ipp = "--sans-ipp" in sys.argv
    sortie = SORTIE.with_name("references_pc_sans_ipp.json") if sans_ipp else SORTIE
    if sans_ipp:
        cv2.ipp.setUseIPP(False)
    else:
        if DOSSIER_TEST.exists():
            shutil.rmtree(DOSSIER_TEST)
        DOSSIER_TEST.mkdir(parents=True)
    references, durees = [], []
    for nom, octets in lot():
        if not sans_ipp:
            (DOSSIER_TEST / nom).write_bytes(octets)
        image = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
        debut = time.perf_counter()
        res = lire_image(image)
        durees.append(time.perf_counter() - debut)
        references.append({"image": nom, "sha256": hashlib.sha256(octets).hexdigest(),
                           "taille": [int(image.shape[1]), int(image.shape[0])],
                           "plaques": [resume_plaque(q) for q in res["plaques"]]})
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps({"chaine_figee_le": gel["date"], "opencv": cv2.__version__, "ipp": cv2.ipp.useIPP(),
                                  "images": references,
                                  "duree_mediane_ms_pc": round(1000 * float(np.median(durees)), 1)},
                                 indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")   # LF
    n_plaques = sum(len(r["plaques"]) for r in references)
    print(f"{len(references)} images, {n_plaques} plaques lues sur le PC (IPP : {cv2.ipp.useIPP()}) -> {sortie}")


if __name__ == "__main__":
    main()

"""Précision de lecture sur les images ÉTIQUETÉES du lot de parité : PC (chaîne figée) contre téléphone.

Les deux lectures sont déjà enregistrées (references_pc*.json, resultat_telephone.json) : ce script ne relit
aucune image, il applique seulement les règles de score de la chaîne figée :
  - photos marocaines de validation (ma_*) : textes de data/morocco_val_labels.csv, même règle stricte que
    evaluation_finale.scorer_maroc (plaque = la plus grande vraie boîte, détectée si IoU >= 0,5, « ? » exclues) ;
  - photos Hugging Face de validation (hf_val_*) : textes HF, même règle que pipeline.evaluer_hf
    (une ligne par plaque gardée, détectée si IoU >= 0,5).
Les images kg_* n'ont pas de texte annoté : elles ne comptent que dans la parité.

Les écarts PC / téléphone viennent de l'arrondi du redimensionnement cubique (Intel IPP sur le PC, code ARM sur
le téléphone) : ce script vérifie s'ils changent la précision, dans un sens ou dans l'autre.

    python mobile/outils/precision_parite.py
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))

from src import config, pipeline, recognition  # noqa: E402
from src.detection import iou  # noqa: E402
from src.recognition import FORMAT_WW, plus_grande_boite  # noqa: E402

DOSSIER = RACINE / "mobile" / "parite"
SOURCES = {"PC (chaîne figée)": "references_pc.json", "PC sans IPP": "references_pc_sans_ipp.json",
           "Téléphone": "resultat_telephone.json"}


def charger(nom):
    return {i["image"]: i for i in json.loads((DOSSIER / nom).read_text(encoding="utf-8"))["images"]}


def meilleure(vraie, plaques):
    candidats = [(iou(vraie, q["boite"]), k) for k, q in enumerate(plaques)]
    m, k = max(candidats, default=(0.0, None))
    return plaques[k] if m >= 0.5 else None


def verites_maroc(noms):
    textes = {r["image"]: r["texte"] for r in csv.DictReader(open(config.MAROC_VAL_LABELS_CSV, encoding="utf-8-sig"))}
    v = {}
    for nom in noms:
        vrai = pipeline.normaliser_maroc(textes.get(nom, ""))
        if not vrai or vrai == "?":
            continue
        chemin = config.YOLO_DATASET_DIR / "images" / "val" / nom
        boite, _ = plus_grande_boite(chemin, cv2.imread(str(chemin)))
        genre = "WW" if FORMAT_WW.fullmatch(vrai) else "normale" if "|" in textes[nom] else "latine"
        v[nom] = (boite, vrai, genre)
    return v


def juste_maroc(lu, verite):
    boite, vrai, genre = verite
    q = meilleure(boite, lu["plaques"])
    if q is None:
        return False
    vrai_cl = pipeline.en_classes(vrai, lettre_arabe=genre == "normale")
    lu_cl = pipeline.en_classes(pipeline.normaliser_maroc(q["texte"]), lettre_arabe=q["type"] == pipeline.TYPE_MAROC)
    return lu_cl == vrai_cl


def verites_hf(noms):
    ids = {int(n.split("_")[2].split(".")[0]): n for n in noms}
    return [(ids[p["image_id"]], p["boite"], p["texte"]) for p in recognition.charger_hf("validation")
            if p["rejet"] is None and p["image_id"] in ids]


def juste_hf(lu, boite, vrai):
    q = meilleure(boite, lu["plaques"])
    if q is None:
        return False
    texte = recognition.normaliser_texte(q["texte"]) if q["type"] != pipeline.TYPE_MAROC else q["texte"]
    return texte == vrai


def main():
    lectures = {s: charger(f) for s, f in SOURCES.items() if (DOSSIER / f).exists()}
    noms = next(iter(lectures.values())).keys()
    vm = verites_maroc(sorted(n for n in noms if n.startswith("ma_")))
    vh = verites_hf([n for n in noms if n.startswith("hf_val_")])
    res = {}
    for s, L in lectures.items():
        m = {n: juste_maroc(L[n], v) for n, v in vm.items()}
        h = [juste_hf(L[n], b, t) for n, b, t in vh]
        res[s] = {"maroc": m, "hf": h}
    md = ["# Précision de lecture : PC contre téléphone (images étiquetées du lot de parité)", "",
          f"Photos marocaines de validation annotées et lisibles : {len(vm)} ; "
          f"plaques Hugging Face de validation gardées : {len(vh)} (sur 100 images).", "",
          "| Lecture | Maroc : normales | Maroc : WW | Maroc : étrangères | Maroc : total | HF | Total |",
          "|---|---|---|---|---|---|---|"]
    for s, r in res.items():
        cases = []
        for g in ("normale", "WW", "latine"):
            sel = [ok for n, ok in r["maroc"].items() if vm[n][2] == g]
            cases.append(f"{sum(sel)} / {len(sel)}")
        tm, th = sum(r["maroc"].values()), sum(r["hf"])
        n_tot = len(vm) + len(vh)
        md.append(f"| {s} | " + " | ".join(cases) + f" | {tm} / {len(vm)} | {th} / {len(vh)} | "
                  f"**{tm + th} / {n_tot}** ({100 * (tm + th) / n_tot:.1f} %) |")
    if "Téléphone" in res:
        pc, tel = res["PC (chaîne figée)"], res["Téléphone"]
        gagnees = [n for n in vm if tel["maroc"][n] and not pc["maroc"][n]] + \
                  [vh[i][0] for i in range(len(vh)) if tel["hf"][i] and not pc["hf"][i]]
        perdues = [n for n in vm if pc["maroc"][n] and not tel["maroc"][n]] + \
                  [vh[i][0] for i in range(len(vh)) if pc["hf"][i] and not tel["hf"][i]]
        md += ["", f"Plaques justes sur le téléphone seulement : {len(gagnees)} ; "
                   f"justes sur le PC seulement : {len(perdues)}.", ""]
        md += [f"- téléphone seul : {n}" for n in gagnees] + [f"- PC seul : {n}" for n in perdues]
    sortie = DOSSIER / "precision_parite.md"
    sortie.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")   # LF, comme le reste du dépôt
    print("\n".join(md))
    print(f"\n-> {sortie}")


if __name__ == "__main__":
    main()

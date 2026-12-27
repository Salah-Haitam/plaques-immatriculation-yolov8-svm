"""
comparer_parite.py — Compare les lectures du téléphone à celles du PC (même lot de validation).

    python mobile/outils/comparer_parite.py [--sans-ipp]

Entrées : mobile/parite/references_pc.json (references_parite.py)
          mobile/parite/resultat_telephone.json (PariteTest.kt, récupéré par adb)
Sortie  : mobile/parite/resultat_parite.md (tableau + liste de chaque écart)
"""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
DOSSIER = RACINE / "mobile" / "parite"


def comparer(pc, tel):
    lignes, ecarts = [], []
    tel_par_nom = {i["image"]: i for i in tel["images"]}
    compte = {"images": 0, "images_identiques": 0, "sha_identiques": 0, "plaques_pc": 0, "plaques_tel": 0,
              "meme_nombre_plaques": 0, "boites_identiques": 0, "texte_identique": 0, "type_identique": 0,
              "segmentation_identique": 0, "classes_identiques": 0}
    ecart_conf = 0.0
    for r in pc["images"]:
        t = tel_par_nom.get(r["image"])
        compte["images"] += 1
        if t is None:
            ecarts.append(f"{r['image']} : absente du téléphone")
            continue
        compte["sha_identiques"] += r["sha256"] == t["sha256"]
        compte["plaques_pc"] += len(r["plaques"])
        compte["plaques_tel"] += len(t["plaques"])
        image_ok = len(r["plaques"]) == len(t["plaques"]) and r["taille"] == t["taille"]
        compte["meme_nombre_plaques"] += len(r["plaques"]) == len(t["plaques"])
        for k, (a, b) in enumerate(zip(r["plaques"], t["plaques"])):
            ecart_conf = max(ecart_conf, abs(a["confiance"] - b["confiance"]))
            ok_boite = a["boite"] == b["boite"]
            ok_seg = a["segmentation"]["boites"] == b["segmentation"]["boites"]
            ok_cl = a["classes"] == b["classes"] and a["classes_toutes"] == b["classes_toutes"]
            compte["boites_identiques"] += ok_boite
            compte["segmentation_identique"] += ok_seg
            compte["classes_identiques"] += ok_cl
            compte["texte_identique"] += a["texte"] == b["texte"]
            compte["type_identique"] += a["type"] == b["type"]
            if not (ok_boite and ok_seg and ok_cl and a["texte"] == b["texte"] and a["type"] == b["type"]):
                image_ok = False
                ecarts.append(f"{r['image']} plaque {k + 1} : PC « {a['texte']} » ({a['type']}, boîte {a['boite']}, "
                              f"{len(a['segmentation']['boites'])} car.) / téléphone « {b['texte']} » ({b['type']}, "
                              f"boîte {b['boite']}, {len(b['segmentation']['boites'])} car.)")
        if len(r["plaques"]) != len(t["plaques"]):
            ecarts.append(f"{r['image']} : {len(r['plaques'])} plaque(s) sur le PC, {len(t['plaques'])} sur le téléphone")
        compte["images_identiques"] += image_ok
    return compte, ecart_conf, ecarts


def main():
    sans_ipp = "--sans-ipp" in sys.argv
    pc = json.loads((DOSSIER / ("references_pc_sans_ipp.json" if sans_ipp else "references_pc.json")).read_text(encoding="utf-8"))
    tel = json.loads((DOSSIER / "resultat_telephone.json").read_text(encoding="utf-8"))
    c, ecart_conf, ecarts = comparer(pc, tel)
    n = c["plaques_pc"]
    titre = "PC sans Intel IPP" if sans_ipp else "PC (chaîne figée, réglages par défaut d'OpenCV)"
    md = [f"# Parité {titre} / téléphone", "",
          f"- Téléphone : {tel.get('appareil', '?')}",
          f"- Lot : {c['images']} images de VALIDATION (aucune image de test), chaîne figée le {pc['chaine_figee_le']}",
          f"- Images reçues identiques (SHA-256) : {c['sha_identiques']} / {c['images']}", "",
          "| Contrôle | Résultat |", "|---|---|",
          f"| Images entièrement identiques (plaques, boîtes, segmentation, lecture) | **{c['images_identiques']} / {c['images']}** |",
          f"| Même nombre de plaques détectées | {c['meme_nombre_plaques']} / {c['images']} |",
          f"| Plaques : PC / téléphone | {n} / {c['plaques_tel']} |",
          f"| Boîte YOLO identique au pixel près | {c['boites_identiques']} / {n} |",
          f"| Écart maximal de confiance YOLO | {ecart_conf:.2e} |",
          f"| Segmentation identique (mêmes boîtes de caractères) | {c['segmentation_identique']} / {n} |",
          f"| Classes lues identiques | {c['classes_identiques']} / {n} |",
          f"| Texte final identique | **{c['texte_identique']} / {n}** |",
          f"| Type de plaque identique | {c['type_identique']} / {n} |",
          f"| Temps médian par image : PC / téléphone | {pc['duree_mediane_ms_pc']} ms / {round(tel['duree_mediane_ms'], 1)} ms |",
          "", "## Écarts", ""] + ([f"- {e}" for e in ecarts] or ["Aucun écart."])
    sortie = DOSSIER / ("resultat_parite_sans_ipp.md" if sans_ipp else "resultat_parite.md")
    sortie.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")   # LF, comme le reste du dépôt
    print("\n".join(md))


if __name__ == "__main__":
    main()

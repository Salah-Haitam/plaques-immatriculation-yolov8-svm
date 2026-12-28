"""
evaluation_finale.py — Gel de la chaîne et évaluations finales UNIQUES sur les tests
(responsable : Salah-Eddine Haitam)

Ordre d'utilisation (depuis le dossier projet_CV) :
    python -m src.evaluation_finale figer        # 1. fige la chaîne (réglages + empreintes)
    python -m src.evaluation_finale hf           # 2. test Hugging Face (une seule fois)
    python -m src.evaluation_finale caracteres   # 3. vrais caractères du test HF, 3 graines
    python -m src.evaluation_finale maroc        # 4. test marocain (53 plaques, une seule fois)
    python -m src.evaluation_finale detection-marges  # 5. marges de la détection (bootstrap)
    python -m src.evaluation_finale bilan        # 6. results/scores_finaux.json (dashboard)
    python -m src.evaluation_finale detection-latines-sans-doublons  # 7. (audit) Kaggle sans les 3 doublons
    python -m src.evaluation_finale caracteres-ic    # 8. intervalles de Wilson des caractères, enregistrés

Garde-fous :
  - chaque évaluation de test vérifie d'abord que le code et les modèles sont
    EXACTEMENT ceux du gel (empreintes SHA-256) ; sinon elle refuse de tourner ;
  - une évaluation de test déjà faite n'est jamais relancée (son fichier existe).

Test marocain : la chaîne lit les 53 plaques UNE fois et ses lectures sont
enregistrées. Si les textes annotés arrivent plus tard, le score est calculé sur
ces lectures enregistrées (`maroc-score`), sans relancer la chaîne.

Marges d'incertitude (intervalles de confiance à 95 %) :
  - proportion (plaques exactes, rappel...) : intervalle de Wilson ;
  - CER : bootstrap (2000 tirages avec remise des plaques, graine 42).
"""
import csv
import hashlib
import json
import math
import platform
import random
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from src import config

R = config.RESULTS_DIR
FICHIER_GEL = R / "configuration_figee.json"
# Fichiers qui définissent la chaîne : si l'un change, la chaîne n'est plus celle du gel
FICHIERS_CHAINE = ["src/config.py", "src/preprocessing.py", "src/detection.py", "src/segmentation.py",
                   "src/features.py", "src/classifier.py", "src/recognition.py", "src/pipeline.py",
                   "models/yolo_plaques.pt", "models/caracteres_svm_hog.joblib",
                   "models/caracteres_svm_pixels.joblib", "models/caracteres_knn_hog.joblib",
                   "models/caracteres_knn_pixels.joblib", "data/caracteres_synthetiques.npz"]


# ---------------------------------------------------------------------------
# Marges d'incertitude
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion k/n (méthode de Wilson)."""
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - demi), 4), round(min(1.0, centre + demi), 4)]


def bootstrap(groupes, statistique, n_tirages=2000, seed=config.SEED):
    """Intervalle à 95 % (percentiles 2,5 et 97,5) d'une statistique, en tirant
    les groupes (plaques ou voitures) au hasard avec remise."""
    if not groupes:
        return None
    rng = random.Random(seed)
    valeurs = sorted(statistique([rng.choice(groupes) for _ in groupes]) for _ in range(n_tirages))
    return [round(valeurs[int(0.025 * n_tirages)], 4), round(valeurs[int(0.975 * n_tirages) - 1], 4)]


def cer(L):
    return sum(l["distance"] for l in L) / max(1, sum(len(l["vrai_texte"]) for l in L))


def bloc_score(L):
    """Plaques exactes et CER, avec leurs marges (chaque plaque = un tirage)."""
    if not L:
        return None
    k = sum(bool(l["exacte"]) for l in L)
    return {"plaques": len(L), "exactes_nb": k, "exactes": round(k / len(L), 4),
            "exactes_IC95": wilson(k, len(L)), "CER": round(cer(L), 4), "CER_IC95": bootstrap(L, cer),
            "causes": dict(Counter(l["cause"] for l in L))}


def bloc_uniques(L):
    """Score par plaque unique (même texte = même voiture), marge par bootstrap sur les voitures."""
    groupes = defaultdict(list)
    for l in L:
        groupes[l["vrai_texte"]].append(l)
    voitures = list(groupes.values())

    def ex(V):
        return sum(sum(bool(l["exacte"]) for l in g) / len(g) for g in V) / len(V)

    def ce(V):
        return sum(cer(g) for g in V) / len(V)
    if not voitures:
        return None
    return {"plaques_uniques": len(voitures), "exactes": round(ex(voitures), 4),
            "exactes_IC95": bootstrap(voitures, ex), "CER": round(ce(voitures), 4),
            "CER_IC95": bootstrap(voitures, ce)}


# ---------------------------------------------------------------------------
# 1. Gel de la chaîne
# ---------------------------------------------------------------------------
def empreintes():
    out = {}
    for f in FICHIERS_CHAINE:
        chemin = config.RACINE / f
        out[f] = hashlib.sha256(chemin.read_bytes()).hexdigest() if chemin.exists() else None
    return out


def figer():
    from src import pipeline, segmentation
    if FICHIER_GEL.exists():
        sys.exit(f"La chaîne est déjà figée ({FICHIER_GEL.name}). Rien n'est changé.")
    gel = {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "decision": ("S1 (seuil 2,5) et S2 activées ; S1-bis, S3, B et la rotation non retenues. "
                        "V2 (28/12/2026, après le test final, mesurée sur la validation) : bout_rangee activée ; "
                        "le gel v1 (celui des tests) est archivé dans configuration_figee_v1.json."),
           "options_maroc": pipeline.OPTIONS_MAROC,
           "options_segmentation": segmentation.OPTIONS,
           "reglages": {"IMG_SIZE": config.IMG_SIZE, "YOLO_CONF": config.YOLO_CONF, "SEED": config.SEED,
                        "MARGE_PLAQUE": config.MARGE_PLAQUE, "HAUTEUR_CAR_MIN": config.HAUTEUR_CAR_MIN,
                        "HAUTEUR_CAR_MAX": config.HAUTEUR_CAR_MAX, "TAILLE_CAR": config.TAILLE_CAR,
                        "IMAGES_PAR_CLASSE": config.IMAGES_PAR_CLASSE,
                        "PART_VARIANTES_1_4": config.PART_VARIANTES_1_4,
                        "BARRE_MAX": segmentation.BARRE_MAX, "HAUTEUR_MIN_LARGE": segmentation.HAUTEUR_MIN_LARGE,
                        "ANGLE_MIN": segmentation.ANGLE_MIN, "BANDE_VIDE_MAX": segmentation.BANDE_VIDE_MAX,
                        "DEVICE": config.DEVICE},
           "modele_caracteres": str(pipeline.MODELE_CARACTERES.relative_to(config.RACINE)),
           "environnement": {"python": platform.python_version(), "systeme": platform.platform(),
                             "processeur": platform.processor()},
           "empreintes_sha256": empreintes()}
    FICHIER_GEL.write_text(json.dumps(gel, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(gel, ensure_ascii=False, indent=1))


def verifier_gel():
    """Arrête tout si le code ou les modèles ont changé depuis le gel."""
    if not FICHIER_GEL.exists():
        sys.exit("Chaîne non figée : lancer d'abord « python -m src.evaluation_finale figer ».")
    gel = json.loads(FICHIER_GEL.read_text(encoding="utf-8"))
    from src import pipeline, segmentation
    actuelles = empreintes()
    manquants = [f for f, h in actuelles.items() if h is None]
    if manquants:
        sys.exit(f"Fichier(s) de la chaîne figée ABSENT(S) : {manquants}. Ils ne sont pas modifiés, ils manquent : "
                 "copiez-les (ou régénérez-les, README section 6) avant de relancer. Évaluation refusée.")
    differences = [f for f, h in actuelles.items() if gel["empreintes_sha256"].get(f) != h]
    if differences or gel["options_maroc"] != pipeline.OPTIONS_MAROC or gel["options_segmentation"] != segmentation.OPTIONS:
        sys.exit(f"La chaîne a changé depuis le gel : {differences or 'options'}. Évaluation refusée.")
    return gel


def _une_seule_fois(*chemins):
    deja = [c.name for c in chemins if c.exists()]
    if deja:
        sys.exit(f"Évaluation de test déjà faite ({', '.join(deja)}) : elle n'est jamais relancée.")


def _ecrire_csv(chemin, L):
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for l in L for k in l}))
        w.writeheader()
        w.writerows(L)


# ---------------------------------------------------------------------------
# 2. Test Hugging Face
# ---------------------------------------------------------------------------
def verifications_hf():
    """{(image_id, indice): texte vérifié, ou None si illisible / pas une plaque} ; plus le bilan."""
    from src.recognition import normaliser_texte
    verifs, bilan = {}, Counter()
    for r in csv.DictReader(open(config.HF_VERIF_CSV, encoding="utf-8-sig")):
        v = r["verdict"].strip().lower()
        bilan[v or "non vérifiée"] += 1
        cle = (str(r["image_id"]), str(r["indice"]))
        if v == "juste":
            verifs[cle] = r["texte_hf_normalise"].strip()
        elif v == "faux":
            verifs[cle] = normaliser_texte(r["correction"])
        elif v == "illisible":
            verifs[cle] = None
    return verifs, dict(bilan)


def rescorer(ligne, vrai):
    """Même ligne d'évaluation, avec un autre texte de référence (texte vérifié)."""
    from src.pipeline import distance_edition
    l = dict(ligne, vrai_texte=vrai)
    l["distance"] = distance_edition(l["texte_lu"], vrai)
    l["exacte"] = l["texte_lu"] == vrai
    if l["exacte"]:
        l["cause"] = "correcte"
    elif l["largeur_px"] < 30:
        l["cause"] = "trop petite (< 30 px)"
    elif not l["detectee"]:
        l["cause"] = "non détectée"
    elif l["nb_caracteres"] != len(vrai):
        l["cause"] = "mauvaise segmentation"
    else:
        l["cause"] = "caractère mal lu"
    return l


def evaluer_test_hf():
    from src import pipeline
    gel = verifier_gel()
    sortie_csv, sortie_json = R / "pipeline_hf_test.csv", R / "pipeline_hf_test.json"
    _une_seule_fois(sortie_csv, sortie_json)
    config.fixer_seeds()
    debut = time.time()
    L, durees = pipeline.evaluer_hf("test")
    _ecrire_csv(sortie_csv, L)

    vn1 = [l for l in L if l["format_vn"] and not l["deux_lignes_probable"]]
    verifs, bilan = verifications_hf()
    verifiees = [rescorer(l, verifs[(str(l["image_id"]), str(l["indice"]))]) for l in L
                 if verifs.get((str(l["image_id"]), str(l["indice"]))) is not None]
    hf_sur_verifiees = [l for l in L if verifs.get((str(l["image_id"]), str(l["indice"]))) is not None]
    types = Counter(l["type"] or "non détectée" for l in L)
    lues = sum(n for t, n in types.items() if t != "non détectée")
    res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "gel": gel["date"],
           "toutes": bloc_score(L),
           "format vietnamien, 1 ligne": bloc_score(vn1),
           "1 ligne": bloc_score([l for l in L if not l["deux_lignes_probable"]]),
           "2 lignes": bloc_score([l for l in L if l["deux_lignes_probable"]]),
           "verifiees_texte_corrige": bloc_score(verifiees),
           "verifiees_texte_hf_d_origine": bloc_score(hf_sur_verifiees),
           "verification_bilan": bilan,
           "types_lus": dict(types),
           "latines_prises_pour_marocaines": {"normales": types.get(pipeline.TYPE_MAROC, 0),
                                              "WW": types.get(pipeline.TYPE_WW, 0), "lues": lues},
           "detectees": {"nb": sum(bool(l["detectee"]) for l in L), "sur": len(L),
                         "IC95": wilson(sum(bool(l["detectee"]) for l in L), len(L))},
           "duree_par_image_ms": {"moyenne": round(1000 * float(np.mean(durees)), 1),
                                  "mediane": round(1000 * float(np.median(durees)), 1),
                                  "p95": round(1000 * float(np.percentile(durees, 95)), 1),
                                  "max": round(1000 * float(np.max(durees)), 1), "images": len(durees)},
           "duree_totale_s": round(time.time() - debut)}
    _ecrire_csv(R / "pipeline_hf_test_verifiees.csv", verifiees)
    pipeline.galerie_erreurs(L, "test", R / "pipeline_galerie_erreurs_test.png")
    sortie_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------
# 3. Vrais caractères du test HF : moyenne ± écart-type sur 3 graines
# ---------------------------------------------------------------------------
def evaluer_caracteres_test(graines=(42, 1, 2)):
    from src import classifier as cl, features as ft
    verifier_gel()
    sortie = R / "caracteres_test_3_graines.json"
    _une_seule_fois(sortie)
    d = np.load(config.DATA_DIR / "caracteres_reels_hf_test.npz")
    Xt, yt = d["X"], d["y"]
    lignes = []
    for seed in graines:
        config.fixer_seeds(seed)
        X, y, _ = ft.generer_caracteres(n_par_classe=config.IMAGES_PAR_CLASSE, seed=seed)
        Xtr, Xte, ytr, yte = cl.decouper_synthetique(X, y, seed=seed)
        res = cl.entrainer_tout(Xtr, ytr, seed=seed)
        synth = {(l["modele"], l["descripteur"]): l["precision"] for l in cl.evaluer(res, Xte, yte)}
        for (nm, nd), gs in res.items():
            m = {"modele": gs.best_estimator_, "descripteur": nd}
            lignes.append({"seed": seed, "modele": f"{nm} {nd}", "reglage": gs.best_params_,
                           "synth_test": synth[(nm, nd)],
                           "test_toutes": round(float(np.mean(cl.predire(m, Xt) == yt)), 4),
                           "test_latines": round(float(np.mean(cl.predire(m, Xt, cl.CLASSES_LATINES) == yt)), 4)})
            print(lignes[-1], flush=True)
    resume = {}
    for m in sorted({l["modele"] for l in lignes}):
        s = [l for l in lignes if l["modele"] == m]
        resume[m] = {k: {"moyenne": round(float(np.mean([l[k] for l in s])), 4),
                         "ecart_type": round(float(np.std([l[k] for l in s], ddof=1)), 4)}
                     for k in ("synth_test", "test_toutes", "test_latines")}
    out = {"caracteres": int(len(yt)), "graines": list(graines), "par_graine": lignes, "resume": resume,
           "note": "Jeu de vrais caractères du test HF découpé en phase 3 (1658 caractères, 207 plaques)."}
    sortie.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resume, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------
# 4. Plaques marocaines : lectures enregistrées, puis score (si textes annotés)
# ---------------------------------------------------------------------------
def lire_plaques_maroc(images, split):
    """Lit chaque image avec la chaîne figée. Ne regarde AUCUN texte annoté.
    Garde la vraie boîte (pour savoir si la plaque est détectée) et la lecture."""
    from src import pipeline
    from src.detection import iou
    from src.recognition import plus_grande_boite
    lectures, durees = [], []
    for nom in images:
        chemin = config.YOLO_DATASET_DIR / "images" / split / nom
        image = cv2.imread(str(chemin))
        boite, _ = plus_grande_boite(chemin, image)
        lu = pipeline.lire_image(image)
        durees.append(lu["duree_totale_s"])
        candidats = [(iou(boite, q["boite"]), k) for k, q in enumerate(lu["plaques"])]
        meilleur, k = max(candidats, default=(0.0, None))
        ligne = {"image": nom, "largeur_px": round(boite[2] - boite[0]), "iou": round(meilleur, 3),
                 "detectee": meilleur >= 0.5, "vraie_boite": [round(v) for v in boite]}
        if meilleur >= 0.5:
            q = lu["plaques"][k]
            ligne.update({"texte_lu": q["texte"], "affichage": q["affichage"], "type": q["type"],
                          "lu_normalise": pipeline.normaliser_maroc(q["texte"]),
                          "nb_caracteres": len([c for c in q["classes"] if c != "|"]),
                          "S1": bool(q["maroc_v2"].get("S1", {}).get("structure")),
                          "S2": bool(q["maroc_v2"].get("S2"))})
        else:
            ligne.update({"texte_lu": "", "affichage": "", "type": "", "lu_normalise": "", "nb_caracteres": 0,
                          "S1": False, "S2": False})
        lectures.append(ligne)
    return lectures, durees


def scorer_maroc(lectures, chemin_labels):
    """Score des lectures enregistrées avec les textes annotés (même règle stricte
    que pipeline.evaluer_maroc). Les « ? » sont exclues, les lignes vides « non annotées »."""
    from src import pipeline
    from src.recognition import FORMAT_WW
    textes = {r["image"]: r["texte"] for r in csv.DictReader(open(chemin_labels, encoding="utf-8-sig"))}
    lignes = []
    for lu in lectures:
        texte = textes.get(lu["image"], "")
        vrai = pipeline.normaliser_maroc(texte)
        l = dict(lu, texte_annote=texte, vrai_texte=vrai)
        if not vrai or vrai == "?":
            l.update({"cause": "non annotée" if not vrai else "illisible (exclue)", "exacte": None})
            lignes.append(l)
            continue
        l["genre"] = "provisoire WW" if FORMAT_WW.fullmatch(vrai) else "normale" if "|" in texte else "latine"
        vrai_cl = pipeline.en_classes(vrai, lettre_arabe=l["genre"] == "normale")
        lu_cl = pipeline.en_classes(l["lu_normalise"], lettre_arabe=l["type"] == pipeline.TYPE_MAROC)
        l["distance"] = pipeline.distance_edition(lu_cl, vrai_cl)
        l["exacte"] = lu_cl == vrai_cl
        l["cause"] = ("correcte" if l["exacte"] else "trop petite (< 30 px)" if l["largeur_px"] < 30
                      else "non détectée" if not l["detectee"]
                      else "mauvaise segmentation" if l["nb_caracteres"] != len(vrai) else "caractère mal lu")
        lignes.append(l)
    L = [l for l in lignes if l["exacte"] is not None]
    noms_genres = {"normale": "normales", "provisoire WW": "WW", "latine": "étrangères"}
    return {"photos_lisibles": len(L),
            "illisibles_exclues": sum(l["cause"] == "illisible (exclue)" for l in lignes),
            "non_annotees": sum(l["cause"] == "non annotée" for l in lignes),
            "photos": bloc_score(L), "uniques": bloc_uniques(L),
            "par_type": {noms_genres[g]: {"photos": bloc_score([l for l in L if l["genre"] == g]),
                                          "uniques": bloc_uniques([l for l in L if l["genre"] == g])}
                         for g in noms_genres if any(l["genre"] == g for l in L)},
            "type_juste": sum(l["type"] == {"provisoire WW": pipeline.TYPE_WW, "normale": pipeline.TYPE_MAROC,
                                            "latine": pipeline.TYPE_LATINE}[l["genre"]] for l in L),
            "traits": pipeline.compter_traits(lignes)}, lignes


def galerie_maroc(lectures, split, chemin, titre, colonnes=6):
    """Planche : chaque plaque (vraie boîte + marge) avec le texte lu et le type."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.recognition import codes_vers_affichage
    from src.segmentation import rogner_avec_marge
    lignes_fig = math.ceil(len(lectures) / colonnes)
    fig, axes = plt.subplots(lignes_fig, colonnes, figsize=(2.9 * colonnes, 1.75 * lignes_fig))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, l in zip(axes.ravel(), lectures):
        image = cv2.imread(str(config.YOLO_DATASET_DIR / "images" / split / l["image"]))
        plaque, _ = rogner_avec_marge(image, l["vraie_boite"])
        ax.imshow(cv2.cvtColor(plaque, cv2.COLOR_BGR2RGB))
        lu = codes_vers_affichage(l["texte_lu"]) if l["type"] and l["type"] != "Latine" else l["texte_lu"]
        if not l["detectee"]:
            lu = "— (plaque non détectée)"
        ax.set_title(f"{l['image'][3:22]}\nlu : {lu or '— (aucun caractère)'}\n{l['type'] or ''}", fontsize=7)
    fig.suptitle(titre, fontsize=11)
    fig.tight_layout()
    fig.savefig(chemin, dpi=80)
    plt.close(fig)


def evaluer_test_maroc():
    from src.recognition import plaques_test_maroc_officiel
    gel = verifier_gel()
    sortie = R / "maroc_test_lectures.json"
    _une_seule_fois(sortie)
    config.fixer_seeds()
    images = [r["image"] for r in csv.DictReader(open(config.MAROC_LABELS_CSV, encoding="utf-8-sig"))]
    assert sorted(images) == sorted(p.name for p in plaques_test_maroc_officiel()), "liste des 53 plaques différente"
    lectures, durees = lire_plaques_maroc(images, "test")
    out = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "gel": gel["date"], "images": len(images),
           "detectees": {"nb": sum(l["detectee"] for l in lectures), "sur": len(lectures),
                         "IC95": wilson(sum(l["detectee"] for l in lectures), len(lectures))},
           "types_lus": dict(Counter(l["type"] or "non détectée" for l in lectures)),
           "duree_par_image_ms": {"moyenne": round(1000 * float(np.mean(durees)), 1),
                                  "mediane": round(1000 * float(np.median(durees)), 1)},
           "lectures": lectures}
    sortie.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    galerie_maroc(lectures, "test", R / "maroc_test_galerie_sans_score.png",
                  "Test marocain (53 plaques) : lectures de la chaîne figée, SANS score (textes non annotés)")
    print(json.dumps({k: v for k, v in out.items() if k != "lectures"}, ensure_ascii=False, indent=1))
    score_test_maroc_si_annote()


def score_test_maroc_si_annote():
    """Score du test marocain sur les lectures ENREGISTRÉES (la chaîne n'est pas relancée)."""
    sortie = R / "maroc_test_score.json"
    lectures = json.loads((R / "maroc_test_lectures.json").read_text(encoding="utf-8"))["lectures"]
    res, lignes = scorer_maroc(lectures, config.MAROC_LABELS_CSV)
    if res["photos_lisibles"] == 0:
        print(f"Test marocain : 0 texte annoté sur {len(lectures)} : pas de score.")
        return None
    if res["non_annotees"]:
        print(f"Attention : {res['non_annotees']} plaques encore non annotées : score partiel non enregistré.")
        return res
    _une_seule_fois(sortie)
    sortie.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    _ecrire_csv(R / "maroc_test_score.csv", lignes)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def evaluer_validation_maroc():
    """Validation marocaine avec la chaîne figée (score OPTIMISTE : réglages faits dessus).
    Sert aussi à contrôler que scorer_maroc redonne pipeline.evaluer_maroc."""
    from src import pipeline
    verifier_gel()
    config.fixer_seeds()
    images = [r["image"] for r in csv.DictReader(open(config.MAROC_VAL_LABELS_CSV, encoding="utf-8-sig"))]
    lectures, durees = lire_plaques_maroc(images, "val")
    res, lignes = scorer_maroc(lectures, config.MAROC_VAL_LABELS_CSV)
    controle = pipeline.resumer_maroc(pipeline.evaluer_maroc(config.MAROC_VAL_LABELS_CSV, "val"))
    res["controle_evaluer_maroc"] = {"exactes": controle["exactes"], "CER": controle["CER"],
                                     "uniques": controle["uniques"]}
    res["note"] = "OPTIMISTE : S1, S2 et les règles marocaines ont été réglées sur cette validation."
    (R / "maroc_validation_chaine_figee.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    _ecrire_csv(R / "maroc_validation_chaine_figee.csv", lignes)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def evaluer_validation_hf():
    """Validation HF avec la chaîne figée (met à jour pipeline_hf_validation.json)."""
    from src import pipeline
    verifier_gel()
    config.fixer_seeds()
    L, durees = pipeline.evaluer_hf("validation")
    _ecrire_csv(R / "pipeline_hf_validation.csv", L)
    r = pipeline.resumer_hf(L)
    r["duree_par_image_ms"] = {"moyenne": round(1000 * float(np.mean(durees)), 1),
                               "mediane": round(1000 * float(np.median(durees)), 1),
                               "max": round(1000 * float(np.max(durees)), 1), "images": len(durees)}
    r["chaine"] = "figée (S1 + S2)"
    (R / "pipeline_hf_validation.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))



# ---------------------------------------------------------------------------
# 5. Marges d'incertitude de la détection (test officiel, déjà évalué en phase 2a)
# ---------------------------------------------------------------------------
def _correspondances(pred, conf, vraies, seuils):
    """Pour chaque prédiction (triées par confiance) et chaque seuil d'IoU :
    1 si elle tombe sur une vraie plaque pas encore prise, sinon 0."""
    from src.detection import iou
    ordre = np.argsort(-conf)
    tp = np.zeros((len(pred), len(seuils)), dtype=bool)
    for j, t in enumerate(seuils):
        prises = set()
        for i in ordre:
            meilleur, k = 0.0, None
            for g, v in enumerate(vraies):
                if g not in prises:
                    u = iou(pred[i], v)
                    if u > meilleur:
                        meilleur, k = u, g
            if k is not None and meilleur >= t:
                prises.add(k)
                tp[i, j] = True
    return tp


def _scores_detection(images):
    """Précision, rappel (au point où F1 est maximal), mAP@0.5 et mAP@0.5:0.95
    (interpolation 101 points, comme Ultralytics)."""
    from ultralytics.utils.metrics import compute_ap
    n_vraies = sum(im["n_vraies"] for im in images)
    conf = np.concatenate([im["conf"] for im in images]) if images else np.zeros(0)
    tp = np.concatenate([im["tp"] for im in images]) if images else np.zeros((0, 10), bool)
    ordre = np.argsort(-conf)
    tp, conf = tp[ordre], conf[ordre]
    ctp, cfp = np.cumsum(tp, axis=0), np.cumsum(~tp, axis=0)
    rappel, precision = ctp / max(1, n_vraies), ctp / np.maximum(1, ctp + cfp)
    ap = [compute_ap(rappel[:, j], precision[:, j])[0] for j in range(tp.shape[1])]
    f1 = 2 * precision[:, 0] * rappel[:, 0] / np.maximum(1e-9, precision[:, 0] + rappel[:, 0])
    k = int(np.argmax(f1)) if len(f1) else 0
    return {"precision": float(precision[k, 0]) if len(f1) else 0.0, "rappel": float(rappel[k, 0]) if len(f1) else 0.0,
            "mAP50": float(ap[0]), "mAP50_95": float(np.mean(ap))}


def marges_detection(n_tirages=2000, seed=config.SEED):
    """Nouvelle inférence du modèle YOLO figé sur les 111 images du test (aucun réglage),
    puis bootstrap sur les images pour obtenir l'intervalle à 95 % de chaque score."""
    from src.detection import charger_modele
    verifier_gel()
    modele = charger_modele()
    seuils = np.linspace(0.5, 0.95, 10)
    images = []
    for chemin in sorted((config.YOLO_DATASET_DIR / "images" / "test").glob("*")):
        image = cv2.imread(str(chemin))
        H, W = image.shape[:2]
        label = config.YOLO_DATASET_DIR / "labels" / "test" / (chemin.stem + ".txt")
        vraies = []
        for l in label.read_text().splitlines():
            if l.strip():
                _, x, y, w, h = map(float, l.split())
                vraies.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        r = modele.predict(image, imgsz=config.IMG_SIZE, conf=0.001, iou=0.7, device=config.DEVICE, verbose=False)[0]
        pred, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        images.append({"nom": chemin.name, "n_vraies": len(vraies), "conf": conf,
                       "tp": _correspondances(pred, conf, vraies, seuils)})
    sortie = {}
    for jeu, prefixe in [("toutes", ""), ("latines", "kg_"), ("marocaines", "ma_")]:
        sous = [im for im in images if im["nom"].startswith(prefixe)]
        point = _scores_detection(sous)
        rng = random.Random(seed)
        tirages = [_scores_detection([rng.choice(sous) for _ in sous]) for _ in range(n_tirages)]
        sortie[jeu] = {"images": len(sous), "recalcul": {k: round(v, 4) for k, v in point.items()}}
        for k in point:
            v = sorted(t[k] for t in tirages)
            sortie[jeu][k] = [round(v[int(0.025 * n_tirages)], 4), round(v[int(0.975 * n_tirages) - 1], 4)]
        print(jeu, sortie[jeu], flush=True)
    (R / "detection_test_marges.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    return sortie


# ---------------------------------------------------------------------------
# 5 bis. Détection latines SANS les 3 doublons Kaggle (trouvés à l'audit du 25/12/2026)
# ---------------------------------------------------------------------------
# Le dédoublonnage Kaggle (phase 1) comparait l'empreinte MD5 des FICHIERS. Trois images du
# test ont pourtant une jumelle en train / val : fichiers différents, mais mêmes pixels
# (empreinte MD5 des pixels décodés) ou même photo réenregistrée (dHash 64 bits, distance 2).
DOUBLONS_KAGGLE_TEST = {
    "kg_Cars118.png": "identique au pixel près à Cars225.png (train)",
    "kg_Cars286.png": "identique au pixel près à Cars36.png (val)",
    "kg_Cars413.png": "même photo que Cars295.png (train), réenregistrée (dHash : distance 2 sur 64)",
}


def detection_latines_sans_doublons(n_tirages=2000, seed=config.SEED):
    """Modèle YOLO FIGÉ (aucun réglage) relancé sur les 43 images Kaggle du test restantes.
    Mêmes calculs que le score officiel (validation Ultralytics) et que les marges (bootstrap)."""
    import tempfile
    from src.detection import charger_modele
    verifier_gel()
    sortie_json = R / "detection_test_latines_sans_doublons.json"
    _une_seule_fois(sortie_json)
    dossier = config.YOLO_DATASET_DIR / "images" / "test"
    toutes = sorted(dossier.glob("kg_*"))
    gardees = [p for p in toutes if p.name not in DOUBLONS_KAGGLE_TEST]
    assert len(toutes) == 46 and len(gardees) == 43, (len(toutes), len(gardees))
    modele = charger_modele()

    # 1. Scores « officiels » (même appel que detection.evaluer), sur 46 (contrôle) puis 43 images
    officiel = {}
    with tempfile.TemporaryDirectory() as tmp:          # rien n'est écrit dans data/ ni models/
        for nom, liste in (("46_controle", toutes), ("43_sans_doublons", gardees)):
            txt = f"{tmp}/{nom}.txt"
            open(txt, "w", encoding="utf-8").write("\n".join(p.as_posix() for p in liste))
            yaml = f"{tmp}/{nom}.yaml"
            open(yaml, "w", encoding="utf-8").write(f"path: {tmp}\ntrain: {txt}\nval: {txt}\nnc: 1\nnames: ['plate']\n")
            r = modele.val(data=yaml, split="val", imgsz=config.IMG_SIZE, batch=config.YOLO_BATCH,
                           device=config.DEVICE, conf=0.001, plots=False, verbose=False,
                           project=tmp, name=nom, exist_ok=True)
            officiel[nom] = {"images": len(liste), "precision": round(float(r.box.mp), 4),
                             "rappel": round(float(r.box.mr), 4), "mAP50": round(float(r.box.map50), 4),
                             "mAP50_95": round(float(r.box.map), 4)}
            print(nom, officiel[nom], flush=True)

    # 2. Intervalles de confiance : bootstrap sur les images (comme marges_detection)
    seuils = np.linspace(0.5, 0.95, 10)
    images = []
    for chemin in gardees:
        image = cv2.imread(str(chemin))
        H, W = image.shape[:2]
        label = config.YOLO_DATASET_DIR / "labels" / "test" / (chemin.stem + ".txt")
        vraies = []
        for l in label.read_text().splitlines():
            if l.strip():
                _, x, y, w, h = map(float, l.split())
                vraies.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        r = modele.predict(image, imgsz=config.IMG_SIZE, conf=0.001, iou=0.7, device=config.DEVICE, verbose=False)[0]
        pred, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        images.append({"nom": chemin.name, "n_vraies": len(vraies), "conf": conf,
                       "tp": _correspondances(pred, conf, vraies, seuils)})
    point = _scores_detection(images)
    rng = random.Random(seed)
    tirages = [_scores_detection([rng.choice(images) for _ in images]) for _ in range(n_tirages)]
    ic = {}
    for k in point:
        v = sorted(t[k] for t in tirages)
        ic[k] = [round(v[int(0.025 * n_tirages)], 4), round(v[int(0.975 * n_tirages) - 1], 4)]

    resultat = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "gel": verifier_gel()["date"],
                "doublons_retires": DOUBLONS_KAGGLE_TEST,
                "methode_doublons": "MD5 des pixels décodés (doublons exacts) + dHash 64 bits, distance <= 4 "
                                    "entre splits, puis contrôle à l'œil",
                "officiel_46_images": json.loads((R / "detection_test_scores.json").read_text(encoding="utf-8")),
                "controle_46_images": officiel["46_controle"],
                "corrige_43_images": officiel["43_sans_doublons"],
                "corrige_43_images_recalcul": {k: round(v, 4) for k, v in point.items()},
                "corrige_43_images_IC95": ic,
                "note": "Modèle YOLO figé, aucun nouveau réglage. Le score officiel (46 images) est conservé."}
    resultat["officiel_46_images"] = [d for d in resultat["officiel_46_images"] if d["jeu"] == "latines"][0]
    sortie_json.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    _ajouter_aux_scores_finaux("detection_latines_sans_doublons", resultat)
    print(json.dumps(resultat, ensure_ascii=False, indent=1))
    return resultat


def _ajouter_aux_scores_finaux(cle, valeur):
    """Ajoute une NOUVELLE clé à results/scores_finaux.json sans toucher aux autres."""
    chemin = R / "scores_finaux.json"
    finaux = json.loads(chemin.read_text(encoding="utf-8"))
    if cle in finaux:
        sys.exit(f"La clé « {cle} » existe déjà dans scores_finaux.json : rien n'est écrasé.")
    finaux[cle] = valeur
    chemin.write_text(json.dumps(finaux, ensure_ascii=False, indent=1), encoding="utf-8")


def ic_caracteres():
    """Intervalles de Wilson (95 %) des scores caractères du test, ENREGISTRÉS (calcul seul,
    aucune nouvelle évaluation) : précision moyenne sur 3 graines × 1658 vrais caractères.
    Les caractères d'une même plaque ne sont pas indépendants : la vraie marge est un peu plus large."""
    car = json.loads((R / "caracteres_test_3_graines.json").read_text(encoding="utf-8"))
    n = car["caracteres"]
    sortie = {"methode": "Wilson 95 % sur k = round(moyenne sur 3 graines × n), n = nombre de vrais caractères",
              "n": n, "graines": car["graines"], "modeles": {}}
    for modele, d in car["resume"].items():
        sortie["modeles"][modele] = {}
        for cle in ("test_toutes", "test_latines"):
            moy = d[cle]["moyenne"]
            sortie["modeles"][modele][cle] = {"moyenne": moy, "ecart_type_graines": d[cle]["ecart_type"],
                                              "IC95_wilson": wilson(round(moy * n), n)}
    (R / "caracteres_test_IC95.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    _ajouter_aux_scores_finaux("caracteres_IC95", sortie)
    print(json.dumps(sortie, ensure_ascii=False, indent=1))
    return sortie


# ---------------------------------------------------------------------------
# 6. Bilan : results/scores_finaux.json (lu par le dashboard)
# ---------------------------------------------------------------------------
def _f(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def _p(x):
    return f"{100 * x:.1f} %".replace(".", ",")


def _ic(i, pourcent=True):
    return "—" if not i else (f"[{_p(i[0])} ; {_p(i[1])}]" if pourcent else f"[{_f(i[0])} ; {_f(i[1])}]")


def bilan():
    def lire(nom):
        chemin = R / nom
        return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else None
    gel = lire("configuration_figee.json")
    det, marges = lire("detection_test_scores.json"), lire("detection_test_marges.json") or {}
    car, hf = lire("caracteres_test_3_graines.json"), lire("pipeline_hf_test.json")
    mv, mt, ms = lire("maroc_validation_chaine_figee.json"), lire("maroc_test_lectures.json"), lire("maroc_test_score.json")
    T = []

    for d in det:
        m = marges.get(d["jeu"], {})
        nom = {"toutes": "Test complet", "latines": "Test, latines (Kaggle)", "marocaines": "Test, marocaines"}[d["jeu"]]
        T.append({"etape": "Détection (YOLOv8n)", "jeu": nom, "n": f"{d['images']} images",
                  "score": f"mAP@0.5 = {_f(d['mAP50'])} ; rappel = {_f(d['rappel'])}",
                  "ic": f"mAP@0.5 {_ic(m.get('mAP50'), False)} ; rappel {_ic(m.get('rappel'), False)}",
                  "note": f"mAP@0.5:0.95 = {_f(d['mAP50_95'])} {_ic(m.get('mAP50_95'), False)}"})
    s = car["resume"]["SVM hog"]
    for cle, nom in [("test_toutes", "toutes classes (43)"), ("test_latines", "classes latines (36)")]:
        moy = s[cle]["moyenne"]
        T.append({"etape": "Caractères (SVM + HOG)", "jeu": f"Vrais caractères du test HF, {nom}",
                  "n": f"{car['caracteres']} caractères", "score": f"{_f(moy)} ± {_f(s[cle]['ecart_type'])}",
                  "ic": _ic(wilson(round(moy * car["caracteres"]), car["caracteres"]), False),
                  "note": "moyenne ± écart-type sur 3 graines"})
    for cle, nom, note in [("toutes", "Test HF complet (texte 4-10 caractères)", "borne basse : textes HF souvent faux"),
                           ("format vietnamien, 1 ligne", "Test HF, vietnamiennes 1 ligne", "textes fiables"),
                           ("verifiees_texte_corrige", "Test HF, plaques vérifiées à la main",
                            "texte corrigé ; illisibles et non vérifiées exclues")]:
        b = hf[cle]
        T.append({"etape": "Plaque complète, latines", "jeu": nom, "n": f"{b['plaques']} plaques",
                  "score": f"{_p(b['exactes'])} exactes ; CER {_f(b['CER'])}",
                  "ic": f"{_ic(b['exactes_IC95'])} ; CER {_ic(b['CER_IC95'], False)}", "note": note})
    if ms:
        for cle, nom in [("photos", "Test marocain, photos"), ("uniques", "Test marocain, plaques uniques")]:
            b = ms[cle]
            T.append({"etape": "Plaque complète, marocaines", "jeu": nom,
                      "n": f"{b.get('plaques', b.get('plaques_uniques'))}",
                      "score": f"{_p(b['exactes'])} exactes ; CER {_f(b['CER'])}",
                      "ic": f"{_ic(b['exactes_IC95'])} ; CER {_ic(b['CER_IC95'], False)}", "note": "test"})
    else:
        T.append({"etape": "Plaque complète, marocaines", "jeu": "Test marocain (53 plaques)", "n": "53 plaques",
                  "score": "pas de score", "ic": "—",
                  "note": f"textes non annotés ; {mt['detectees']['nb']}/{mt['detectees']['sur']} plaques détectées"})
    for cle, nom in [("photos", "Validation marocaine, photos"), ("uniques", "Validation marocaine, plaques uniques")]:
        b = mv[cle]
        T.append({"etape": "Plaque complète, marocaines", "jeu": nom,
                  "n": f"{b.get('plaques', b.get('plaques_uniques'))}",
                  "score": f"{_p(b['exactes'])} exactes ; CER {_f(b['CER'])}",
                  "ic": f"{_ic(b['exactes_IC95'])} ; CER {_ic(b['CER_IC95'], False)}",
                  "note": "OPTIMISTE (réglages faits sur cette validation)"})
    d = hf["duree_par_image_ms"]
    T.append({"etape": "Temps CPU", "jeu": "Test HF, chaîne complète", "n": f"{d['images']} images",
              "score": f"{_f(d['moyenne'], 0)} ms par image (médiane {_f(d['mediane'], 0)} ms)", "ic": "—",
              "note": f"95 % des images sous {_f(d['p95'], 0)} ms"})

    finaux = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "gel": gel["date"], "tableau": T,
              "detection": {"officiel": det, "IC95": marges},
              "caracteres": car, "hf_test": hf,
              "maroc_validation_optimiste": mv,
              "maroc_test": {"detectees": mt["detectees"], "types_lus": mt["types_lus"],
                             "duree_par_image_ms": mt["duree_par_image_ms"], "score": ms,
                             "galerie": "maroc_test_galerie_sans_score.png"},
              "temps": dict(hf["duree_par_image_ms"], processeur=gel["environnement"]["processeur"]),
              "galerie_test": "pipeline_galerie_erreurs_test.png"}
    (R / "scores_finaux.json").write_text(json.dumps(finaux, ensure_ascii=False, indent=1), encoding="utf-8")
    for l in T:
        print(" | ".join(str(l[k]) for k in ("etape", "jeu", "n", "score", "ic", "note")))

ETAPES = {"figer": figer, "hf": evaluer_test_hf, "caracteres": evaluer_caracteres_test,
          "maroc": evaluer_test_maroc, "maroc-score": score_test_maroc_si_annote,
          "val-maroc": evaluer_validation_maroc, "val-hf": evaluer_validation_hf,
          "detection-marges": marges_detection, "bilan": bilan,
          "detection-latines-sans-doublons": detection_latines_sans_doublons, "caracteres-ic": ic_caracteres}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ETAPES:
        sys.exit("Usage : python -m src.evaluation_finale {" + "|".join(ETAPES) + "}")
    ETAPES[sys.argv[1]]()

"""
entrainer_caracteres.py — PHASE 3 de bout en bout : caractères synthétiques,
puis entraînement et sauvegarde des 4 modèles (K-NN / SVM × pixels / HOG).
(responsable : Salah-Eddine Haitam)

Lancement (depuis le dossier projet_CV) :
    python -m src.entrainer_caracteres                  # écrit data/ et models/
    python -m src.entrainer_caracteres DOSSIER_SORTIE   # écrit ailleurs (pour vérifier)

⚠️ Écrire dans data/ et models/ REMPLACE les modèles de la chaîne figée :
les évaluations de test refuseront alors de tourner (empreintes différentes).
"""
import json
import sys
import time
from pathlib import Path

from src import classifier as cl, config, features as ft


def main(sortie=None):
    config.fixer_seeds()
    dossier_jeu = Path(sortie) if sortie else config.DATA_DIR
    dossier_modeles = Path(sortie) if sortie else config.MODELS_DIR
    dossier_jeu.mkdir(parents=True, exist_ok=True)
    debut = time.time()
    X, y, polices = ft.generer_caracteres()                    # 150 par classe, graine 42
    ft.sauver_jeu(X, y, polices, dossier_jeu / "caracteres_synthetiques.npz")
    print(f"{len(X)} caractères synthétiques générés en {time.time() - debut:.0f} s", flush=True)
    Xtr, Xte, ytr, yte = cl.decouper_synthetique(X, y)          # 80 % / 20 %, stratifié
    resultats = cl.entrainer_tout(Xtr, ytr)                     # réglages par validation croisée (train seul)
    for (nom_modele, nom_desc), gs in resultats.items():
        chemin = dossier_modeles / f"caracteres_{nom_modele.replace('-', '').lower()}_{nom_desc}.joblib"
        import joblib
        joblib.dump({"modele": gs.best_estimator_, "descripteur": nom_desc, "classes": ft.CLASSES,
                     "reglage": gs.best_params_}, chemin)
    tableau = cl.evaluer(resultats, Xte, yte)
    print(json.dumps(tableau, ensure_ascii=False, indent=1))
    return tableau


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

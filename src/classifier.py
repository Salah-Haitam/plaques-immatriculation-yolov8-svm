"""
classifier.py — PHASE 3b : Apprentissage K-NN et SVM sur les caractères
(responsable : Salah-Eddine Haitam)

On compare 4 combinaisons : {K-NN, SVM} x {pixels bruts, HOG}.
  - K-NN (k plus proches voisins) : pour reconnaître un caractère, on cherche
    les k caractères d'entraînement qui lui ressemblent le plus et on fait
    voter. Comme reconnaître quelqu'un en le comparant aux photos d'un album.
  - SVM (machine à vecteurs de support) : on trace des "frontières" entre les
    classes, les plus éloignées possible des exemples de chaque classe.
    Avec le noyau RBF, ces frontières peuvent être courbes.
Les réglages (k, C) sont choisis par validation croisée sur le TRAIN
uniquement : le test synthétique ne sert qu'à la mesure finale.
"""
import json
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src import config
from src.features import CLASSES, DESCRIPTEURS, charger_jeu

MODELES = {
    "K-NN": (KNeighborsClassifier(), {"n_neighbors": [1, 3, 5, 7], "weights": ["uniform", "distance"]}),
    "SVM": (SVC(kernel="rbf", gamma="scale"), {"C": [1, 10, 100]}),
}


def decouper_synthetique(X, y, seed=config.SEED):
    """80 % entraînement / 20 % test, avec autant de chaque classe (stratifié)."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def entrainer_tout(X_train, y_train, seed=config.SEED):
    """Entraîne les 4 combinaisons. Retourne {(modele, descripteur): GridSearchCV}."""
    resultats = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for nom_desc, fonction in DESCRIPTEURS.items():
        F = fonction(X_train)
        for nom_modele, (modele, grille) in MODELES.items():
            debut = time.time()
            gs = GridSearchCV(modele, grille, cv=cv, n_jobs=-1, scoring="accuracy")
            gs.fit(F, y_train)
            gs.duree_s = time.time() - debut
            resultats[(nom_modele, nom_desc)] = gs
    return resultats


def evaluer(resultats, X, y):
    """Précision de chaque combinaison sur un jeu (X, y)."""
    lignes = []
    cache = {}
    for (nom_modele, nom_desc), gs in resultats.items():
        if nom_desc not in cache:
            cache[nom_desc] = DESCRIPTEURS[nom_desc](X)
        debut = time.time()
        pred = gs.predict(cache[nom_desc])
        lignes.append({"modele": nom_modele, "descripteur": nom_desc,
                       "reglage": gs.best_params_, "precision_cv_train": round(gs.best_score_, 4),
                       "precision": round(accuracy_score(y, pred), 4),
                       "ms_par_caractere": round(1000 * (time.time() - debut) / len(X), 3)})
    return lignes


def paires_confondues(y_vrai, y_pred, n=10):
    """Les n confusions les plus fréquentes : (vrai, prédit, nombre)."""
    from collections import Counter
    c = Counter((a, b) for a, b in zip(y_vrai, y_pred) if a != b)
    return [(a, b, k) for (a, b), k in c.most_common(n)]


def sauver_modele(gs, nom_modele, nom_desc):
    chemin = config.MODELS_DIR / f"caracteres_{nom_modele.replace('-', '').lower()}_{nom_desc}.joblib"
    joblib.dump({"modele": gs.best_estimator_, "descripteur": nom_desc, "classes": CLASSES,
                 "reglage": gs.best_params_}, chemin)
    return chemin


def charger_modele(chemin):
    return joblib.load(chemin)


# Classes autorisées selon le type de plaque (décision du binôme, phase 4)
CLASSES_LATINES = [c for c in CLASSES if c.isdigit() or (len(c) == 1 and c.isalpha())]   # 0-9 + A-Z
CLASSES_MAROC = [c for c in CLASSES if c.isdigit() or c.startswith("ar_") or c == "|"]  # 0-9 + arabes + |


def scores_classes(modele_sauve, images):
    """Score de chaque classe pour chaque image (plus haut = plus probable).
    SVM : valeur de décision ; K-NN : part des voisins qui votent pour la classe."""
    F = DESCRIPTEURS[modele_sauve["descripteur"]](images)
    m = modele_sauve["modele"]
    s = m.decision_function(F) if hasattr(m, "decision_function") else m.predict_proba(F)
    return np.asarray(s), list(m.classes_)


def predire(modele_sauve, images, classes_autorisees=None):
    """Images 20x20 -> classes prédites.
    classes_autorisees : si donné, on choisit la meilleure classe PARMI celles-ci
    (ex. pour une plaque latine, on interdit les lettres arabes et "|")."""
    if len(images) == 0:
        return np.array([], dtype="<U4")
    if classes_autorisees is None:
        F = DESCRIPTEURS[modele_sauve["descripteur"]](images)
        return modele_sauve["modele"].predict(F)
    s, classes = scores_classes(modele_sauve, images)
    idx = [classes.index(c) for c in classes_autorisees if c in classes]
    return np.array(classes)[idx][np.argmax(s[:, idx], axis=1)]


# ---------------------------------------------------------------------------
# Bonus : de VRAIS caractères découpés, pour tester le modèle synthétique
# ---------------------------------------------------------------------------
def caracteres_reels_hf(split="validation"):
    """Caractères réels étiquetés automatiquement à partir de Hugging Face.

    On prend les plaques au texte fiable (format vietnamien, 1 ligne). Si la
    segmentation trouve EXACTEMENT autant de caractères que le texte, on
    associe le 1er caractère découpé à la 1re lettre du texte, etc.
    (Les autres plaques sont ignorées : on ne saurait pas quel morceau est
    quel caractère.)
    Retourne X (N, 20, 20), y (N,) et le nombre de plaques utilisées.
    """
    from src import recognition
    from src.segmentation import FORMAT_VN, RATIO_2_LIGNES, rogner_avec_marge, segmenter
    X, y, n_plaques = [], [], 0
    for p in recognition.charger_hf(split):
        b = p["boite"]
        if p["rejet"] or not FORMAT_VN.fullmatch(p["texte_original"].strip()):
            continue
        if (b[2] - b[0]) / max(1, b[3] - b[1]) < RATIO_2_LIGNES:
            continue
        r = segmenter(rogner_avec_marge(recognition.decoder_image(p["image_bytes"]), b)[0])
        if len(r["caracteres"]) != len(p["texte"]):
            continue
        X.extend(r["caracteres"])
        y.extend(list(p["texte"]))
        n_plaques += 1
    return np.array(X), np.array(y), n_plaques


if __name__ == "__main__":
    config.fixer_seeds()
    X, y, _ = charger_jeu()
    Xtr, Xte, ytr, yte = decouper_synthetique(X, y)
    res = entrainer_tout(Xtr, ytr)
    tableau = evaluer(res, Xte, yte)
    print(json.dumps(tableau, indent=1, ensure_ascii=False))

"""
config.py — Tous les réglages du projet au même endroit.

Projet : Détection et reconnaissance de plaques d'immatriculation
Module : Vision Artificielle — Prof. Houda Orchi — EMSI 2026-2027
Binôme : Chouaib Iktache, Salah-Eddine Haitam

Idée simple : si on veut changer un paramètre (taille d'image, nombre
d'époques, chemin d'un dossier...), on le change ICI et nulle part ailleurs.
"""
import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. Reproductibilité : on fixe le "hasard"
# ---------------------------------------------------------------------------
# Comme une partie de cartes où l'on mélange toujours le paquet de la même
# façon : avec la même graine (seed), on obtient toujours le même résultat.
SEED = 42


def fixer_seeds(seed: int = SEED) -> None:
    """Fixe toutes les sources de hasard (Python, NumPy, PyTorch)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 2. Matériel : CPU par défaut, GPU détecté automatiquement
# ---------------------------------------------------------------------------
# Une SEULE variable DEVICE est utilisée partout dans le code.
# - "cpu" : par défaut (exigence du projet)
# - "0"   : première carte graphique NVIDIA, si on l'autorise
# Pour autoriser le GPU plus tard, il suffit de lancer avec :
#     set UTILISER_GPU=1     (Windows)   ou   export UTILISER_GPU=1 (Linux)
# (et d'avoir installé la version CUDA de PyTorch).
def _choisir_device() -> str:
    try:
        import torch
        gpu_dispo = torch.cuda.is_available()
    except ImportError:
        gpu_dispo = False
    gpu_autorise = os.environ.get("UTILISER_GPU", "0") == "1"
    return "0" if (gpu_dispo and gpu_autorise) else "cpu"


DEVICE = _choisir_device()

# ---------------------------------------------------------------------------
# 3. Chemins des dossiers
# ---------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parent.parent
DATA_DIR = RACINE / "data"
MODELS_DIR = RACINE / "models"
RESULTS_DIR = RACINE / "results"

KAGGLE_DIR = DATA_DIR / "kaggle_plates"          # 433 images + XML Pascal VOC
MAROC_DIR = DATA_DIR / "morocco_plates"          # Roboflow, format YOLOv8
HF_DIR = DATA_DIR / "hf_plates"                  # fichiers parquet Hugging Face
MAROC_LABELS_CSV = DATA_DIR / "morocco_test_labels.csv"        # 53 plaques du test officiel
MAROC_VAL_LABELS_CSV = DATA_DIR / "morocco_val_labels.csv"     # 30 plaques de validation
MAROC_TEST_EXCLUES = DATA_DIR / "test_maroc_exclues.txt"       # 12 plaques vues pendant le réglage
LETTRES_INCONNUES = DATA_DIR / "lettres_inconnues.txt"         # lettres arabes sans code ("X")
A_ANNOTER_DIR = RESULTS_DIR / "a_annoter"                      # plaques rognées à annoter
HF_VERIF_CSV = DATA_DIR / "hf_test_verification.csv"          # 100 textes du test HF vérifiés à la main
A_VERIFIER_HF_DIR = RESULTS_DIR / "a_verifier_hf_test"        # plaques rognées à vérifier

# Lettres arabes des plaques marocaines, saisies avec un code latin
# (convention du binôme). "X" = autre lettre, code à décider.
LETTRES_ARABES = {"A": "أ", "B": "ب", "D": "د", "H": "هـ", "W": "و", "T": "ط"}

YOLO_DATASET_DIR = DATA_DIR / "yolo_dataset"     # base fusionnée (1 classe "plate")
YOLO_YAML = YOLO_DATASET_DIR / "data.yaml"

# ---------------------------------------------------------------------------
# 4. Phase 1 — Prétraitement
# ---------------------------------------------------------------------------
IMG_SIZE = 320                 # taille d'entrée de YOLO (320 x 320)
COULEUR_BANDES = 114           # gris des bandes ajoutées (même valeur que YOLO)
SPLIT = (0.70, 0.15, 0.15)     # train / val / test pour Kaggle
MAX_IMAGES_MAROC = 800         # plafond d'images marocaines en entraînement
# Doublons Kaggle (même image annotée plusieurs fois) dans le TRAIN :
#   True  = tous les exemplaires gardés  -> réglage du modèle YOLO actuel
#           (train Kaggle : 308 fichiers pour 211 images uniques)
#   False = un seul exemplaire par image unique -> à utiliser si on réentraîne
#           (décision du binôme ; train Kaggle : 211 images)
# En val et test, il n'y a toujours qu'un seul exemplaire.
KAGGLE_DOUBLONS_EN_TRAIN = True

# ---------------------------------------------------------------------------
# 5. Phase 2a — YOLOv8-nano
# ---------------------------------------------------------------------------
YOLO_MODELE_BASE = "yolov8n.pt"
YOLO_EPOQUES = 40
YOLO_BATCH = 16
YOLO_CONF = 0.25               # confiance minimale pour garder une boîte

# ---------------------------------------------------------------------------
# 5b. Phase 2b — Segmentation
# ---------------------------------------------------------------------------
# Marge ajoutée autour de la boîte avant de rogner (8 % de chaque côté) :
# les boîtes ne collent pas parfaitement à la plaque (mAP@0.5:0.95 = 0,56),
# on évite ainsi de couper le bord d'un caractère.
MARGE_PLAQUE = 0.08
HAUTEUR_CAR_MIN = 0.35         # un caractère fait entre 35 % ...
HAUTEUR_CAR_MAX = 0.90         # ... et 90 % de la hauteur de la plaque

# ---------------------------------------------------------------------------
# 6. Phase 3 — Caractères
# ---------------------------------------------------------------------------
TAILLE_CAR = 20                # caractères redimensionnés en 20 x 20
IMAGES_PAR_CLASSE = 150
# Part des « 1 » et des « 4 » remplacés par des dessins à la main (« 1 » sans
# pied, « 4 » à sommet ouvert). 0 = version 1. Valeur choisie sur les vrais
# caractères de la VALIDATION Hugging Face (voir README, section 8.4).
PART_VARIANTES_1_4 = 1 / 3   # choisi sur la validation HF (0 ; 0,2 ; 1/3 ; 0,5 testés)

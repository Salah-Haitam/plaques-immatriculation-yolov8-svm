# Répartition des tâches

**Projet** : License Plate Detection and Recognition (Image), Sujet 6
**Module** : Vision Artificielle, Prof. Houda Orchi, EMSI 2026-2027
**Binôme** : Chouaib Iktache, Salah-Eddine Haitam

| Membre | Tâches | Fichiers principaux |
|---|---|---|
| **Chouaib Iktache** | Phase 1 : prétraitement (320×320 avec bandes grises, ouverture/fermeture), conversion VOC → YOLO, découpage sans fuite (groupes de photos marocaines, rafales, doublons Kaggle) | `src/preprocessing.py` |
| | Phase 2a : entraînement et évaluation de YOLOv8n sur CPU | `src/detection.py` |
| | Phase 2b : segmentation des caractères par contours, cas marocains (barres séparatrices, lettres arabes à points, plaques sur 2 lignes) | `src/segmentation.py` |
| | Notebook principal exécuté (les 4 phases, figures et résultats) | `notebooks/projet_plaques.ipynb` |
| | Outil d'annotation des plaques marocaines | `app/annoter.py` |
| **Salah-Eddine Haitam** | Phase 3 : caractères synthétiques, K-NN et SVM, pixels bruts et HOG | `src/features.py`, `src/classifier.py`, `src/entrainer_caracteres.py` |
| | Phase 4 : reconstruction de la plaque, gel de la chaîne, évaluations finales uniques et audit | `src/recognition.py`, `src/pipeline.py`, `src/evaluation_finale.py` |
| | Dashboard Streamlit (Démo, Résultats, Erreurs), Docker et lanceurs Windows | `app/app.py`, `.streamlit/config.toml`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `lancer_dashboard.bat`, `lancer_annotation.bat` |
| | Résumé du projet | `RESUME.md` |
| | Outil de vérification des textes Hugging Face | `app/verifier_hf.py` |
| **En commun** | Configuration commune (chemins, réglages, graines) | `src/config.py` |
| | Documentation complète et chiffres | `README.md`, `mobile/README.md` |
| | Application mobile PlaqueScan (Android) : portage de la chaîne figée en Kotlin, export des modèles, parité PC / téléphone, écrans | `mobile/PlaquesMobile/`, `mobile/outils/`, `mobile/parite/`, `mobile/installer_apk.bat` |
| | Annotation à la main des plaques marocaines de validation (63 photos) | `data/morocco_val_labels.csv` (local, non publié) |
| | Vérification à la main de 100 textes du test Hugging Face | `data/hf_test_verification.csv` (local, non publié) |

## Livrables

- Code : `src/` ; résultats : `results/` ; modèles : `models/`.
- Notebook exécuté : `notebooks/projet_plaques.ipynb`.
- Dashboard Streamlit : `app/app.py` (local avec `lancer_dashboard.bat`, ou `docker compose up`).
- Application Android PlaqueScan : `mobile/` ; le fichier `PlaqueScan.apk` est dans la Release GitHub.
- Documents : `README.md`, `RESUME.md`, `REPARTITION.md`.

## Outils

Développement réalisé avec l'assistance de Claude Code (Anthropic). Les choix de
méthode, les décisions à chaque phase, les annotations et la vérification des
résultats ont été faits par le binôme.

"""
verifier_hf.py — Vérifier À LA MAIN 100 textes du test Hugging Face.

Lancement (depuis le dossier projet_CV) :
    streamlit run app/verifier_hf.py

Pour chaque plaque : l'image (vraie boîte + 8 % de marge) et le texte donné
par Hugging Face. On clique « Juste », ou « Faux » avec le bon texte.
L'outil ne montre JAMAIS ce que lit notre système : la vérification ne
doit pas être influencée par nos prédictions.
Le programme ne remplit jamais les verdicts : c'est le binôme qui le fait.
Projet Vision Artificielle — Prof. Houda Orchi — EMSI 2026-2027
Chouaib Iktache, Salah-Eddine Haitam
"""
import csv
import os
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src import config                                   # noqa: E402
from src.recognition import normaliser_texte             # noqa: E402

CHAMPS = ["image_id", "indice", "texte_hf", "texte_hf_normalise", "verdict", "correction"]
ZOOM = 3


def lire_csv(chemin):
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def enregistrer(chemin, cle, verdict, correction):
    """Met à jour UNE ligne (relecture du fichier juste avant, écriture en une fois)."""
    lignes = lire_csv(chemin)
    for l in lignes:
        if (l["image_id"], l["indice"]) == cle:
            l["verdict"], l["correction"] = verdict, correction
    temporaire = chemin.with_suffix(".tmp")
    with open(temporaire, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CHAMPS)
        w.writeheader()
        w.writerows(lignes)
    os.replace(temporaire, chemin)


def suivante(position, plage):
    return plage[min(len(plage) - 1, position + 1)]


def valider(verdict, cle, position, plage):
    correction = normaliser_texte(st.session_state.correction) if verdict == "faux" else ""
    if verdict == "faux" and not correction:
        st.session_state.erreur = "« Faux » : tapez d'abord le bon texte (lettres et chiffres)."
        return
    enregistrer(config.HF_VERIF_CSV, cle, verdict, correction)
    st.session_state.erreur = ""
    aller_a(suivante(position, plage))


def aller_a(indice):
    st.session_state.indice = indice
    l = lire_csv(config.HF_VERIF_CSV)[indice]
    st.session_state.correction = l["correction"]


def corriger(indice):
    st.session_state.mode = "Vérification"
    aller_a(indice)


st.set_page_config(page_title="Vérification des textes Hugging Face", layout="wide")
st.title("Vérification de 100 textes du test Hugging Face")

lignes = lire_csv(config.HF_VERIF_CSV)
N = len(lignes)
with st.sidebar:
    st.markdown("**Plage de plaques** (pour se répartir le travail)")
    debut = st.number_input("De la plaque n°", 1, N, 1)
    fin = st.number_input("à la plaque n°", 1, N, N)
    mode = st.radio("Mode", ["Vérification", "Relecture"], key="mode")
    st.markdown("---")
    st.markdown(
        "**Consigne**\n"
        "- **Juste** : le texte Hugging Face correspond exactement aux lettres et chiffres de la plaque "
        "(tirets, points et espaces ne comptent pas).\n"
        "- **Faux** : tapez le bon texte, ex. `51G51332`. Plaque sur 2 lignes : ligne du haut puis ligne du bas, "
        "sans séparateur (comme Hugging Face).\n"
        "- **Illisible / pas une plaque** : la plaque est exclue du score « 100 vérifiées » et comptée à part.\n\n"
        "Le texte lu par notre système n'est **jamais** affiché ici.")
    st.markdown("---")
    st.caption("Projet Vision Artificielle — Prof. Houda Orchi — EMSI 2026-2027  \n"
               "Chouaib Iktache, Salah-Eddine Haitam")

if fin < debut:
    st.error("La fin de la plage doit être après le début.")
    st.stop()
plage = list(range(debut - 1, fin))
if st.session_state.get("cle_plage") != (debut, fin):
    st.session_state.cle_plage = (debut, fin)
    aller_a(plage[0])

faites = sum(1 for l in lignes if l["verdict"].strip())
c1, c2, c3 = st.columns(3)
c1.metric("Plaques vérifiées", f"{faites} / {N}")
c2.metric("Justes / Faux", f"{sum(l['verdict'] == 'juste' for l in lignes)} / {sum(l['verdict'] == 'faux' for l in lignes)}")
c3.metric("Illisibles", sum(l["verdict"] == "illisible" for l in lignes))
st.progress(faites / N)

if mode == "Vérification":
    i = st.session_state.indice
    l = lignes[i]
    cle = (l["image_id"], l["indice"])
    position = plage.index(i) if i in plage else 0
    st.subheader(f"Plaque {i + 1} / {N}")
    img = Image.open(config.A_VERIFIER_HF_DIR / f"{l['image_id']}_{l['indice']}.png")
    st.image(img.resize((img.width * ZOOM, img.height * ZOOM), Image.LANCZOS))
    st.markdown(f"### Texte Hugging Face : `{l['texte_hf']}`")
    st.caption(f"(utilisé pour le score : `{l['texte_hf_normalise']}`)")
    if l["verdict"]:
        st.info(f"Déjà vérifiée : **{l['verdict']}** {('→ ' + l['correction']) if l['correction'] else ''}")
    a, b = st.columns(2)
    a.button("✅ Juste", width="stretch", on_click=valider, args=("juste", cle, position, plage))
    b.button("🚫 Illisible / pas une plaque", width="stretch",
             on_click=valider, args=("illisible", cle, position, plage))
    st.text_input("Si c'est faux, le bon texte :", key="correction")
    st.button("❌ Faux (enregistre la correction)", width="stretch",
              on_click=valider, args=("faux", cle, position, plage))
    if st.session_state.get("erreur"):
        st.warning(st.session_state.erreur)
    g, d = st.columns(2)
    g.button("◀ Précédent (sans enregistrer)", disabled=position == 0, width="stretch",
             on_click=aller_a, args=(plage[max(0, position - 1)],))
    d.button("Suivant ▶ (sans enregistrer)", width="stretch", on_click=aller_a,
             args=(suivante(position, plage),))
else:
    st.subheader(f"Relecture des plaques {debut} à {fin}")
    for i in plage:
        l = lignes[i]
        g, m, d = st.columns([3, 2, 1])
        img = Image.open(config.A_VERIFIER_HF_DIR / f"{l['image_id']}_{l['indice']}.png")
        g.image(img.resize((img.width * 2, img.height * 2), Image.LANCZOS), caption=f"{i + 1}.")
        m.markdown(f"Hugging Face : `{l['texte_hf']}`")
        if l["verdict"]:
            m.markdown(f"**{l['verdict']}** {('→ `' + l['correction'] + '`') if l['correction'] else ''}")
        else:
            m.markdown("*(pas encore vérifiée)*")
        d.button("Corriger", key=f"corriger_{i}", on_click=corriger, args=(i,))

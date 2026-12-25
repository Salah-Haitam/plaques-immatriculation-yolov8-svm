"""
annoter.py — Outil pour saisir À LA MAIN le vrai texte des plaques marocaines.

Lancement (depuis le dossier projet_CV) :
    streamlit run app/annoter.py

Le programme ne remplit JAMAIS les textes : c'est le binôme qui les tape.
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
from src import config                                  # noqa: E402
from src.recognition import FORMAT_WW, codes_vers_affichage  # noqa: E402

def _nb_lignes(chemin):
    with open(chemin, encoding="utf-8-sig") as f:
        return max(0, sum(1 for _ in f) - 1)


FICHIERS = {
    f"Validation ({_nb_lignes(config.MAROC_VAL_LABELS_CSV)} plaques)": ("val", config.MAROC_VAL_LABELS_CSV),
    f"Test officiel ({_nb_lignes(config.MAROC_LABELS_CSV)} plaques)": ("test", config.MAROC_LABELS_CSV),
}
CARACTERES_AUTORISES = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ|/?")
ZOOM = 3


# ---------------------------------------------------------------------------
# Lecture / écriture du CSV
# ---------------------------------------------------------------------------
def lire_csv(chemin):
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def enregistrer_texte(chemin, image, texte):
    """Met à jour UNE ligne du CSV.

    On relit le fichier juste avant d'écrire : si l'autre membre du binôme a
    enregistré une autre plaque entre-temps, son travail n'est pas écrasé.
    """
    lignes = lire_csv(chemin)
    for l in lignes:
        if l["image"] == image:
            l["texte"] = texte
    temporaire = chemin.with_suffix(".tmp")
    with open(temporaire, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "texte"])
        w.writeheader()
        w.writerows(lignes)
    os.replace(temporaire, chemin)           # remplacement en une seule fois


def signaler_lettre_inconnue(nom_fichier, image):
    """Ajoute la plaque à lettres_inconnues.txt (une seule fois)."""
    ligne = f"{nom_fichier},{image}"
    deja = config.LETTRES_INCONNUES.read_text(encoding="utf-8").splitlines() if config.LETTRES_INCONNUES.exists() else []
    if ligne not in deja:
        with open(config.LETTRES_INCONNUES, "a", encoding="utf-8") as f:
            f.write(ligne + "\n")


def verifier(texte):
    """Petits contrôles de la convention de saisie (avertissements seulement)."""
    alertes = []
    if " " in texte:
        alertes.append("Pas d'espaces : marocaine = 12345|B|6 (barres « | »), provisoire = 609008WW (collé), "
                       "étrangère = AL652AE (collé)")
    hors = sorted(set(texte) - CARACTERES_AUTORISES - {" "})
    if hors:
        alertes.append(f"Caractères non prévus par la convention : {' '.join(hors)}")
    if texte.count("|") not in (0, 2) and "/" not in texte:
        alertes.append("Une plaque marocaine sur 1 ligne a normalement 2 barres : 12345|B|6")
    if "WW" in texte and not FORMAT_WW.fullmatch(texte):
        if "|" in texte:
            alertes.append("Plaque provisoire WW : pas de barres. Format : 1 à 6 chiffres puis WW, ex. 609008WW")
        else:
            alertes.append("Plaque provisoire WW : 1 à 6 chiffres puis WW, ex. 609008WW "
                           "(si c'est une plaque étrangère, ignorez ce message)")
    if "?" in texte and len(texte) > 1 and texte.replace("?", "") == "":
        alertes.append("Plaque entièrement illisible : mettre un seul « ? »")
    return alertes


# ---------------------------------------------------------------------------
# Actions des boutons (exécutées avant l'affichage de la page)
# ---------------------------------------------------------------------------
def inserer(code):
    st.session_state.saisie = st.session_state.saisie + code


def effacer_dernier():
    st.session_state.saisie = st.session_state.saisie[:-1]


def illisible():
    st.session_state.saisie = "?"


def autre_lettre(nom_fichier, image):
    inserer("X")
    signaler_lettre_inconnue(nom_fichier, image)


def aller_a(nouvel_indice, chemin_csv, sauver_image=None):
    """Sauvegarde la saisie en cours (si demandé), puis change de plaque."""
    if sauver_image is not None:
        enregistrer_texte(chemin_csv, sauver_image, st.session_state.saisie.strip().upper())
    st.session_state.indice = nouvel_indice
    lignes = lire_csv(chemin_csv)
    st.session_state.saisie = lignes[nouvel_indice]["texte"]


def corriger(indice, chemin_csv):
    """Depuis la relecture : ouvrir cette plaque en mode Annotation."""
    st.session_state.mode = "Annotation"
    aller_a(indice, chemin_csv)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Annotation des plaques marocaines", layout="wide")
st.title("Annotation des plaques marocaines")

with st.sidebar:
    choix = st.selectbox("Fichier à annoter", list(FICHIERS))
    nom_dossier, chemin_csv = FICHIERS[choix]
    lignes = lire_csv(chemin_csv)
    N = len(lignes)
    st.markdown("**Plage de plaques** (pour se répartir le travail)")
    debut = st.number_input("De la plaque n°", 1, N, 1, key=f"debut_{nom_dossier}")
    fin = st.number_input("à la plaque n°", 1, N, N, key=f"fin_{nom_dossier}")
    mode = st.radio("Mode", ["Annotation", "Relecture"], key="mode")
    st.markdown("---")
    st.markdown(
        "**Convention**\n"
        "- marocaine : `12345|B|6`\n"
        "- provisoire (véhicule neuf) : `609008WW` (1 à 6 chiffres + WW, sans barres)\n"
        "- étrangère : `AL652AE` (sans barres)\n"
        "- 2 lignes : haut `/` bas, ex. `B|6/12345`\n"
        "- caractère illisible : `?` (ex. `12?45|B|6`)\n"
        "- plaque illisible : `?` seul\n"
        "- lettres : " + ", ".join(f"{a} = {c}" for c, a in config.LETTRES_ARABES.items())
        + ", autre = X\n"
        "- **W** entre deux barres = و (arabe) ; **W** sans barres = W latin")
    st.markdown("---")
    st.caption("Projet Vision Artificielle — Prof. Houda Orchi — EMSI 2026-2027  \n"
               "Chouaib Iktache, Salah-Eddine Haitam")

if fin < debut:
    st.error("La fin de la plage doit être après le début.")
    st.stop()
plage = list(range(debut - 1, fin))

# (Ré)initialisation quand on change de fichier ou de plage
cle_plage = (choix, debut, fin)
if st.session_state.get("cle_plage") != cle_plage:
    st.session_state.cle_plage = cle_plage
    st.session_state.indice = plage[0]
    st.session_state.saisie = lignes[plage[0]]["texte"]

faites = sum(1 for l in lignes if l["texte"].strip())
faites_plage = sum(1 for i in plage if lignes[i]["texte"].strip())
c1, c2 = st.columns(2)
c1.metric("Plaques annotées (fichier)", f"{faites} / {N}")
c2.metric(f"Dans votre plage ({debut}-{fin})", f"{faites_plage} / {len(plage)}")
st.progress(faites / N)

if mode == "Annotation":
    i = st.session_state.indice
    image = lignes[i]["image"]
    chemin_png = config.A_ANNOTER_DIR / nom_dossier / (Path(image).stem + ".png")
    st.subheader(f"Plaque {i + 1} / {N}")
    st.caption(image)
    img = Image.open(chemin_png)
    st.image(img.resize((img.width * ZOOM, img.height * ZOOM), Image.LANCZOS))

    st.text_input("Texte de la plaque", key="saisie")
    # Boutons des lettres arabes (la lettre affichée, le code inséré)
    colonnes = st.columns(len(config.LETTRES_ARABES) + 4)
    for col, (code, lettre) in zip(colonnes, config.LETTRES_ARABES.items()):
        col.button(f"{lettre}  ({code})", on_click=inserer, args=(code,), width="stretch")
    colonnes[-4].button("|  barre", on_click=inserer, args=("|",), width="stretch")
    colonnes[-3].button("WW  provisoire", on_click=inserer, args=("WW",), width="stretch")
    colonnes[-2].button("/  2 lignes", on_click=inserer, args=("/",), width="stretch")
    colonnes[-1].button("⌫ effacer", on_click=effacer_dernier, width="stretch")
    a, b, c, d = st.columns(4)
    a.button("Autre lettre (X)", on_click=autre_lettre, args=(nom_dossier, image), width="stretch")
    b.button("Illisible (?)", on_click=illisible, width="stretch")
    position = plage.index(i)
    c.button("◀ Précédent", disabled=position == 0, width="stretch",
             on_click=aller_a, args=(plage[max(0, position - 1)], chemin_csv, image))
    d.button("Suivant ▶ (enregistre)", width="stretch",
             on_click=aller_a, args=(plage[min(len(plage) - 1, position + 1)], chemin_csv, image))

    texte = st.session_state.saisie.strip().upper()
    if texte:
        st.markdown(f"Aperçu : **{codes_vers_affichage(texte)}**")
    for alerte in verifier(texte):
        st.warning(alerte)
    if position == len(plage) - 1:
        st.info("Dernière plaque de votre plage : cliquez sur « Suivant » pour l'enregistrer.")

else:  # Relecture
    st.subheader(f"Relecture des plaques {debut} à {fin}")
    for i in plage:
        image, texte = lignes[i]["image"], lignes[i]["texte"]
        chemin_png = config.A_ANNOTER_DIR / nom_dossier / (Path(image).stem + ".png")
        g, m, d = st.columns([3, 2, 1])
        img = Image.open(chemin_png)
        g.image(img.resize((img.width * 2, img.height * 2), Image.LANCZOS), caption=f"{i + 1}. {image}")
        if texte.strip():
            m.markdown(f"### {codes_vers_affichage(texte)}")
            m.caption(f"saisi : `{texte}`")
            for alerte in verifier(texte.strip().upper()):
                m.warning(alerte)
        else:
            m.markdown("*(pas encore annotée)*")
        d.button("Corriger", key=f"corriger_{i}", on_click=corriger, args=(i, chemin_csv))

"""
app.py — Dashboard du projet (3 pages : Démo, Résultats, Erreurs).

Lancement (depuis le dossier projet_CV) :
    streamlit run app/app.py          puis ouvrir http://localhost:8501
Avec Docker :
    docker compose up

Le dashboard ne modifie rien : il APPELLE la chaîne figée (page Démo) et LIT les
résultats déjà calculés (results/*.json, *.csv). Les scores de test viennent de
results/scores_finaux.json, écrit après les évaluations UNIQUES du test.

Projet Vision Artificielle — Prof. Houda Orchi — EMSI 2026-2027
Chouaib Iktache, Salah-Eddine Haitam
"""
import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src import config                                     # noqa: E402

R = config.RESULTS_DIR
EXEMPLES = RACINE / "app" / "exemples"

# Couleurs : les mêmes partout
BLEU = "#185FA5"          # plaques latines / accent
VERT = "#2E7D5B"          # plaques marocaines
ROUGE = "#B23B3B"         # erreurs
GRIS = "#8A919B"
BLEU_PALE = "#8DB3DA"     # latines, score sans les doublons (audit)
GRIS_CLAIR = "#E3E6EA"
TEXTE = "#1F2A37"
BLEU_BGR = (165, 95, 24)  # le même bleu, pour OpenCV

# Exemples de la démo (aucune image de test, voir app/exemples/SOURCES.txt)
EXEMPLES_DEMO = [("hf_validation_1.jpg", "Plaque latine"),
                 ("maroc_train_3.jpg", "Marocaine normale"),
                 ("maroc_validation_1.jpg", "Marocaine provisoire (WW)"),
                 ("maroc_train_2.jpg", "Cas d'échec")]
CAUSES = ["correcte", "trop petite (< 30 px)", "non détectée", "mauvaise segmentation", "caractère mal lu"]
NOMS_TYPES = {"Latine": ("Latine", "latine"), "Maroc normale": ("Maroc", "maroc"),
              "Maroc provisoire (WW)": ("Maroc provisoire (WW)", "maroc")}


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Plaques d'immatriculation — EMSI", layout="wide")
st.markdown(f"""
<style>
  .block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}}
  h1, h2, h3 {{color: {TEXTE}; font-weight: 600; letter-spacing: -0.01em;}}
  .sous-titre {{color: #5B6470; font-size: 1.02rem; margin: -0.4rem 0 1.4rem 0;}}
  .carte {{border: 1px solid {GRIS_CLAIR}; border-radius: 10px; padding: 16px 20px; background: #FFFFFF;
           height: 100%;}}
  .kpi {{min-height: 132px;}}
  .kpi .kpi-titre {{white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}}
  .kpi-titre {{color: #5B6470; font-size: 0.82rem; margin-bottom: 6px;}}
  .kpi-valeur {{color: {TEXTE}; font-size: 2.0rem; font-weight: 600; line-height: 1.1;}}
  .kpi-marge {{color: #6B7480; font-size: 0.78rem; margin-top: 6px;}}
  .badge {{display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
           font-weight: 500; border: 1px solid; white-space: nowrap;}}
  .badge-latine {{color: {BLEU}; border-color: #B9D0E8; background: #EEF4FA;}}
  .badge-maroc {{color: {VERT}; border-color: #BCDCCB; background: #EEF7F2;}}
  .badge-erreur {{color: {ROUGE}; border-color: #E8C1C1; background: #FBF0F0;}}
  .badge-neutre {{color: #4B5563; border-color: #D5D9DE; background: #F5F7FA;}}
  .badge-optimiste {{color: #8A5A00; border-color: #E6CF9C; background: #FFF8E8;}}
  .plaque {{display: flex; flex-direction: column; gap: 4px;}}
  .plaque-ligne {{display: flex; align-items: center; gap: 0.45em; direction: ltr; flex-wrap: wrap;}}
  .plaque-ligne .bloc {{display: flex; direction: ltr; unicode-bidi: isolate;}}
  .plaque-ligne .ar {{direction: rtl; unicode-bidi: isolate; font-family: 'Segoe UI', 'Noto Naskh Arabic',
                      'DejaVu Sans', sans-serif;}}
  .plaque-ligne .sep {{color: #A0A7B0; font-weight: 300;}}
  .grand {{font-size: 3.1rem; font-weight: 600; color: {TEXTE}; letter-spacing: 0.04em; line-height: 1.15;}}
  .moyen {{font-size: 1.15rem; font-weight: 600; color: {TEXTE}; letter-spacing: 0.03em;}}
  .diff {{color: {ROUGE}; background: #FBE3E3; border-radius: 3px;}}
  .etiquette {{color: #6B7480; font-size: 0.8rem;}}
  .info-ligne {{color: #4B5563; font-size: 0.92rem; margin: 4px 0;}}
  .info-ligne b {{color: {TEXTE};}}
  .lire {{color: #6B7480; font-size: 0.85rem; border-left: 3px solid {GRIS_CLAIR}; padding: 2px 0 2px 10px;
          margin: 2px 0 18px 0;}}
  .credits {{color: #6B7480; font-size: 0.82rem; line-height: 1.55;}}
  /* Zone d'envoi : textes intégrés de Streamlit (en anglais) remplacés par du français */
  [data-testid="stFileUploaderDropzoneInstructions"] {{display: none;}}
  [data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * {{font-size: 0 !important;}}
  [data-testid="stFileUploaderDropzone"] button svg {{display: none;}}
  [data-testid="stFileUploaderDropzone"] button::after {{content: "Choisir une photo"; font-size: 0.9rem !important;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Petits outils
# ---------------------------------------------------------------------------
def html_bloc(contenu):
    st.markdown(contenu, unsafe_allow_html=True)


def lire_json(nom):
    chemin = R / nom
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else None


def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f} %".replace(".", ",")


def nb(x, d=3):
    return "—" if x is None else f"{x:.{d}f}".replace(".", ",")


def ic(intervalle, pourcent=True):
    if not intervalle:
        return "—"
    a, b = intervalle
    return f"[{pct(a)} ; {pct(b)}]" if pourcent else f"[{nb(a)} ; {nb(b)}]"


def rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if image_bgr.ndim == 3 else image_bgr


def badge(texte, genre="neutre"):
    return f'<span class="badge badge-{genre}">{html.escape(texte)}</span>'


def titre_page(titre, phrase):
    st.title(titre)
    html_bloc(f'<div class="sous-titre">{phrase}</div>')


def comment_lire(texte):
    html_bloc(f'<div class="lire"><b>Comment lire ce graphique.</b> {texte}</div>')


def carte_kpi(titre, valeur, marge):
    return (f'<div class="carte kpi"><div class="kpi-titre">{titre}</div>'
            f'<div class="kpi-valeur">{valeur}</div><div class="kpi-marge">{marge}</div></div>')


def tableau(entetes, lignes):
    """Tableau Markdown (pas de st.dataframe : il dépend de pyarrow, bloqué sur notre machine Windows)."""
    md = "| " + " | ".join(entetes) + " |\n|" + "---|" * len(entetes) + "\n"
    for l in lignes:
        md += "| " + " | ".join(str(c) for c in l) + " |\n"
    st.markdown(md)


def figure(fig, hauteur=360, legende_en_bas=False):
    """Mise en forme commune des graphiques Plotly (sobre, fond blanc)."""
    fig.update_layout(template="plotly_white", height=hauteur, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=13, color=TEXTE),
                      legend=(dict(orientation="h", yanchor="top", y=-0.25, xanchor="left", x=0) if legende_en_bas
                              else dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)),
                      hoverlabel=dict(bgcolor="white", font_size=12), bargap=0.25)
    fig.update_xaxes(showgrid=False, linecolor=GRIS_CLAIR)
    fig.update_yaxes(gridcolor="#EEF0F3", zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})


def caractere_affiche(jeton):
    """'ar_B' -> 'ب' ; 'W' -> 'W'."""
    return config.LETTRES_ARABES.get(jeton[3:], jeton) if jeton.startswith("ar_") else jeton


def jetons_plaque(texte, arabe):
    """Texte codé -> jetons. Sur une plaque marocaine normale, une lettre est une lettre arabe."""
    return [f"ar_{c}" if (arabe and c.isalpha()) else c for c in texte]


def plaque_html(texte, type_plaque, taille="grand"):
    """Texte de plaque en HTML, chaque morceau isolé : la lettre arabe reste à sa place
    (« 12345 | ب | 6 » et non « 12345 | 6 | ب »)."""
    if not texte:
        return f'<div class="{taille}" style="color:#9AA1AA">—</div>'
    arabe = type_plaque == "Maroc normale"
    lignes_html = []
    for ligne in texte.split("/"):
        if arabe:
            morceaux = ligne.split("|")
        elif type_plaque == "Maroc provisoire (WW)" and ligne.endswith("WW"):
            morceaux = [ligne[:-2], "WW"]
        else:
            morceaux = [ligne]
        blocs = []
        for m_i, morceau in enumerate(morceaux):
            if m_i > 0 and arabe:
                blocs.append('<span class="sep">|</span>')
            chars = "".join(f'<span class="{"ar" if j.startswith("ar_") else ""}">'
                            f'{html.escape(caractere_affiche(j))}</span>' for j in jetons_plaque(morceau, arabe))
            if chars:
                blocs.append(f'<span class="bloc">{chars}</span>')
        lignes_html.append(f'<div class="plaque-ligne {taille}">{"".join(blocs)}</div>')
    return f'<div class="plaque">{"".join(lignes_html)}</div>'


FINAUX = lire_json("scores_finaux.json") or {}


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
PAGES = ["Démo", "Résultats", "Erreurs"]
page_url = st.query_params.get("page")
with st.sidebar:
    st.markdown("### Plaques d'immatriculation")
    st.caption("Détection (YOLOv8n) et lecture (segmentation OpenCV + SVM), sur CPU")
    page = st.radio("Navigation", PAGES, index=PAGES.index(page_url) if page_url in PAGES else 0,
                    label_visibility="collapsed")
    st.markdown("<div style='height: 38vh'></div>", unsafe_allow_html=True)
    st.divider()
    html_bloc('<div class="credits">Module <b>Vision Artificielle</b><br>Prof. <b>Houda Orchi</b><br>'
              'Binôme : <b>Chouaib Iktache</b> &amp; <b>Salah-Eddine Haitam</b><br>EMSI — 2026-2027</div>')


# ===========================================================================
# Page 1 : Démo
# ===========================================================================
@st.cache_resource(show_spinner="Chargement des modèles (YOLO + SVM)…")
def charger_chaine():
    from src import pipeline
    from src.detection import charger_modele
    charger_modele()
    pipeline._classifieur()
    return pipeline


@st.cache_data(show_spinner=False)
def vignette(nom, largeur=320, hauteur=200):
    """Vignette de taille fixe (image recadrée au centre) pour la rangée d'exemples."""
    image = cv2.imread(str(EXEMPLES / nom))
    h, w = image.shape[:2]
    echelle = max(largeur / w, hauteur / h)
    image = cv2.resize(image, (round(w * echelle), round(h * echelle)), interpolation=cv2.INTER_AREA)
    y0, x0 = (image.shape[0] - hauteur) // 2, (image.shape[1] - largeur) // 2
    return rgb(image[y0:y0 + hauteur, x0:x0 + largeur])


def choisir_exemple(nom):
    st.session_state.source = ("exemple", nom)


def page_demo():
    titre_page("Démo : de la photo au texte de la plaque",
               "Choisissez un exemple ou envoyez une photo : la chaîne figée détecte la plaque, découpe ses "
               "caractères, les reconnaît puis reconstruit le texte. Toutes les étapes sont affichées.")
    if "source" not in st.session_state:
        defaut = st.query_params.get("exemple")
        st.session_state.source = ("exemple", defaut if defaut and (EXEMPLES / defaut).exists()
                                   else EXEMPLES_DEMO[0][0])

    st.markdown("##### Exemples")
    cols = st.columns(len(EXEMPLES_DEMO) + 1)
    for col, (nom, legende) in zip(cols, EXEMPLES_DEMO):
        with col:
            st.image(vignette(nom), width="stretch")
            actif = st.session_state.source == ("exemple", nom)
            st.button(legende, key=f"ex_{nom}", on_click=choisir_exemple, args=(nom,), width="stretch",
                      type="primary" if actif else "secondary")
    with cols[-1]:
        fichier = st.file_uploader("Ou envoyez une photo (jpg, png)", type=["jpg", "jpeg", "png"],
                                   on_change=lambda: st.session_state.update(source=("envoi", None)))
    st.caption("Exemples tirés de la validation Hugging Face et des splits train et validation marocains : aucune image de test.")

    if st.session_state.source[0] == "envoi" and fichier is not None:
        octets, nom_image = fichier.getvalue(), fichier.name
    else:
        nom_image = st.session_state.source[1] or EXEMPLES_DEMO[0][0]
        octets = (EXEMPLES / nom_image).read_bytes()
    image = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Image illisible.")
        return

    pipeline = charger_chaine()
    with st.spinner("Lecture en cours…"):
        res = pipeline.lire_image(image)
    st.divider()

    if not res["plaques"]:
        html_bloc(f'<div class="carte"><div class="etiquette">Résultat</div>'
                  f'<div class="moyen" style="color:{ROUGE}">Aucune plaque détectée</div>'
                  f'<div class="info-ligne">YOLO n\'a trouvé aucune boîte de confiance ≥ {config.YOLO_CONF} '
                  f'(temps {1000 * res["duree_totale_s"]:.0f} ms, CPU).</div></div>')
        st.image(rgb(image), caption=f"Image d'origine : {nom_image}", width=520)
        return

    k = 0
    if len(res["plaques"]) > 1:
        k = st.selectbox("Plaque à détailler", range(len(res["plaques"])),
                         format_func=lambda i: f"Plaque {i + 1} (confiance {res['plaques'][i]['confiance']:.2f})")
    q = res["plaques"][k]
    seg = q["segmentation"]
    largeur_px = q["boite"][2] - q["boite"][0]
    nom_type, genre = NOMS_TYPES.get(q["type"], (q["type"], "neutre"))

    # --- Carte résultat
    message = ""
    if largeur_px < 30:
        message = f"Plaque trop petite pour être lue (< 30 px) : {largeur_px} px de large."
    elif not seg["caracteres"]:
        message = "Aucun caractère trouvé : la segmentation n'a gardé aucune forme."
    gauche = (f'<div class="etiquette">Texte lu</div>{plaque_html(q["texte"], q["type"])}'
              + (f'<div class="info-ligne" style="color:{ROUGE};margin-top:8px">{message}</div>' if message else ""))
    droite = (f'<div style="margin-bottom:10px">{badge(nom_type, genre)}</div>'
              f'<div class="info-ligne">Confiance de détection YOLO : <b>{q["confiance"]:.2f}</b></div>'
              f'<div class="info-ligne">Temps de traitement : <b>{1000 * res["duree_totale_s"]:.0f} ms</b> '
              f'<span class="etiquette">(dont YOLO {1000 * res["duree_yolo_s"]:.0f} ms, CPU)</span></div>'
              f'<div class="info-ligne">Plaque : <b>{largeur_px} × {q["boite"][3] - q["boite"][1]} px</b> '
              f'dans l\'image d\'origine, {len(seg["caracteres"])} caractère(s)</div>')
    html_bloc(f'<div class="carte" style="display:flex;justify-content:space-between;gap:32px;flex-wrap:wrap">'
              f'<div style="min-width:320px">{gauche}</div><div style="min-width:300px">{droite}</div></div>')
    notes = []
    if q["maroc_v2"].get("S1", {}).get("structure"):
        notes.append("structure marocaine reconnue sans barres (S1)")
    if q["maroc_v2"].get("S2"):
        notes.append("« WW » recoupé en deux (S2)")
    if notes:
        st.caption("Règles marocaines utilisées : " + " ; ".join(notes) + ".")

    # --- Image d'origine avec la boîte
    st.markdown("##### Image d'origine et plaque détectée")
    origine = image.copy()
    epaisseur = max(2, image.shape[1] // 250)
    for i, p in enumerate(res["plaques"]):
        x1, y1, x2, y2 = p["boite"]
        cv2.rectangle(origine, (x1, y1), (x2, y2), BLEU_BGR if i == k else (155, 145, 138), epaisseur)
    echelle = min(1.0, 430 / origine.shape[0], 720 / origine.shape[1])        # affichage seulement
    vue = cv2.resize(origine, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA) if echelle < 1 else origine
    c1, c2 = st.columns([3, 2])
    c1.image(rgb(vue), caption=f"{nom_image} : {image.shape[1]} × {image.shape[0]} px", width="content")
    with c2:
        st.image(rgb(q["plaque"]), caption="Plaque rognée dans l'image d'origine (+ 8 % de marge)", width="stretch")
        if abs(seg.get("angle", 0)) > 0:
            st.caption(f"Plaque penchée de {seg['angle']:.1f}° : redressée par cisaillement avant la segmentation.")

    # --- Pipeline étape par étape
    st.markdown("##### La chaîne, étape par étape")
    e = seg["etapes"]
    onglets = st.tabs(["1. Image 320 × 320", "2. Plaque rognée", "3. Binarisation", "4. Contours",
                       "5. Caractères 20 × 20"])
    with onglets[0]:
        img320 = res["image_320"].copy()
        x1, y1, x2, y2 = (int(round(v)) for v in q["boite_320"])
        cv2.rectangle(img320, (x1, y1), (x2, y2), BLEU_BGR, 2)
        c1, c2 = st.columns([1, 2])
        c1.image(rgb(img320), width="stretch")
        c2.markdown("L'image est réduite en **320 × 320 sans déformation** (bandes grises). C'est l'entrée de "
                    "**YOLOv8-nano**. La boîte trouvée ici est ensuite **remise à l'échelle de l'image d'origine** : "
                    "la plaque est rognée dans l'original, jamais dans cette petite image.")
    with onglets[1]:
        c1, c2 = st.columns([2, 1])
        c1.image(rgb(q["plaque"]), width="stretch")
        c2.markdown(f"Boîte YOLO + **8 % de marge** de chaque côté, pour ne pas couper un caractère. "
                    f"Taille : {q['plaque'].shape[1]} × {q['plaque'].shape[0]} px.")
    with onglets[2]:
        cols = st.columns(5)
        for col, (cle, legende) in zip(cols, [("gris", "Gris + CLAHE"), ("binaire", "Otsu (seuil du centre)"),
                                               ("ouverture", "Ouverture 2 × 2"), ("fermeture", "Fermeture 2 × 2"),
                                               ("sans_bords", "Taches du bord effacées")]):
            col.image(e[cle], caption=legende, width="stretch")
        st.caption(f"Sens retenu : texte {'clair sur fond foncé' if seg['texte_clair'] else 'foncé sur fond clair'} "
                   f"(les deux sens sont essayés), {seg['nb_lignes']} ligne(s).")
    with onglets[3]:
        from src.segmentation import dessiner_contours
        st.image(rgb(dessiner_contours(seg)), width="stretch")
        raisons = Counter(r for _, r in seg["rejets"])
        st.caption("Vert : caractères gardés. Rouge : formes écartées"
                   + (" (" + ", ".join(f"{r} : {n}" for r, n in raisons.most_common()) + ")" if raisons else "") + ".")
    with onglets[4]:
        cars = seg["caracteres"]
        if not cars:
            st.info("Aucun caractère trouvé.")
        else:
            grands = [cv2.resize(c, (72, 72), interpolation=cv2.INTER_NEAREST) for c in cars]
            legendes = [caractere_affiche(f) + (f" (d'abord {caractere_affiche(t)})" if t != f else "")
                        for t, f in zip(q["classes_toutes"], q["classes"])]
            st.image(grands, caption=legendes, width=72)
            st.caption("Sous chaque caractère : la classe prédite par le SVM + HOG. Entre parenthèses : la 1re "
                       "lecture avec toutes les classes, quand le type de plaque ou la correction par position l'a "
                       "changée.")


# ===========================================================================
# Page 2 : Résultats
# ===========================================================================
@st.cache_data(show_spinner="Calcul de la matrice de confusion (validation)…")
def matrice_confusion_validation():
    """Matrice de confusion du modèle retenu sur les vrais caractères de la VALIDATION HF
    (le modèle figé est seulement appelé ; aucune donnée de test)."""
    chemin = config.DATA_DIR / "caracteres_reels_hf_validation.npz"
    if not chemin.exists():
        return None
    from src.classifier import charger_modele, predire
    d = np.load(chemin)
    pred = predire(charger_modele(config.MODELS_DIR / "caracteres_svm_hog.joblib"), d["X"])
    ordre = lambda c: (c.startswith("ar_") or c == "|", not c.isdigit(), c)
    vraies, predites = sorted(set(d["y"]), key=ordre), sorted(set(d["y"]) | set(pred), key=ordre)
    iv, ip = {c: i for i, c in enumerate(vraies)}, {c: i for i, c in enumerate(predites)}
    m = np.zeros((len(vraies), len(predites)), dtype=int)
    for v, p in zip(d["y"], pred):
        m[iv[v], ip[p]] += 1
    return vraies, predites, m


def courbes_yolo():
    chemin = config.MODELS_DIR / "yolo_runs" / "plaques_yolov8n" / "results.csv"
    if not chemin.exists():
        return None
    lignes = list(csv.DictReader(open(chemin, encoding="utf-8")))
    return {k.strip(): [float(l[k]) for l in lignes] for k in lignes[0]}


def page_resultats():
    titre_page("Résultats",
               "Scores du TEST, calculés une seule fois après le gel de la chaîne. Entre crochets : l'intervalle de "
               "confiance à 95 % (la marge d'incertitude due à la taille des jeux de test).")
    if not FINAUX:
        st.warning("results/scores_finaux.json absent : évaluation finale pas encore faite.")
        return
    det = {d["jeu"]: d for d in FINAUX["detection"]["officiel"]}
    marges = dict(FINAUX["detection"]["IC95"])
    sans_doublons = FINAUX.get("detection_latines_sans_doublons")      # audit final : 3 doublons Kaggle retirés
    if sans_doublons:
        det["latines_sd"] = sans_doublons["corrige_43_images"]
        marges["latines_sd"] = sans_doublons["corrige_43_images_IC95"]
    car = FINAUX["caracteres"]["resume"]
    hf = FINAUX["hf_test"]
    t = FINAUX["temps"]

    # --- Chiffres clés
    cartes = [
        carte_kpi("Détection Maroc", nb(det['marocaines']['mAP50']),
                  f"mAP@0.5 · IC 95 % {ic(marges['marocaines']['mAP50'], False)} · 65 images"),
        carte_kpi("Détection latines", nb(det['latines']['mAP50']),
                  f"mAP@0.5 · IC 95 % {ic(marges['latines']['mAP50'], False)} · 46 images"
                  + (f" · sans les 3 doublons : {nb(det['latines_sd']['mAP50'])}" if sans_doublons else "")),
        carte_kpi("Caractères SVM + HOG", nb(car["SVM hog"]["test_toutes"]["moyenne"]),
                  f"précision ± {nb(car['SVM hog']['test_toutes']['ecart_type'])} (3 graines) · 1658 vrais caractères"),
        carte_kpi("Plaques latines exactes", pct(hf["verifiees_texte_corrige"]["exactes"]),
                  f"IC 95 % {ic(hf['verifiees_texte_corrige']['exactes_IC95'])} · 82 plaques vérifiées"),
        carte_kpi("Temps CPU par image", f"{t['moyenne']:.0f} ms",
                  f"médiane {t['mediane']:.0f} ms · 95 % des images sous {t['p95']:.0f} ms"),
    ]
    for col, c in zip(st.columns(5), cartes):
        with col:
            html_bloc(c)
    st.write("")

    onglets = st.tabs(["Détection", "Caractères", "Plaque complète"])

    # --- Détection
    with onglets[0]:
        st.markdown("##### Scores de détection sur le test (YOLOv8n, CPU, 320 × 320, 40 époques)")
        noms = ["Précision", "Rappel", "mAP@0.5", "mAP@0.5:0.95"]
        cles = ["precision", "rappel", "mAP50", "mAP50_95"]
        fig = go.Figure()
        series = [("latines", "Latines (Kaggle, 46 images, officiel)", BLEU)]
        if sans_doublons:
            series.append(("latines_sd", "Latines sans les 3 doublons (43 images)", BLEU_PALE))
        series.append(("marocaines", "Marocaines (65 images)", VERT))
        for jeu, nom, couleur in series:
            v = [det[jeu][k] for k in cles]
            bas = [x - marges[jeu][k][0] for x, k in zip(v, cles)]
            haut = [marges[jeu][k][1] - x for x, k in zip(v, cles)]
            fig.add_bar(x=noms, y=v, name=nom, marker_color=couleur,
                        error_y=dict(type="data", array=haut, arrayminus=bas, color="#4B5563", thickness=1.2, width=5),
                        text=[nb(x) for x in v], textposition="inside", insidetextanchor="start",
                        customdata=[ic(marges[jeu][k], False) for k in cles],
                        hovertemplate="%{x} : %{y:.3f}<br>IC 95 % %{customdata}<extra>" + nom + "</extra>")
        fig.update_yaxes(range=[0, 1.05], title="score")
        figure(fig, 380)
        comment_lire("Chaque groupe de barres compare les plaques latines (bleu) et marocaines (vert). Le trait noir "
                     "est l'intervalle de confiance à 95 % : avec seulement 46 et 65 images, deux barres dont les traits "
                     "se chevauchent ne sont pas vraiment différentes. Le mAP@0.5:0.95 est plus bas car il exige des "
                     "boîtes très précises. Bleu clair : le même modèle figé, relancé sans les 3 images du test Kaggle "
                     "qui ont une jumelle en train ou en val (trouvées à l'audit final) ; le score officiel est gardé.")
        st.markdown("##### Courbes d'entraînement")
        courbes = courbes_yolo()
        if courbes:
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Perte de position des boîtes",
                                                                "mAP sur la validation"))
            ep = courbes["epoch"]
            fig.add_scatter(x=ep, y=courbes["train/box_loss"], name="perte, entraînement", line=dict(color=BLEU),
                            row=1, col=1)
            fig.add_scatter(x=ep, y=courbes["val/box_loss"], name="perte, validation",
                            line=dict(color=BLEU, dash="dash"), row=1, col=1)
            fig.add_scatter(x=ep, y=courbes["metrics/mAP50(B)"], name="mAP@0.5", line=dict(color=TEXTE), row=1, col=2)
            fig.add_scatter(x=ep, y=courbes["metrics/mAP50-95(B)"], name="mAP@0.5:0.95",
                            line=dict(color=GRIS, dash="dot"), row=1, col=2)
            fig.update_xaxes(title="époque")
            fig.update_layout(hovermode="x unified")
            figure(fig, 380, legende_en_bas=True)
            comment_lire("À gauche, l'erreur de position des boîtes baisse sur l'entraînement comme sur la validation : "
                         "pas de sur-apprentissage visible. À droite, le mAP de validation se stabilise vers la fin ; le "
                         "meilleur modèle (époque 38) est celui qui est utilisé.")
        elif (R / "yolo_courbes_entrainement.png").exists():
            st.image(str(R / "yolo_courbes_entrainement.png"), width="stretch")

    # --- Caractères
    with onglets[1]:
        st.markdown("##### K-NN et SVM, sur pixels bruts et sur HOG : moyenne ± écart-type sur 3 graines")
        modeles = [("K-NN pixels", "K-NN + pixels"), ("K-NN hog", "K-NN + HOG"),
                   ("SVM pixels", "SVM + pixels"), ("SVM hog", "SVM + HOG (retenu)")]
        fig = go.Figure()
        for cle, nom, couleur in [("synth_test", "Caractères synthétiques (test)", "#C5CBD3"),
                                  ("test_toutes", "Vrais caractères du test, toutes classes", BLEU),
                                  ("test_latines", "Vrais caractères du test, classes latines", "#7FA7D1")]:
            moy = [car[m][cle]["moyenne"] for m, _ in modeles]
            et = [car[m][cle]["ecart_type"] for m, _ in modeles]
            fig.add_bar(x=[n for _, n in modeles], y=moy, name=nom, marker_color=couleur,
                        error_y=dict(type="data", array=et, color="#4B5563", thickness=1.2, width=4),
                        text=[nb(x) for x in moy], textposition="inside", insidetextanchor="start",
                        customdata=[nb(x) for x in et],
                        hovertemplate="%{x}<br>%{y:.3f} ± %{customdata}<extra>" + nom + "</extra>")
        fig.update_yaxes(range=[0.6, 1.0], title="précision")
        figure(fig, 400)
        comment_lire("Pour chaque modèle : en gris, le score sur des caractères synthétiques semblables à "
                     "l'entraînement ; en bleu, sur de vrais caractères découpés sur les plaques du test (1658). "
                     "L'écart gris → bleu est le fossé entre synthétique et réel. Le trait noir montre la variation "
                     "d'une graine à l'autre. L'axe commence à 0,6 pour mieux voir les écarts.")
        st.markdown("##### Matrice de confusion du modèle retenu (SVM + HOG)")
        mc = matrice_confusion_validation()
        if mc:
            vraies, predites, m = mc
            nom_long = lambda c: f"lettre arabe {caractere_affiche(c)}" if c.startswith("ar_") else c
            part = m / np.maximum(1, m.sum(axis=1, keepdims=True))
            survol = np.array([[f"{nom_long(v)} → {nom_long(p)}" for p in predites] for v in vraies])
            fig = go.Figure(go.Heatmap(z=part, x=[caractere_affiche(c) for c in predites], y=vraies,
                                       customdata=np.dstack([m, survol]),
                                       colorscale=[[0, "#FFFFFF"], [0.15, "#DCE8F4"], [1, BLEU]],
                                       hovertemplate="vrai → prédit : %{customdata[1]}<br>%{customdata[0]} caractères "
                                                     "(%{z:.0%} de la ligne)<extra></extra>", showscale=False,
                                       xgap=1, ygap=1))
            fig.update_yaxes(autorange="reversed", title="vraie classe", tickfont=dict(size=11))
            fig.update_xaxes(title="classe prédite (les 6 dernières colonnes : lettres arabes, puis la barre « | »)",
                             tickfont=dict(size=12), tickangle=0, side="bottom")
            figure(fig, 560)
            comment_lire("Chaque ligne est une vraie classe (les vrais caractères sont latins), chaque colonne la classe prédite. La diagonale = bien lu. "
                         "Une case foncée hors de la diagonale est une confusion fréquente (survolez pour le nombre) : "
                         "« 1 » lu comme la lettre arabe alif, « 0 » lu « O ». Matrice obtenue en appelant le modèle figé "
                         "sur les 3267 vrais caractères de la VALIDATION HF ; celle du test est dans l'encadré ci-dessous.")
            with st.expander("Matrice de confusion sur les vrais caractères du TEST (évaluation unique, image)"):
                if (R / "confusion_svm_hog_reels_test_v2.png").exists():
                    st.image(str(R / "confusion_svm_hog_reels_test_v2.png"), width="stretch")
        elif (R / "confusion_svm_hog_reels_test_v2.png").exists():
            st.image(str(R / "confusion_svm_hog_reels_test_v2.png"),
                     caption="Vrais caractères du test (évaluation unique)", width="stretch")

    # --- Plaque complète
    with onglets[2]:
        mv = FINAUX["maroc_validation_optimiste"]
        st.markdown("##### Plaques entièrement justes et taux d'erreur caractère (CER)")
        jeux = [("Test HF complet<br>(733)", hf["toutes"], BLEU),
                ("Test HF, vietnamiennes<br>1 ligne (291)", hf["format vietnamien, 1 ligne"], BLEU),
                ("Test HF, vérifiées<br>à la main (82)", hf["verifiees_texte_corrige"], BLEU),
                ("Validation marocaine<br>35 plaques, optimiste", mv["uniques"], VERT)]
        c1, c2 = st.columns(2)
        for col, cle, titre, en_pct in [(c1, "exactes", "Plaques entièrement justes", True),
                                        (c2, "CER", "CER (plus bas = mieux)", False)]:
            with col:
                v = [b[cle] for _, b, _ in jeux]
                i95 = [b[f"{cle}_IC95"] for _, b, _ in jeux]
                fig = go.Figure(go.Bar(
                    x=[n for n, _, _ in jeux], y=v, marker_color=[c for _, _, c in jeux],
                    error_y=dict(type="data", array=[h - x for x, (_, h) in zip(v, i95)],
                                 arrayminus=[x - b for x, (b, _) in zip(v, i95)], color="#4B5563", thickness=1.2, width=5),
                    text=[pct(x) if en_pct else nb(x) for x in v], textposition="inside", insidetextanchor="start",
                    textfont=dict(color="white"), customdata=[ic(i, en_pct) for i in i95],
                    hovertemplate="%{x}<br>%{text}<br>IC 95 % %{customdata}<extra></extra>"))
                fig.update_layout(title=dict(text=titre, font=dict(size=14)), showlegend=False)
                fig.update_yaxes(tickformat=".0%" if en_pct else ".2f", range=[0, 0.7])
                figure(fig, 380)
        comment_lire("Bleu : plaques latines (test Hugging Face) ; vert : plaques marocaines. Le trait noir est "
                     "l'intervalle de confiance à 95 %. Le test HF complet est une borne basse (40 % des textes "
                     "Hugging Face vérifiés sont faux) ; les vietnamiennes d'une ligne ont des textes fiables. Le score "
                     "marocain vient de la validation, sur laquelle les règles ont été réglées : il est optimiste, et "
                     "très incertain (35 plaques).")
        html_bloc(f'<div class="carte" style="margin:6px 0 18px 0">'
                  f'<div style="margin-bottom:8px"><b>Plaques marocaines</b></div>'
                  f'<div class="info-ligne">{badge("Test", "neutre")}&nbsp; <b>Test : pas de score de lecture '
                  f'(textes non annotés).</b> La chaîne figée a lu les 53 plaques une fois '
                  f'({FINAUX["maroc_test"]["detectees"]["nb"]}/{FINAUX["maroc_test"]["detectees"]["sur"]} détectées).'
                  f'</div><div class="info-ligne">{badge("Validation", "maroc")} {badge("optimiste", "optimiste")}&nbsp; '
                  f'Plaques uniques : <b>{pct(mv["uniques"]["exactes"])}</b> exactes {ic(mv["uniques"]["exactes_IC95"])}, '
                  f'CER <b>{nb(mv["uniques"]["CER"])}</b> {ic(mv["uniques"]["CER_IC95"], False)} ; photos : '
                  f'{mv["photos"]["exactes_nb"]}/{mv["photos"]["plaques"]} exactes. Les règles marocaines ont été '
                  f'réglées sur ces photos.</div></div>')

        st.markdown("##### Causes d'échec")
        fig = go.Figure()
        for nom, b, couleur in [("Test HF (733 plaques)", hf["toutes"], BLEU),
                                ("Validation marocaine (60 photos)", mv["photos"], VERT)]:
            n = b["plaques"]
            fig.add_bar(y=CAUSES, x=[b["causes"].get(c, 0) / n for c in CAUSES], name=nom, orientation="h",
                        marker_color=couleur, customdata=[b["causes"].get(c, 0) for c in CAUSES],
                        text=[pct(b["causes"].get(c, 0) / n, 0) for c in CAUSES], textposition="outside",
                        hovertemplate="%{y} : %{customdata} (%{x:.1%})<extra>" + nom + "</extra>")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickformat=".0%", range=[0, 0.8])
        figure(fig, 360)
        comment_lire("Chaque plaque reçoit une seule cause, dans l'ordre : trop petite → non détectée → mauvaise "
                     "segmentation (nombre de caractères faux) → caractère mal lu. La segmentation est la première "
                     "cause d'échec, pour les plaques latines comme marocaines.")
        noms_traits = {"|": "barre « | »", "1": "chiffre « 1 »", "ar_A": "lettre alif"}
        with st.expander("Plaques marocaines : barres « | », « 1 » et lettre alif à la bonne place (validation)"):
            tableau(["Trait annoté", "Nombre", "Bonne place", "Lu comme un autre trait", "Lu autre caractère",
                     "Perdu", "Lu en trop ailleurs"],
                    [[noms_traits[k], c.get("annotes", 0), c.get("bonne place", 0),
                      sum(n for kk, n in c.items() if kk.startswith("lu « ")), c.get("lu autre caractère", 0),
                      c.get("perdu", 0), c.get("lu en trop", 0)] for k, c in mv["traits"].items()])


# ===========================================================================
# Page 3 : Erreurs
# ===========================================================================
@st.cache_resource(show_spinner="Chargement des images du test Hugging Face…")
def images_hf(split):
    """{(image_id, indice): (octets de l'image, vraie boîte)} ; vide si les données sont absentes."""
    from src import recognition
    if not (config.HF_DIR / f"{split}.parquet").exists():
        return {}
    return {(str(p["image_id"]), str(p["indice"])): (p["image_bytes"], p["boite"])
            for p in recognition.charger_hf(split) if p["rejet"] is None}


@st.cache_data(show_spinner=False, max_entries=500)
def plaque_rognee(jeu, cle):
    from src.segmentation import rogner_avec_marge
    if jeu == "hf":
        donnees = images_hf("test").get(cle)
        if not donnees:
            return None
        from src.recognition import decoder_image
        image, boite = decoder_image(donnees[0]), donnees[1]
    else:
        nom, boite = cle
        chemin = config.YOLO_DATASET_DIR / "images" / "val" / nom
        if not chemin.exists():
            return None
        image, boite = cv2.imread(str(chemin)), json.loads(boite)
    plaque, _ = rogner_avec_marge(image, boite)
    return cadre_fixe(rgb(plaque)) if plaque.size else None


def cadre_fixe(im, largeur=300, hauteur=120, fond=(245, 247, 250)):
    """Affichage seulement : la plaque est centrée dans un cadre de taille fixe (cartes de même hauteur)."""
    h, w = im.shape[:2]
    e = min(largeur / w, hauteur / h)
    im = cv2.resize(im, (max(1, round(w * e)), max(1, round(h * e))),
                    interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR)
    cadre = np.full((hauteur, largeur, 3), fond, dtype=np.uint8)
    y, x = (hauteur - im.shape[0]) // 2, (largeur - im.shape[1]) // 2
    cadre[y:y + im.shape[0], x:x + im.shape[1]] = im
    return cadre


def lignes_erreurs(jeu):
    if jeu == "hf":
        L = list(csv.DictReader(open(R / "pipeline_hf_test.csv", encoding="utf-8")))
        for l in L:
            l["cle"] = (l["image_id"], l["indice"])
        return L
    L = [l for l in csv.DictReader(open(R / "maroc_validation_chaine_figee.csv", encoding="utf-8"))
         if l["cause"] in CAUSES]
    for l in L:
        l["cle"] = (l["image"], l["vraie_boite"])
    return L


def textes_compares(l, jeu):
    """HTML du texte lu et du texte attendu, caractères différents surlignés en rouge."""
    from src.pipeline import aligner
    if jeu == "hf":
        tl, tv = list(l["texte_lu"]), list(l["vrai_texte"])
    else:
        tl = jetons_plaque(l["lu_normalise"], l["type"] == "Maroc normale")
        tv = jetons_plaque(l["vrai_texte"], l["genre"] == "normale")
    diff_lu, diff_vrai, i, j = set(), set(), 0, 0
    for v, p in aligner(tl, tv):
        if p is not None:
            if p != v:
                diff_lu.add(i)
            i += 1
        if v is not None:
            if p != v:
                diff_vrai.add(j)
            j += 1

    def rendu(jetons, diff):
        if not jetons:
            return '<span style="color:#9AA1AA">—</span>'
        return "".join(f'<span class="{"ar " if t.startswith("ar_") else ""}{"diff" if k in diff else ""}">'
                       f'{html.escape(caractere_affiche(t))}</span>' for k, t in enumerate(jetons))
    return (f'<div class="plaque-ligne moyen"><span class="bloc">{rendu(tl, diff_lu)}</span></div>',
            f'<div class="plaque-ligne moyen"><span class="bloc">{rendu(tv, diff_vrai)}</span></div>')


TAILLES = {"Toutes les tailles": (0, 10 ** 6), "< 30 px": (0, 30), "30 à 60 px": (30, 60),
           "60 à 100 px": (60, 100), "≥ 100 px": (100, 10 ** 6)}


def page_erreurs():
    titre_page("Erreurs : pourquoi une plaque est-elle mal lue ?",
               "Chaque plaque ratée reçoit une seule cause : trop petite (< 30 px) → non détectée → mauvaise "
               "segmentation (nombre de caractères faux) → caractère mal lu. Filtrez, puis comparez le texte lu au "
               "texte attendu : les caractères différents sont en rouge.")
    c1, c2, c3 = st.columns([1.3, 1.3, 1])
    jeu = c1.radio("Jeu", ["hf", "maroc"], horizontal=True,
                   format_func=lambda j: "Hugging Face, test (latines)" if j == "hf" else "Maroc, validation")
    cause = c2.selectbox("Cause d'échec", ["Toutes les erreurs"] + CAUSES[1:] + ["correcte"])
    taille = c3.selectbox("Taille de la plaque", list(TAILLES))
    if jeu == "maroc":
        st.caption("Plaques marocaines : on utilise la validation (60 photos lisibles sur 63 annotées, 3 illisibles exclues), car les textes du test marocain "
                   "ne sont pas annotés. Ces photos ont servi au réglage des règles marocaines.")

    L = lignes_erreurs(jeu)
    a, b = TAILLES[taille]
    L = [l for l in L if a <= float(l["largeur_px"] or 0) < b]

    # --- Compteur par cause
    compte = Counter(l["cause"] for l in L)
    couleur_ok = BLEU if jeu == "hf" else VERT
    fig = go.Figure(go.Bar(y=CAUSES, x=[compte.get(c, 0) for c in CAUSES], orientation="h",
                           marker_color=[couleur_ok if c == "correcte" else ROUGE for c in CAUSES],
                           text=[f"{compte.get(c, 0)} ({pct(compte.get(c, 0) / max(1, len(L)), 0)})" for c in CAUSES],
                           textposition="outside", hovertemplate="%{y} : %{x}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(compte.values(), default=1) * 1.3], title="plaques")
    fig.update_layout(title=dict(text=f"{len(L)} plaques ({taille.lower()})", font=dict(size=14)))
    figure(fig, 260)

    choix = [l for l in L if (l["cause"] != "correcte" if cause == "Toutes les erreurs" else l["cause"] == cause)]
    if not choix:
        st.info("Aucune plaque pour ces filtres.")
        return
    par_page = 12
    n_pages = (len(choix) - 1) // par_page + 1
    c1, c2 = st.columns([1, 4])
    num = c1.number_input(f"Page (sur {n_pages})", 1, n_pages, 1)
    c2.markdown(f"<div class='etiquette' style='padding-top:34px'>{len(choix)} plaques, "
                f"{par_page} par page</div>", unsafe_allow_html=True)
    selection = choix[(num - 1) * par_page: num * par_page]
    cols = st.columns(4)
    for i, l in enumerate(selection):
        with cols[i % 4]:
            with st.container(border=True):
                im = plaque_rognee(jeu, l["cle"])
                if im is not None:
                    st.image(im, width="stretch")
                else:
                    st.caption("(image absente de cette installation)")
                lu_html, vrai_html = textes_compares(l, jeu)
                genre_badge = "erreur" if l["cause"] != "correcte" else ("latine" if jeu == "hf" else "maroc")
                html_bloc(f'<div style="margin:2px 0 8px 0">{badge(l["cause"], genre_badge)}</div>'
                          f'<div class="etiquette">Texte lu</div>{lu_html}'
                          f'<div class="etiquette" style="margin-top:6px">Texte attendu</div>{vrai_html}'
                          f'<div class="etiquette" style="margin-top:8px">{l["largeur_px"]} px de large · type lu : '
                          f'{l["type"] or "—"}</div>')


{"Démo": page_demo, "Résultats": page_resultats, "Erreurs": page_erreurs}[page]()

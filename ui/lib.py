"""Fonctions partagées par les pages Streamlit : appels à l'API, style, composants visuels."""
import html
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")        # appelée par le serveur Streamlit
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", API_URL).rstrip("/")           # lien affiché dans le navigateur

COLORS = {"tfidf": "#E8590C", "bert": "#7048E8", "ensemble": "#0C8599", "baseline": "#ADB5BD", "muted": "#ADB5BD",
          "ok": "#2F9E44", "ko": "#E03131"}
SHORT = {"tfidf": "TF-IDF + SVM", "bert": "BERT", "ensemble": "Ensemble", "baseline": "Baseline"}
MODEL_NAMES = ("tfidf", "bert", "ensemble")
API_PREFIX = "/v1"

# Couleurs de l'interface pour chaque thème (le thème se choisit dans le menu en haut à droite)
PALETTES = {
    "light": {"ink": "#16213E", "soft": "#5C6370", "faint": "#6C727F", "card": "#FFFFFF", "line": "#E3E0D6",
              "chip_bg": "#FFF4E6", "chip_fg": "#B33F00", "chip_line": "#FFD8A8",
              "bert_bg": "#F3F0FF", "bert_fg": "#5F3DC4", "bert_line": "#D0BFFF",
              "ens_bg": "#E3FAFC", "ens_fg": "#0B7285", "ens_line": "#99E9F2",
              "ok_bg": "#EBFBEE", "ok_fg": "#2B8A3E", "ok_line": "#B2F2BB",
              "ko_bg": "#FFF5F5", "ko_fg": "#C92A2A", "ko_line": "#FFC9C9", "callout": "#F8F7FF", "num": "#16213E"},
    "dark": {"ink": "#F1F3F5", "soft": "#ADB5BD", "faint": "#909296", "card": "#1E2130", "line": "#343A4D",
             "chip_bg": "#3B2414", "chip_fg": "#FFA94D", "chip_line": "#7A3E12",
             "bert_bg": "#2A2350", "bert_fg": "#B197FC", "bert_line": "#5F3DC4",
             "ens_bg": "#0B3038", "ens_fg": "#66D9E8", "ens_line": "#0B7285",
             "ok_bg": "#13301B", "ok_fg": "#69DB7C", "ok_line": "#2B8A3E",
             "ko_bg": "#3A1616", "ko_fg": "#FF8787", "ko_line": "#C92A2A", "callout": "#23203A", "num": "#E8590C"},
}


def theme_type() -> str:
    try:
        return st.context.theme.type or "light"
    except Exception:
        return "light"


def ink() -> str:
    """Couleur du texte des graphiques, lisible dans les deux thèmes."""
    return PALETTES[theme_type()]["soft"]
DOCKER_CMD = "./start_local.sh   (ou start_local.ps1 sous Windows)"

CSS = """
<style>
:root { __VARS__ }
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
html, body, .stApp, .stMarkdown, input, textarea, button p { font-family: 'Inter', sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 2.2rem; max-width: 1100px; }
h1, h2, h3 { letter-spacing: -0.02em; }
.hero h1 { font-size: 2.3rem; font-weight: 700; margin: 0 0 .2rem 0; color: var(--ink); }
.hero p { color: var(--soft); font-size: 1.05rem; margin: 0; }
.eyebrow { text-transform: uppercase; font-size: .72rem; letter-spacing: .12em; color: #E8590C; font-weight: 600; }
.status { display: inline-flex; align-items: center; gap: .4rem; font-size: .8rem; padding: .25rem .65rem;
          border-radius: 999px; background: var(--card); border: 1px solid var(--line); margin: 0 .3rem .3rem 0; color: var(--ink); }
.dot { width: .5rem; height: .5rem; border-radius: 50%; display: inline-block; }
.tags { display: flex; flex-wrap: wrap; gap: .5rem; margin: .4rem 0 .2rem 0; }
.tag { font-family: 'JetBrains Mono', monospace; font-size: 1rem; padding: .35rem .8rem; border-radius: .5rem;
       background: var(--chip_bg); color: var(--chip_fg); border: 1px solid var(--chip_line); }
.tag.bert { background: var(--bert_bg); color: var(--bert_fg); border-color: var(--bert_line); }
.tag.ensemble { background: var(--ens_bg); color: var(--ens_fg); border-color: var(--ens_line); }
.tag.ok { background: var(--ok_bg); color: var(--ok_fg); border-color: var(--ok_line); }
.tag.ko { background: var(--ko_bg); color: var(--ko_fg); border-color: var(--ko_line); }
.tag.missed { background: transparent; color: var(--faint); border: 1px dashed var(--faint); }
.tag small { font-family: 'Inter', sans-serif; font-size: .7rem; opacity: .75; margin-left: .35rem; }
.legend { font-size: .78rem; color: var(--faint); }
.qline { font-size: 1.05rem; line-height: 2; color: var(--ink); }
.qline mark { background: rgba(232, 89, 12, var(--a)); padding: .05rem .2rem; border-radius: .25rem; color: inherit; }
.kpi-label { font-size: .78rem; color: var(--faint); text-transform: uppercase; letter-spacing: .06em; }
.callout { border-left: 3px solid #7048E8; background: var(--callout); padding: .8rem 1rem; border-radius: 0 .5rem .5rem 0;
           font-size: .92rem; color: var(--ink); }
.callout code { font-size: .78rem; }
.step { display: flex; gap: .7rem; align-items: flex-start; }
.step b.num { background: var(--num); color: #fff; border-radius: 50%; min-width: 1.6rem; height: 1.6rem;
              display: inline-flex; align-items: center; justify-content: center; font-size: .8rem; }
.method { font-family: 'JetBrains Mono', monospace; font-size: .75rem; padding: .1rem .45rem; border-radius: .3rem;
          color: #fff; font-weight: 500; }
.method.get { background: #1C7ED6; } .method.post { background: #2B8A3E; }
.kpis { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .9rem .6rem; margin: .6rem 0 .8rem 0; }
.kpi .l { font-size: .74rem; color: var(--faint); }
.kpi .v { font-size: 1.45rem; font-weight: 600; color: var(--ink); line-height: 1.25; font-variant-numeric: tabular-nums; }
.kpi .d { font-size: .74rem; font-weight: 600; }
.kpi .d.up { color: var(--ok_fg); } .kpi .d.down { color: var(--ko_fg); } .kpi .d.flat { color: var(--faint); }
footer { visibility: hidden; }
/* Téléphone : marges et titres réduits, pastilles plus petites */
@media (max-width: 640px) {
  .block-container { padding: 1rem .8rem 3rem .8rem; }
  .hero h1 { font-size: 1.6rem; }
  .hero p { font-size: .95rem; }
  .tag { font-size: .88rem; padding: .3rem .6rem; }
  .qline { font-size: .95rem; }
}
</style>
"""


def inject_css():
    pal = PALETTES[theme_type()]
    st.markdown(CSS.replace("__VARS__", " ".join(f"--{k}: {v};" for k, v in pal.items())), unsafe_allow_html=True)


# ---------- API ----------

def _detail(r: requests.Response) -> str:
    try:
        return str(r.json().get("detail"))
    except ValueError:
        return r.text


def api_get(path: str, **params):
    r = requests.get(f"{API_URL}{API_PREFIX}{path}", params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def api_post(path: str, **kwargs):
    """Renvoie (données, None) ou (None, message d'erreur)."""
    try:
        r = requests.post(f"{API_URL}{API_PREFIX}{path}", timeout=300, **kwargs)
    except requests.RequestException as e:
        return None, f"L'API ne répond pas : {e}"
    if r.ok:
        return (r.json() if "json" in r.headers.get("content-type", "") else r.text), None
    return None, f"Erreur {r.status_code} : {_detail(r)}"


def admin_headers() -> dict:
    token = st.session_state.get("admin_token")
    return {"X-Admin-Token": token} if token else {}


def admin_get(path: str, **params):
    """Route d'administration (/v1/admin/...) : le jeton saisi à la connexion est envoyé dans l'en-tête."""
    r = requests.get(f"{API_URL}{API_PREFIX}/admin{path}", params=params, headers=admin_headers(), timeout=15)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def admin_static(path: str, _token: str | None):
    """Données d'admin qui ne changent pas (analyse d'erreurs, expériences). Le jeton n'entre pas dans la clé du cache."""
    r = requests.get(f"{API_URL}{API_PREFIX}/admin{path}", headers={"X-Admin-Token": _token} if _token else {},
                     timeout=15)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=20, show_spinner=False)
def get_status():
    try:
        return api_get("/models")
    except requests.RequestException:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_static(path: str, **params):
    return api_get(path, **params)


# ---------- composants ----------

def status_pills(status: dict):
    parts = []
    for name in MODEL_NAMES:
        s = status[name]
        if s["configured"] and not s["error"]:
            color, text = COLORS["ok"], "en ligne" if s["loaded"] else "chargement à la demande"
        else:
            color, text = COLORS["baseline"], "désactivé sur ce serveur"
        parts.append(f'<span class="status"><span class="dot" style="background:{color}"></span>'
                     f'<b>{SHORT[name]}</b>&nbsp;{text}</span>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def tag_chips(tags, model="tfidf", truth=None, scores=None):
    """Tags proposés sous forme de pastilles. Avec les vrais tags : vert si juste, rouge sinon, pointillé si manqué."""
    chips = []
    for t in tags:
        cls = {"bert": "tag bert", "ensemble": "tag ensemble"}.get(model, "tag")
        if truth is not None:
            cls = "tag ok" if t in truth else "tag ko"
        score = f"<small>{scores[t]:.2f}</small>" if scores and t in scores else ""
        chips.append(f'<span class="{cls}">{html.escape(t)}{score}</span>')
    if truth is not None:
        chips += [f'<span class="tag missed">{html.escape(t)}<small>manqué</small></span>'
                  for t in truth if t not in tags]
    st.markdown(f'<div class="tags">{"".join(chips)}</div>', unsafe_allow_html=True)


def highlighted_question(question: str, explanations: dict):
    """Surligne dans le titre les mots qui ont le plus pesé (intensité = contribution au score)."""
    weights = {}
    for terms in explanations.values():
        for t in terms:
            for w in t["term"].split():
                weights[w] = max(weights.get(w, 0), t["weight"])
    if not weights:
        st.markdown(f'<div class="qline">{html.escape(question)}</div>', unsafe_allow_html=True)
        return
    top = max(weights.values())
    out = []
    for word in question.split():
        key = word.lower().strip("?!,:;()'\"")
        if key in weights:
            alpha = 0.15 + 0.6 * weights[key] / top
            out.append(f'<mark style="--a:{alpha:.2f}">{html.escape(word)}</mark>')
        else:
            out.append(html.escape(word))
    st.markdown(f'<div class="qline">{" ".join(out)}</div>', unsafe_allow_html=True)


def kpi_grid(items: list[tuple]):
    """items : (libellé, valeur affichée, écart ou None, aide ou None). Grille compacte, lisible même étroite."""
    cells = []
    for label, value, delta, tip in items:
        d = ""
        if delta is not None:
            cls = "up" if delta > 0.0005 else "down" if delta < -0.0005 else "flat"
            arrow = {"up": "▲", "down": "▼", "flat": "="}[cls]
            d = f'<div class="d {cls}">{arrow} {delta:+.3f}</div>'
        title = f' title="{html.escape(tip)}"' if tip else ""
        cells.append(f'<div class="kpi"{title}><div class="l">{label}</div><div class="v">{value}</div>{d}</div>')
    st.markdown(f'<div class="kpis">{"".join(cells)}</div>', unsafe_allow_html=True)


def available(status: dict, name: str) -> bool:
    return bool(status[name]["configured"] and not status[name]["error"])


def bert_disabled_callout(name: str = "bert"):
    what = "BERT est désactivé" if name == "bert" else "L'ensemble (qui utilise BERT) est désactivé"
    st.markdown(
        f'<div class="callout"><b>{what} sur cette démo en ligne.</b> L\'hébergement gratuit offre 512 Mo de '
        "RAM ; l'application en utilise déjà environ 420 Mo et BERT demande 440 Mo de poids plus PyTorch. "
        "Les résultats sur le jeu de test sont dans la page <i>Modèles et métriques</i>. Pour le tester en local :"
        f"<br><code>{DOCKER_CMD}</code></div>", unsafe_allow_html=True)


def feedback_widget(prediction_id: int | None, key: str):
    """Pouce haut / bas sous une prédiction, envoyé à /v1/feedback."""
    if prediction_id is None:
        return
    sent = st.session_state.setdefault("feedback_sent", set())
    c1, c2 = st.columns([1, 4], vertical_alignment="center")
    with c1:
        choice = st.feedback("thumbs", key=f"fb_{key}_{prediction_id}")
    with c2:
        if choice is not None and prediction_id not in sent:
            _, err = api_post("/feedback", json={"prediction_id": prediction_id, "useful": bool(choice)})
            if not err:
                sent.add(prediction_id)
        st.markdown('<span class="legend">' + ("Merci, retour enregistré : il apparaît dans le dashboard."
                    if prediction_id in sent else "Ces tags vous sont-ils utiles ?") + "</span>",
                    unsafe_allow_html=True)

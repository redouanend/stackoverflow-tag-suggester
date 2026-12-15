"""Fonctions partagées par les pages Streamlit : appels à l'API, style, composants visuels."""
import html
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")        # appelée par le serveur Streamlit
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", API_URL).rstrip("/")           # lien affiché dans le navigateur

COLORS = {"tfidf": "#E8590C", "bert": "#6741D9", "baseline": "#ADB5BD", "muted": "#CED4DA",
          "ok": "#2B8A3E", "ko": "#C92A2A", "ink": "#16213E"}
SHORT = {"tfidf": "TF-IDF + SVM", "bert": "BERT", "baseline": "Baseline"}
DOCKER_CMD = "docker run -p 7860:7860 -e BERT_MODEL_ID=redouanend/bert-stackoverflow-tags tag-suggester"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
html, body, .stApp, .stMarkdown, input, textarea, button p { font-family: 'Inter', sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 2.2rem; max-width: 1100px; }
h1, h2, h3 { letter-spacing: -0.02em; }
.hero h1 { font-size: 2.3rem; font-weight: 700; margin: 0 0 .2rem 0; color: #16213E; }
.hero p { color: #5C6370; font-size: 1.05rem; margin: 0; }
.eyebrow { text-transform: uppercase; font-size: .72rem; letter-spacing: .12em; color: #E8590C; font-weight: 600; }
.status { display: inline-flex; align-items: center; gap: .4rem; font-size: .8rem; padding: .25rem .65rem;
          border-radius: 999px; background: #fff; border: 1px solid #E6E3DA; margin: 0 .3rem .3rem 0; color: #3A3F4B; }
.dot { width: .5rem; height: .5rem; border-radius: 50%; display: inline-block; }
.tags { display: flex; flex-wrap: wrap; gap: .5rem; margin: .4rem 0 .2rem 0; }
.tag { font-family: 'JetBrains Mono', monospace; font-size: 1rem; padding: .35rem .8rem; border-radius: .5rem;
       background: #FFF4E6; color: #B33F00; border: 1px solid #FFD8A8; }
.tag.bert { background: #F3F0FF; color: #5F3DC4; border-color: #D0BFFF; }
.tag.ok { background: #EBFBEE; color: #2B8A3E; border-color: #B2F2BB; }
.tag.ko { background: #FFF5F5; color: #C92A2A; border-color: #FFC9C9; }
.tag.missed { background: transparent; color: #868E96; border: 1px dashed #ADB5BD; }
.tag small { font-family: 'Inter', sans-serif; font-size: .7rem; opacity: .75; margin-left: .35rem; }
.legend { font-size: .78rem; color: #6C727F; }
.qline { font-size: 1.05rem; line-height: 2; color: #16213E; }
.qline mark { background: rgba(232, 89, 12, var(--a)); padding: .05rem .2rem; border-radius: .25rem; color: inherit; }
.kpi-label { font-size: .78rem; color: #6C727F; text-transform: uppercase; letter-spacing: .06em; }
.callout { border-left: 3px solid #6741D9; background: #F8F7FF; padding: .8rem 1rem; border-radius: 0 .5rem .5rem 0;
           font-size: .92rem; color: #3A3F4B; }
.callout code { font-size: .78rem; }
.step { display: flex; gap: .7rem; align-items: flex-start; }
.step b.num { background: #16213E; color: #fff; border-radius: 50%; min-width: 1.6rem; height: 1.6rem;
              display: inline-flex; align-items: center; justify-content: center; font-size: .8rem; }
.method { font-family: 'JetBrains Mono', monospace; font-size: .75rem; padding: .1rem .45rem; border-radius: .3rem;
          color: #fff; font-weight: 500; }
.method.get { background: #1C7ED6; } .method.post { background: #2B8A3E; }
footer { visibility: hidden; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ---------- API ----------

def _detail(r: requests.Response) -> str:
    try:
        return str(r.json().get("detail"))
    except ValueError:
        return r.text


def api_get(path: str, **params):
    r = requests.get(f"{API_URL}{path}", params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def api_post(path: str, **kwargs):
    """Renvoie (données, None) ou (None, message d'erreur)."""
    try:
        r = requests.post(f"{API_URL}{path}", timeout=300, **kwargs)
    except requests.RequestException as e:
        return None, f"L'API ne répond pas : {e}"
    if r.ok:
        return (r.json() if "json" in r.headers.get("content-type", "") else r.text), None
    return None, f"Erreur {r.status_code} : {_detail(r)}"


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
    for name in ("tfidf", "bert"):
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
        cls = "tag bert" if model == "bert" else "tag"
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


def bert_disabled_callout():
    st.markdown(
        '<div class="callout"><b>BERT est désactivé sur cette démo en ligne.</b> L\'hébergement gratuit offre 512 Mo de '
        "RAM ; l'application en utilise déjà environ 420 Mo et BERT demande 440 Mo de poids plus PyTorch. "
        "Ses résultats sur le jeu de test sont dans la page <i>Modèles et métriques</i>. Pour le tester en local :"
        f"<br><code>{DOCKER_CMD}</code></div>", unsafe_allow_html=True)

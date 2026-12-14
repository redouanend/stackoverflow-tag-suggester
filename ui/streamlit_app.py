"""Interface Streamlit : appelle l'API FastAPI (variable d'environnement API_URL).

Lancement : streamlit run ui/streamlit_app.py
"""
import io
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")         # appelée par le serveur Streamlit
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", API_URL).rstrip("/")            # lien affiché dans le navigateur
MODEL_LABELS = {"tfidf": "TF-IDF + LinearSVC (rapide)", "bert": "BERT fine-tuné"}
EXAMPLES = [
    "How to center a div horizontally with CSS?",
    "LINQ query to group by and sum in C#",
    "UITableView cell not refreshing after reloadData on iPhone",
    "How to read a CSV file into a list of dictionaries in Python",
]

st.set_page_config(page_title="Stack Overflow Tag Suggester", layout="centered")


@st.cache_data(ttl=30)
def get_status():
    try:
        return requests.get(f"{API_URL}/models", timeout=5).json()
    except requests.RequestException:
        return None


def show_error(r: requests.Response):
    try:
        detail = r.json().get("detail")
    except ValueError:
        detail = r.text
    st.error(f"Erreur {r.status_code} : {detail}")


st.title("Stack Overflow Tag Suggester")
st.caption("Proposez les tags d'une question Stack Overflow à partir de son titre.")

status = get_status()
if status is None:
    st.error(f"L'API ne répond pas ({API_URL}). Lancez-la avec : uvicorn app.api:app --port 8000")
    st.stop()

with st.sidebar:
    st.header("Réglages")
    available = [m for m in MODEL_LABELS if status[m]["configured"]]
    model = st.radio("Modèle", available, format_func=MODEL_LABELS.get)
    if not status["bert"]["configured"]:
        st.info("BERT n'est pas activé sur ce serveur : il demande plus de mémoire que l'hébergement gratuit. Il reste utilisable en local (voir le README).")
    elif status["bert"]["error"]:
        st.warning(status["bert"]["error"])
    elif model == "bert" and not status["bert"]["loaded"]:
        st.caption("Le premier appel à BERT télécharge le modèle (environ 440 Mo) : il peut prendre une minute.")
    k_max = st.slider("Nombre maximal de tags", 1, 5, 3)
    st.markdown(f"[Documentation de l'API]({PUBLIC_API_URL}/docs)")

tab_single, tab_batch = st.tabs(["Une question", "Fichier CSV"])

with tab_single:
    example = st.selectbox("Exemple (facultatif)", [""] + EXAMPLES, format_func=lambda x: x or "Aucun : je tape ma question")
    question = st.text_area("Titre de la question", value=example, height=90,
                            placeholder="Ex. : How to merge two dictionaries in Python?")
    if st.button("Suggérer des tags", type="primary", disabled=len(question.strip()) < 3):
        with st.spinner("Prédiction en cours..."):
            r = requests.post(f"{API_URL}/predict",
                              json={"question": question.strip(), "model": model, "k_max": k_max}, timeout=180)
        if r.ok:
            res = r.json()
            st.subheader("Tags proposés")
            st.markdown(" ".join(f"`{t}`" for t in res["tags"]))
            scores = pd.DataFrame({"tag": list(res["scores"]), "score": list(res["scores"].values())})
            label = "probabilité" if model == "bert" else "score de décision (marge du SVM)"
            st.caption(f"Les 5 meilleurs candidats ({label}) ; en bleu, les tags proposés :")
            chart = alt.Chart(scores).mark_bar().encode(
                x=alt.X("score:Q", title=None), y=alt.Y("tag:N", sort="-x", title=None),
                color=alt.condition(alt.FieldOneOfPredicate("tag", res["tags"]), alt.value("#1f77b4"), alt.value("#c7c7c7")),
            ).properties(height=180)
            st.altair_chart(chart, use_container_width=True)
        else:
            show_error(r)

with tab_batch:
    st.write("Envoyez un fichier **CSV** avec une colonne `title` (une question par ligne). "
             "Vous récupérez le même fichier avec une colonne `predicted_tags` (tags séparés par `;`).")
    sample = pd.DataFrame({"title": EXAMPLES})
    st.download_button("Télécharger un fichier d'exemple", sample.to_csv(index=False), "exemple_questions.csv", "text/csv")
    uploaded = st.file_uploader("Fichier CSV", type=["csv"])
    if uploaded is not None:
        try:
            preview = pd.read_csv(uploaded)
            st.caption(f"{len(preview)} lignes, colonnes : {', '.join(preview.columns)}")
        except Exception:
            st.error("Impossible de lire ce fichier comme un CSV.")
            preview = None
        if preview is not None and st.button("Prédire pour tout le fichier", type="primary"):
            with st.spinner(f"Prédiction de {len(preview)} questions..."):
                r = requests.post(f"{API_URL}/predict/batch", params={"model": model, "k_max": k_max},
                                  files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")}, timeout=600)
            if r.ok:
                result = pd.read_csv(io.StringIO(r.text), keep_default_na=False)
                st.dataframe(result, use_container_width=True)
                st.download_button("Télécharger les résultats", r.text, f"predictions_{model}.csv", "text/csv",
                                   type="primary")
            else:
                show_error(r)

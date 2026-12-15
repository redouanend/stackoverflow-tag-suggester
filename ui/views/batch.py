"""Page batch : un fichier CSV -> le même fichier avec les tags proposés (et une évaluation si les vrais tags sont fournis)."""
import io
import time

import altair as alt
import pandas as pd
import streamlit as st

from lib import COLORS, SHORT, api_post, bert_disabled_callout, get_static

status = st.session_state.status
bert_ok = status["bert"]["configured"] and not status["bert"]["error"]

st.markdown('<div class="hero"><div class="eyebrow">Traitement par lot</div><h1>Tagger tout un fichier</h1>'
            "<p>Envoyez un CSV avec une colonne <code>title</code> : vous récupérez le même fichier avec une colonne "
            "<code>predicted_tags</code>. Si le fichier a aussi une colonne <code>tags</code>, l'application "
            "mesure la qualité des prédictions.</p></div>", unsafe_allow_html=True)
st.write("")

steps = st.columns(3)
for col, (num, title, text) in zip(steps, [
    (1, "Préparer", "Une ligne par question, colonne <code>title</code> obligatoire (5 000 lignes, 5 Mo au maximum)."),
    (2, "Envoyer", "Choisissez le modèle et le nombre maximal de tags, puis lancez la prédiction."),
    (3, "Récupérer", "Lisez les résultats, filtrez-les et téléchargez le CSV complété."),
]):
    col.markdown(f'<div class="step"><b class="num">{num}</b><div><b>{title}</b><br>'
                 f'<span class="legend">{text}</span></div></div>', unsafe_allow_html=True)
st.write("")

examples = get_static("/examples", n=40)
sample = pd.DataFrame({"title": [e["title"] for e in examples], "tags": [";".join(e["tags"]) for e in examples]})

with st.container(border=True):
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        uploaded = st.file_uploader("Fichier CSV", type=["csv"])
    with c2:
        st.download_button("Fichier d'exemple (40 questions)", sample.to_csv(index=False),
                           "exemple_questions.csv", "text/csv", icon=":material/download:", use_container_width=True,
                           help="Questions du jeu de test, avec une colonne tags contenant les vrais tags")
        use_sample = st.button("Ou essayer directement avec l'exemple", icon=":material/play_arrow:",
                               use_container_width=True)
    if use_sample:
        st.session_state.batch_file = ("exemple_questions.csv", sample.to_csv(index=False).encode())
        st.session_state.batch_result = None
    elif uploaded is not None and st.session_state.get("last_upload") != uploaded.file_id:
        st.session_state.last_upload = uploaded.file_id  # nouveau fichier : on oublie l'ancien résultat
        st.session_state.batch_file = (uploaded.name, uploaded.getvalue())
        st.session_state.batch_result = None

    m1, m2 = st.columns(2)
    model = m1.segmented_control("Modèle", ["tfidf", "bert"], default="tfidf", format_func=SHORT.get, key="batch_model")
    model = model or "tfidf"
    k_max = m2.slider("Nombre maximal de tags", 1, 5, 3, key="batch_k")

if model == "bert" and not bert_ok:
    bert_disabled_callout()

file = st.session_state.get("batch_file")
if file is None:
    st.stop()

name, content = file
try:
    preview = pd.read_csv(io.BytesIO(content))
except Exception:
    st.error("Impossible de lire ce fichier comme un CSV.")
    st.stop()

has_title, has_truth = "title" in preview.columns, "tags" in preview.columns
st.markdown(f"**{name}** : {len(preview)} lignes, colonnes {', '.join(f'`{c}`' for c in preview.columns)}")
if not has_title:
    st.error("La colonne `title` est absente : l'API refusera ce fichier (erreur 400).")
    st.stop()
if has_truth:
    st.success("Colonne `tags` détectée : les prédictions seront comparées aux vrais tags.", icon=":material/fact_check:")

if st.button(f"Prédire les tags des {len(preview)} questions", type="primary", icon=":material/auto_awesome:",
             disabled=model == "bert" and not bert_ok):
    t0 = time.perf_counter()
    with st.spinner("Prédiction en cours..."):
        text, err = api_post("/predict/batch", params={"model": model, "k_max": k_max},
                             files={"file": (name, content, "text/csv")})
    if err:
        st.error(err)
        st.stop()
    st.session_state.batch_result = {"csv": text, "model": model, "seconds": time.perf_counter() - t0}

res = st.session_state.get("batch_result")
if not res:
    st.stop()

out = pd.read_csv(io.StringIO(res["csv"]), keep_default_na=False)
out["predicted_tags"] = out["predicted_tags"].apply(lambda s: [t for t in str(s).split(";") if t])
cols = ["title", "predicted_tags"]
k = st.columns(4)
k[0].metric("Questions", len(out), border=True)
k[1].metric("Tags par question", f"{out['predicted_tags'].str.len().mean():.2f}", border=True)
secs = res["seconds"]
k[2].metric("Temps total", f"{secs * 1000:.0f} ms" if secs < 1 else f"{secs:.1f} s", border=True)

if "tags" in out.columns:
    out["tags"] = out["tags"].apply(lambda s: [t for t in str(s).split(";") if t])
    tp = sum(len(set(p) & set(t)) for p, t in zip(out["predicted_tags"], out["tags"]))
    n_pred, n_true = out["predicted_tags"].str.len().sum(), out["tags"].str.len().sum()
    prec, rec = tp / max(n_pred, 1), tp / max(n_true, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    k[3].metric("F1 micro sur ce fichier", f"{f1:.3f}", border=True,
                help=f"Précision {prec:.3f}, rappel {rec:.3f}. Sur tout le jeu de test, le F1 micro vaut 0,594 "
                     "(TF-IDF) et 0,575 (BERT).")
    out["résultat"] = [("tout juste" if set(p) == set(t) else "partiel" if set(p) & set(t) else "raté")
                       for p, t in zip(out["predicted_tags"], out["tags"])]
    cols = ["title", "tags", "predicted_tags", "résultat"]

tab_table, tab_chart = st.tabs(["Résultats", "Tags les plus proposés"])
with tab_table:
    view = out
    if "résultat" in out.columns:
        keep = st.pills("Filtrer", ["tout juste", "partiel", "raté"], selection_mode="multi",
                        default=["tout juste", "partiel", "raté"])
        view = out[out["résultat"].isin(keep)]
    st.dataframe(view[cols], use_container_width=True, hide_index=True, column_config={
        "title": st.column_config.TextColumn("Question", width="large"),
        "tags": st.column_config.ListColumn("Vrais tags"),
        "predicted_tags": st.column_config.ListColumn(f"Tags proposés ({SHORT[res['model']]})"),
        "résultat": st.column_config.TextColumn("Résultat"),
    })
with tab_chart:
    counts = out["predicted_tags"].explode().value_counts().head(15).rename_axis("tag").reset_index(name="n")
    st.altair_chart(alt.Chart(counts).mark_bar(color=COLORS[res["model"]], cornerRadiusEnd=4).encode(
        x=alt.X("n:Q", title="nombre de questions"), y=alt.Y("tag:N", sort="-x", title=None),
        tooltip=["tag", "n"]).properties(height=380), use_container_width=True)

export = out.copy()
for c in ("predicted_tags", "tags"):
    if c in export.columns:
        export[c] = export[c].str.join(";")
st.download_button("Télécharger le CSV complété", export.to_csv(index=False), f"predictions_{res['model']}.csv",
                   "text/csv", type="primary", icon=":material/download:")

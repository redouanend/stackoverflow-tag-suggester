"""Page principale : une question -> tags proposés, scores, explication, comparaison des modèles."""
import random

import altair as alt
import pandas as pd
import streamlit as st

from lib import COLORS, SHORT, api_post, bert_disabled_callout, get_static, highlighted_question, status_pills, tag_chips

status = st.session_state.status
bert_ok = status["bert"]["configured"] and not status["bert"]["error"]
examples = get_static("/examples", n=40)
ss = st.session_state
ss.setdefault("q", "")
ss.setdefault("truth", None)
ss.setdefault("history", [])


def use_example(ex):
    ss.q, ss.truth, ss.result = ex["title"], ex["tags"], None


def on_pill():
    choice = ss.get("pill")
    if choice is not None:
        use_example(examples[choice])
    ss.pill = None


def random_example():
    use_example(random.choice(examples))


def on_edit():
    ss.truth, ss.result = None, None  # la question a changé : on ne connaît plus les vrais tags


# ---------- en-tête ----------
left, right = st.columns([3, 2], vertical_alignment="bottom")
with left:
    st.markdown('<div class="hero"><div class="eyebrow">Suggestion de tags</div>'
                "<h1>Quels tags pour votre question&nbsp;?</h1>"
                "<p>Collez le titre d'une question Stack Overflow : le modèle propose de 1 à 3 tags parmi les "
                "50 plus fréquents.</p></div>", unsafe_allow_html=True)
with right:
    status_pills(status)

st.write("")

# ---------- choix du modèle ----------
mode = st.segmented_control(
    "Modèle", ["tfidf", "bert", "compare"], default="tfidf", key="mode",
    format_func={"tfidf": "TF-IDF + SVM", "bert": "BERT fine-tuné", "compare": "Comparer les deux"}.get,
)
mode = mode or "tfidf"
captions = {
    "tfidf": "Approche data science classique : rapide (moins de 1 ms par question), légère (8 Mo), explicable mot par mot. "
             "F1 micro 0,594 sur le jeu de test.",
    "bert": "Approche deep learning : bert-base-uncased fine-tuné, comprend le contexte mais pèse 440 Mo. "
            "F1 micro 0,575 sur le jeu de test.",
    "compare": "La même question est envoyée aux deux modèles : vous voyez où ils sont d'accord et où ils divergent.",
}
st.caption(captions[mode])

if mode == "bert" and not bert_ok:
    bert_disabled_callout()

# ---------- saisie ----------
with st.container(border=True):
    st.text_area("Titre de la question", key="q", height=90, on_change=on_edit,
                 placeholder="Ex. : How to merge two dictionaries in Python?", label_visibility="collapsed")
    st.pills("Questions du jeu de test (le modèle ne les a jamais vues) :", range(4), key="pill", on_change=on_pill,
             format_func=lambda i: examples[i]["title"][:48] + ("..." if len(examples[i]["title"]) > 48 else ""))
    c1, c2, c3, c4 = st.columns([1.3, 1.3, 2.4, 2], vertical_alignment="center")
    with c1:
        st.button("Au hasard", icon=":material/casino:", help="Une question du jeu de test, avec ses vrais tags", on_click=random_example, use_container_width=True)
    with c2:
        with st.popover("Réglages", icon=":material/tune:", use_container_width=True):
            k_max = st.slider("Nombre maximal de tags", 1, 5, 3, key="k_max",
                              help="Le modèle propose toujours au moins 1 tag, puis tous ceux au-dessus du seuil, "
                                   "dans la limite de ce nombre.")
            explain = st.toggle("Expliquer les tags (TF-IDF)", value=True, key="explain")
    with c4:
        disabled = len(ss.q.strip()) < 3 or (mode == "bert" and not bert_ok)
        go = st.button("Suggérer les tags", type="primary", icon=":material/auto_awesome:", disabled=disabled,
                       use_container_width=True)
k_max, explain = ss.get("k_max", 3), ss.get("explain", True)

if go:
    question = ss.q.strip()
    with st.spinner("Prédiction en cours..."):
        if mode == "compare":
            data, err = api_post("/predict/compare", json={"question": question, "k_max": k_max})
        else:
            data, err = api_post("/predict", json={"question": question, "model": mode, "k_max": k_max,
                                                   "explain": explain})
    if err:
        st.error(err)
    else:
        ss.result = {"mode": mode, "data": data, "question": question}
        preds = data["results"].values() if mode == "compare" else [data]
        for p in preds:
            ss.history.append({"question": question, "model": SHORT[p["model"]], "tags": p["tags"]})


# ---------- résultats ----------
def score_chart(pred: dict):
    scores = pd.DataFrame({"tag": list(pred["scores"]), "score": list(pred["scores"].values())})
    scores["proposé"] = scores["tag"].isin(pred["tags"])
    color = COLORS[pred["model"]]
    base = alt.Chart(scores).encode(y=alt.Y("tag:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=13)))
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("score:Q", title="probabilité" if pred["model"] == "bert" else "score (marge du SVM)"),
        color=alt.condition("datum['proposé']", alt.value(color), alt.value(COLORS["muted"])),
        tooltip=["tag", alt.Tooltip("score:Q", format=".3f"), "proposé"],
    )
    rule = alt.Chart(pd.DataFrame({"x": [pred["threshold"]]})).mark_rule(strokeDash=[4, 3], color="#495057").encode(
        x="x:Q")
    label = alt.Chart(pd.DataFrame({"x": [pred["threshold"]], "t": [f"seuil {pred['threshold']:.2f}"]})).mark_text(
        align="left", dx=4, dy=-6, fontSize=11, color="#495057").encode(x="x:Q", text="t:N", y=alt.value(0))
    return (bars + rule + label).properties(height=200)


def prediction_block(pred: dict, truth, question: str, show_explain: bool):
    tag_chips(pred["tags"], pred["model"], truth)
    legend = f"{len(pred['tags'])} tag(s) proposé(s) en {pred['latency_ms']:.0f} ms"
    if truth is not None:
        found = len(set(pred["tags"]) & set(truth))
        legend += f" · {found} sur {len(truth)} vrai(s) tag(s) retrouvé(s) (vert : juste, rouge : en trop, pointillé : manqué)"
    st.markdown(f'<div class="legend">{legend}</div>', unsafe_allow_html=True)
    st.altair_chart(score_chart(pred), use_container_width=True)
    st.caption("Les 5 meilleurs candidats. Un tag est proposé s'il dépasse le seuil (ligne pointillée, choisi sur la "
               "validation pour maximiser le F1 micro) ; le meilleur est toujours proposé.")
    if show_explain and pred.get("explanations"):
        with st.expander("Pourquoi ces tags ?", expanded=True, icon=":material/lightbulb:"):
            highlighted_question(question, pred["explanations"])
            st.caption("Plus un mot est surligné, plus il a poussé le score. Contribution = poids TF-IDF du mot dans "
                       "ce titre multiplié par le coefficient du SVM pour le tag.")
            cols = st.columns(len(pred["explanations"]))
            for col, (tag, terms) in zip(cols, pred["explanations"].items()):
                with col:
                    st.markdown(f"**{tag}**")
                    for t in terms:
                        st.markdown(f"`{t['term']}` &nbsp; +{t['weight']:.2f}")


res = ss.get("result")
if res:
    st.write("")
    data, truth = res["data"], ss.truth
    if res["mode"] == "compare":
        common = set(data["common_tags"])
        cols = st.columns(2, gap="large")
        for col, name in zip(cols, ("tfidf", "bert")):
            with col, st.container(border=True):
                st.markdown(f"#### {SHORT[name]}")
                if name in data["results"]:
                    prediction_block(data["results"][name], truth, res["question"], show_explain=False)
                else:
                    bert_disabled_callout()
        if len(data["results"]) == 2:
            a, b = (set(data["results"][n]["tags"]) for n in ("tfidf", "bert"))
            msg = (f"Les deux modèles sont d'accord sur : {', '.join(sorted(common))}." if common
                   else "Les deux modèles ne proposent aucun tag en commun.")
            if a ^ b:
                msg += f" Ils divergent sur : {', '.join(sorted(a ^ b))}."
            st.info(msg, icon=":material/compare_arrows:")
    else:
        with st.container(border=True):
            st.markdown("#### Tags proposés")
            prediction_block(data, truth, res["question"], show_explain=explain)
elif not ss.q:
    st.write("")
    st.markdown('<div class="legend" style="text-align:center">Choisissez une question du jeu de test ou tapez la '
                "vôtre, puis cliquez sur <b>Suggérer les tags</b>.</div>", unsafe_allow_html=True)

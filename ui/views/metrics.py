"""Page métriques : comparaison des deux modèles sur le même jeu de test."""
import altair as alt
import pandas as pd
import streamlit as st

from lib import COLORS, SHORT, get_static, ink, kpi_grid

m = get_static("/metrics")
card_tfidf, card_bert = get_static("/models/tfidf"), get_static("/models/bert")
card_ens = get_static("/models/ensemble")
models = m["models"]
n_test = m["test_size"]

st.markdown('<div class="hero"><div class="eyebrow">Évaluation</div><h1>Modèles et métriques</h1>'
            f"<p>Les modèles sont évalués sur le même jeu de test : {n_test} questions jamais vues pendant "
            "l'entraînement ni pendant le choix du seuil (découpage 70/15/15, seed 42), 50 tags possibles.</p></div>",
            unsafe_allow_html=True)
st.write("")

# ---------- fiches des deux modèles ----------
LABELS = {"f1_micro": "F1 micro", "f1_macro": "F1 macro", "precision_micro": "Précision", "recall_micro": "Rappel",
          "jaccard_samples": "Jaccard", "recall_at_3": "Recall@3"}
shown = [("tfidf", card_tfidf), ("bert", card_bert)] + ([("ensemble", card_ens)] if card_ens.get("metrics") else [])
NAMES = [n for n, _ in shown]
cols = st.columns(len(shown), gap="medium" if len(shown) == 3 else "large")
for col, (name, card) in zip(cols, shown):
    mt, mo = card["metrics"], models["bert" if name == "tfidf" else "tfidf"]
    with col, st.container(border=True):
        st.markdown(f'<div class="eyebrow" style="color:{COLORS[name]}">{card["family"]}</div>', unsafe_allow_html=True)
        st.markdown(f"### {card['label']}")
        st.caption(card["description"])
        tt, size = mt.get("train_time_s"), mt["size_mb"]
        kpi_grid([(LABELS[k], f"{mt[k]:.3f}", mt[k] - mo[k], None) for k in ("f1_micro", "precision_micro", "recall_micro")]
                 + [("Entraînement", "—" if tt is None else f"{tt:.0f} s" if tt >= 10 else f"{tt:.1f} s", None, card["hardware"]),
                    ("Taille", f"{size:.0f} Mo" if size < 100 else f"{size / 1000:.2f} Go", None, None),
                    ("Seuil", f"{card['threshold']:.3f}", None, f"Sur le {card['score_kind']}")])
        with st.expander(f"Historique des versions (actuelle : v{card.get('version') or card['versions'][-1]['version']})",
                         icon=":material/history:"):
            for v in reversed(card.get("versions", [])):
                st.markdown(f"**v{v['version']}** {('· ' + v['date']) if v.get('date') else ''}  \n"
                            f"<span class='legend'>{v['change']}</span>", unsafe_allow_html=True)
        deployed = card["configured"] and not card["error"]
        st.markdown(f'<span class="status"><span class="dot" style="background:'
                    f'{COLORS["ok"] if deployed else COLORS["baseline"]}"></span>'
                    f'{"Déployé sur ce serveur" if deployed else "Non déployé sur ce serveur (mémoire)"}</span>',
                    unsafe_allow_html=True)
st.caption("Écarts sous chaque métrique : le TF-IDF est comparé à BERT, BERT et l'ensemble sont comparés au TF-IDF.")

# ---------- graphique comparatif ----------
st.subheader("Toutes les métriques côte à côte")
rows = [{"métrique": LABELS[k], "modèle": SHORT[n], "valeur": models[n][k]} for n in NAMES for k in LABELS]
ORDER = [SHORT[n] for n in NAMES] + ["Baseline"]
rows.append({"métrique": "F1 micro", "modèle": "Baseline", "valeur": models["baseline"]["f1_micro"]})
df = pd.DataFrame(rows)
base = alt.Chart(df).encode(
    y=alt.Y("modèle:N", title=None, sort=ORDER, axis=None),
    x=alt.X("valeur:Q", title=None, scale=alt.Scale(domain=[0, 0.8])),
)
bars = base.mark_bar(cornerRadiusEnd=3).encode(
    color=alt.Color("modèle:N", scale=alt.Scale(domain=ORDER, range=[COLORS[n] for n in NAMES] + [COLORS["baseline"]]),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=["modèle", "métrique", alt.Tooltip("valeur:Q", format=".3f")])
labels = base.mark_text(align="left", dx=4, fontSize=11, color=ink()).encode(text=alt.Text("valeur:Q", format=".3f"))
st.altair_chart((bars + labels).properties(height=alt.Step(16), width=560).facet(
    row=alt.Row("métrique:N", title=None, sort=list(LABELS.values()),
                header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight="bold", labelPadding=6))))

with st.expander("Comment lire ces métriques ?", icon=":material/help:"):
    st.markdown("""
- **F1 micro** (métrique principale) : on compte tous les couples (question, tag) ensemble, puis F1 = moyenne harmonique de la précision et du rappel. Les tags fréquents pèsent plus.
- **F1 macro** : F1 calculé tag par tag puis moyenné. Chaque tag compte autant, donc les tags rares pèsent autant que `c#`.
- **Précision** : parmi les tags proposés, la part qui est juste. **Rappel** : parmi les vrais tags, la part retrouvée.
- **Jaccard** : pour chaque question, taille de l'intersection divisée par celle de l'union (tags proposés et vrais tags), moyennée sur les questions.
- **Recall@3** : part des vrais tags présents dans les 3 meilleurs candidats, sans seuil. Utile si on affiche 3 suggestions à l'utilisateur.
- **Baseline** : proposer toujours les tags les plus fréquents. Elle montre ce qu'on gagne avec un vrai modèle.
""")

# ---------- complémentarité ----------
st.subheader("Les deux modèles se trompent-ils sur les mêmes questions ?")
comp = m["comparison"]
parts = pd.DataFrame([
    {"groupe": "Réussies par les deux", "n": comp["both_right"], "c": "#2B8A3E"},
    {"groupe": "Seulement TF-IDF", "n": comp["only_tfidf"], "c": COLORS["tfidf"]},
    {"groupe": "Seulement BERT", "n": comp["only_bert"], "c": COLORS["bert"]},
    {"groupe": "Ratées par les deux", "n": comp["both_wrong"], "c": "#CED4DA"},
])
total = parts["n"].sum()
parts["part"] = parts["n"] / total
parts["ordre"] = range(len(parts))
st.altair_chart(alt.Chart(parts).mark_bar(height=34).encode(
    x=alt.X("n:Q", stack="zero", axis=None), order="ordre:O",
    color=alt.Color("groupe:N", scale=alt.Scale(domain=list(parts["groupe"]), range=list(parts["c"])),
                    legend=alt.Legend(orient="bottom", title=None, columns=4)),
    tooltip=["groupe", "n", alt.Tooltip("part:Q", format=".0%")]).properties(height=90), use_container_width=True)
union = 1 - comp["both_wrong"] / total
c1, c2, c3 = st.columns(3)
c1.metric("Réussies par au moins un modèle", f"{union:.0%}", border=True)
c2.metric("Seulement TF-IDF", comp["only_tfidf"], border=True)
c3.metric("Seulement BERT", comp["only_bert"], border=True)
st.caption(f"{comp['description']}. {comp['only_tfidf'] + comp['only_bert']} questions ne sont réussies que par un "
           "seul modèle : ils ne voient pas les mêmes indices, ce qui ouvre la piste d'un ensemble TF-IDF + BERT.")

# ---------- réglage de l'ensemble ----------
if card_ens.get("val_grid"):
    st.subheader("Combiner les deux modèles : l'ensemble")
    grid = pd.DataFrame(card_ens["val_grid"])
    w = card_ens["weight_tfidf"]
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        line = alt.Chart(grid).mark_line(point=True, color=COLORS["ensemble"]).encode(
            x=alt.X("w:Q", title="poids du TF-IDF dans la moyenne (0 = BERT seul, 1 = TF-IDF seul)"),
            y=alt.Y("f1_val:Q", title="F1 micro de validation", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("w:Q", title="poids"), alt.Tooltip("f1_val:Q", format=".4f")])
        best = alt.Chart(grid[grid["w"] == w]).mark_point(size=220, shape="diamond", filled=True,
                                                          color=COLORS["tfidf"]).encode(x="w:Q", y="f1_val:Q")
        st.altair_chart((line + best).properties(height=260), use_container_width=True)
    with c2:
        alo = m["comparison"].get("at_least_one_correct", {})
        st.metric("Poids retenu pour le TF-IDF", f"{w:.2f}", border=True)
        if alo:
            st.metric("Au moins un bon tag (test)", f"{alo['ensemble']:.1%}",
                      f"{alo['ensemble'] - alo['tfidf']:+.1%} vs TF-IDF", border=True)
    st.caption("Les marges du SVM sont d'abord transformées en probabilités (calibration de Platt sur la validation), "
               "puis moyennées avec celles de BERT. Le poids et le seuil sont choisis sur la validation ; le test ne "
               "sert qu'à la mesure finale. Résultat : même F1 micro que le TF-IDF, mais F1 macro et Recall@3 "
               "meilleurs, car BERT aide sur les tags rares. L'ensemble demande BERT, donc il n'est actif qu'en local.")

# ---------- F1 par tag ----------
st.subheader("F1 par tag (TF-IDF)")
per_tag = pd.DataFrame([{"tag": t, **v} for t, v in card_tfidf["per_tag"].items()])
order = st.segmented_control("Trier par", ["F1", "nombre d'exemples"], default="F1", key="tag_sort") or "F1"
sort_col = "f1" if order == "F1" else "support"
per_tag = per_tag.sort_values(sort_col, ascending=False)
st.altair_chart(alt.Chart(per_tag).mark_bar(cornerRadiusEnd=3).encode(
    x=alt.X("tag:N", sort=list(per_tag["tag"]), title=None, axis=alt.Axis(labelAngle=-55, labelOverlap=False, labelFontSize=10)),
    y=alt.Y("f1:Q", title="F1 sur le test", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("support:Q", title="exemples dans le test", scale=alt.Scale(scheme="oranges")),
    tooltip=["tag", alt.Tooltip("f1:Q", format=".3f"), alt.Tooltip("support:Q", title="exemples")],
).properties(height=320), use_container_width=True)
best, worst = per_tag.nlargest(3, "f1"), per_tag[per_tag["support"] >= 5].nsmallest(3, "f1")
st.caption(f"Meilleurs tags : {', '.join(best['tag'])} (le nom du tag apparaît souvent dans le titre). "
           f"Plus difficiles : {', '.join(worst['tag'])} (tags génériques, rarement cités tels quels). "
           "Dans le notebook, 94 % des tags cités dans le titre sont retrouvés, contre 33 % des tags non cités.")

# ---------- choix du déploiement ----------
st.subheader("Pourquoi le TF-IDF est en ligne et pas BERT")
st.markdown(f"""
| | TF-IDF + SVM | BERT fine-tuné |
|---|---|---|
| F1 micro (test) | **{models['tfidf']['f1_micro']:.3f}** | {models['bert']['f1_micro']:.3f} |
| Taille du modèle | **{models['tfidf']['size_mb']:.0f} Mo** | {models['bert']['size_mb']:.0f} Mo (+ PyTorch) |
| Entraînement | **{models['tfidf']['train_time_s']:.0f} s sur CPU** | {models['bert']['train_time_s']:.0f} s sur GPU T4 |
| Explicable | **oui, mot par mot** | non directement |

Sur ces titres courts, les deux modèles ont le même niveau. L'hébergement gratuit (512 Mo de RAM) ne peut pas charger BERT :
on déploie donc le modèle le plus léger. BERT reste publié sur le
[Hub Hugging Face]({card_bert['hub_url']}) et s'active avec une seule variable d'environnement (`BERT_MODEL_ID`).
""")

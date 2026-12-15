"""Dashboard : usage en direct, dérive des tags, analyse d'erreurs, expériences MLflow, versions."""
import random
import time

import altair as alt
import pandas as pd
import streamlit as st

from lib import COLORS, SHORT, admin_get, admin_static, api_get, api_post, get_static, ink

if not st.session_state.get("admin_ok"):  # garde-fou si la page est ouverte sans passer par la connexion
    st.error("Page réservée à l'administrateur.")
    st.stop()

st.markdown('<div class="hero"><div class="eyebrow">Administration · suivi du modèle</div><h1>Dashboard</h1>'
            "<p>Ce que fait le modèle en production (chaque prédiction est journalisée par l'API), ce qu'il rate sur "
            "le jeu de test, et d'où vient la version déployée.</p></div>", unsafe_allow_html=True)
st.write("")

MODEL_SCALE = alt.Scale(domain=[SHORT[n] for n in ("tfidf", "bert", "ensemble")], range=[COLORS["tfidf"], COLORS["bert"], COLORS["ensemble"]])
tab_usage, tab_drift, tab_errors, tab_exp, tab_versions = st.tabs(
    ["Usage en direct", "Dérive des tags", "Analyse d'erreurs", "Expériences (MLflow)", "Versions"])


def demo_traffic(n: int = 25):
    """Envoie des questions du jeu de test à l'API, marquées 'demo' dans le journal."""
    examples = get_static("/examples", n=40)
    bar = st.progress(0.0, text="Envoi des questions...")
    for i, ex in enumerate(random.sample(examples, n)):
        data, _ = api_post("/predict", json={"question": ex["title"], "model": "tfidf", "k_max": random.choice([2, 3]),
                                             "source": "demo"})
        if data and random.random() < 0.6:  # quelques retours simulés, d'après les vrais tags
            api_post("/feedback", json={"prediction_id": data["prediction_id"],
                                        "useful": bool(set(data["tags"]) & set(ex["tags"]))})
        bar.progress((i + 1) / n, text=f"{i + 1} / {n} questions envoyées")
        time.sleep(0.05)
    bar.empty()


# ---------- usage ----------
with tab_usage:
    c1, c2, c3 = st.columns([2, 1.3, 1.3], vertical_alignment="bottom")
    hours = c1.segmented_control("Période", [1, 24, 24 * 7], default=24 * 7, key="dash_hours",
                                 format_func={1: "1 heure", 24: "24 heures", 24 * 7: "7 jours"}.get) or 24 * 7
    if c2.button("Générer du trafic de démo", icon=":material/bolt:", use_container_width=True,
                 help="Envoie 25 questions du jeu de test à l'API (marquées 'demo') avec quelques retours simulés."):
        demo_traffic()
    c3.button("Actualiser", icon=":material/refresh:", use_container_width=True)

    s = admin_get("/stats", hours=hours)
    if s["total"] == 0:
        st.info("Aucune prédiction sur cette période. Utilisez l'application ou cliquez sur « Générer du trafic de "
                "démo ».", icon=":material/info:")
    else:
        fb = s["feedback"]
        k = st.columns(4)
        k[0].metric("Prédictions", s["total"], border=True,
                    help=f"Dont {s['by_source'].get('demo', 0)} générées par le bouton de démo")
        lat = s["latency_ms"].get("tfidf") or next(iter(s["latency_ms"].values()))
        k[1].metric("Latence p50 / p95", f"{lat['p50']:.0f} / {lat['p95']:.0f} ms", border=True,
                    help="Temps de calcul du modèle par question (hors réseau). p95 : 95 % des requêtes sont plus rapides.")
        k[2].metric("Tags par question", s["tags_per_question"], border=True)
        k[3].metric("Satisfaction", f"{fb['useful'] / fb['total']:.0%}" if fb["total"] else "aucun retour", border=True,
                    help=f"{fb['useful']} retours positifs sur {fb['total']} (pouces sous les prédictions)")

        ts = pd.DataFrame(s["timeseries"]["points"])
        ts["ts"] = pd.to_datetime(ts["ts"])
        ts["modèle"] = ts["model"].map(SHORT)
        fmt = {"1min": "%d/%m %H:%M", "1h": "%d/%m %Hh", "1D": "%d/%m"}[s["timeseries"]["freq"]]
        ts["période"] = ts["ts"].dt.strftime(fmt)
        unit = {"1min": "minute", "1h": "heure", "1D": "jour"}[s["timeseries"]["freq"]]
        st.markdown(f"**Prédictions par {unit}**")
        st.altair_chart(alt.Chart(ts).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=26).encode(
            x=alt.X("période:O", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("n:Q", title="prédictions", stack="zero"),
            color=alt.Color("modèle:N", scale=MODEL_SCALE, legend=alt.Legend(orient="top", title=None)),
            tooltip=["période", "modèle", "n"]).properties(height=230),
            use_container_width=True)

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Répartition par route**")
            routes = pd.DataFrame({"route": list(s["by_route"]), "n": list(s["by_route"].values())})
            routes["route"] = "/v1/" + routes["route"].replace({"predict": "predict", "compare": "predict/compare",
                                                                 "batch": "predict/batch"})
            st.altair_chart(alt.Chart(routes).mark_arc(innerRadius=55).encode(
                theta="n:Q", color=alt.Color("route:N", legend=alt.Legend(orient="right", title=None),
                                             scale=alt.Scale(range=[COLORS["tfidf"], COLORS["ensemble"], COLORS["bert"], "#FAB005"])),
                tooltip=["route", "n"]).properties(height=200), use_container_width=True)
        with right:
            st.markdown("**Satisfaction par modèle**")
            if fb["by_model"]:
                sat = pd.DataFrame([{"modèle": SHORT[m], "taux": v["useful_rate"], "n": v["n"]}
                                    for m, v in fb["by_model"].items()])
                st.altair_chart(alt.Chart(sat).mark_bar(cornerRadiusEnd=4, height=26).encode(
                    y=alt.Y("modèle:N", title=None), x=alt.X("taux:Q", title="retours positifs",
                                                              axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("modèle:N", scale=MODEL_SCALE, legend=None),
                    tooltip=["modèle", alt.Tooltip("taux:Q", format=".0%"), "n"]).properties(height=200),
                    use_container_width=True)
            else:
                st.caption("Pas encore de retour : utilisez les pouces sous les prédictions.")

        st.markdown("**Dernières prédictions**")
        recent = pd.DataFrame(s["recent"])
        recent["tags"] = recent["tags"].str.split(";")
        recent["model"] = recent["model"].map(SHORT)
        recent["ts"] = pd.to_datetime(recent["ts"]).dt.strftime("%d/%m %H:%M:%S")
        st.dataframe(recent[["ts", "model", "question", "tags", "latency_ms"]], hide_index=True, use_container_width=True,
                     column_config={"ts": "date (UTC)", "model": "modèle", "question": st.column_config.TextColumn(
                         "question", width="large"), "tags": st.column_config.ListColumn("tags"),
                         "latency_ms": st.column_config.NumberColumn("latence", format="%.1f ms")})
    st.caption("Journal SQLite tenu par l'API. Sur l'offre gratuite de Render le disque n'est pas persistant : il repart "
               "de zéro après une mise en veille ou un redéploiement.")

# ---------- dérive ----------
with tab_drift:
    s = admin_get("/stats", hours=24 * 90)
    if s["total"] == 0:
        st.info("Il faut des prédictions pour mesurer la dérive : utilisez l'onglet « Usage en direct ».")
    else:
        d = pd.DataFrame(s["drift"]["tags"])
        d["écart"] = d["prod"] - d["train"]
        c1, c2 = st.columns([1, 2.4], gap="large")
        with c1:
            tvd = s["drift"]["tvd"]
            st.metric("Distance de variation totale", f"{tvd:.2f}", border=True,
                      help="Écart entre la répartition des tags proposés en production et celle de l'entraînement. "
                           "0 : identiques, 1 : complètement différentes.")
            level = "faible" if tvd < 0.2 else "modérée" if tvd < 0.4 else "forte"
            st.markdown(f"Dérive **{level}** sur {s['total']} prédictions.")
            st.caption("Une dérive forte veut dire que les utilisateurs posent des questions sur d'autres sujets que "
                       "les données d'entraînement : c'est le signal pour réentraîner le modèle. Avec peu de "
                       "prédictions, la mesure est bruitée.")
        with c2:
            top = d.reindex(d["écart"].abs().sort_values(ascending=False).index).head(14)
            st.altair_chart(alt.Chart(top).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("tag:N", sort=alt.EncodingSortField("écart", order="descending"), title=None),
                x=alt.X("écart:Q", title="part en production moins part à l'entraînement", axis=alt.Axis(format="+%")),
                color=alt.condition("datum['écart'] > 0", alt.value(COLORS["tfidf"]), alt.value(COLORS["bert"])),
                tooltip=["tag", alt.Tooltip("prod:Q", format=".1%", title="production"),
                         alt.Tooltip("train:Q", format=".1%", title="entraînement")]).properties(height=330),
                use_container_width=True)
        st.markdown("**Fréquence de chaque tag : entraînement contre production**")
        line = alt.Chart(pd.DataFrame({"x": [0, d[["prod", "train"]].max().max()]})).mark_line(
            strokeDash=[4, 4], color=ink()).encode(x="x:Q", y="x:Q")
        pts = alt.Chart(d).mark_circle(size=70, color=COLORS["tfidf"], opacity=.75).encode(
            x=alt.X("train:Q", title="part des questions d'entraînement", axis=alt.Axis(format="%")),
            y=alt.Y("prod:Q", title="part des prédictions", axis=alt.Axis(format="%")),
            tooltip=["tag", alt.Tooltip("train:Q", format=".1%"), alt.Tooltip("prod:Q", format=".1%")])
        labels = pts.mark_text(align="left", dx=6, fontSize=10, color=ink()).encode(text="tag:N").transform_filter(
            "abs(datum.prod - datum.train) > 0.03")
        st.altair_chart((line + pts + labels).properties(height=360), use_container_width=True)
        st.caption("Sur la diagonale, un tag est proposé aussi souvent qu'il apparaît à l'entraînement.")

# ---------- erreurs ----------
with tab_errors:
    a = admin_static("/analysis/errors", st.session_state.get("admin_token"))
    st.caption(f"Modèle TF-IDF sur les {a['n']} questions du jeu de test.")
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        out = pd.DataFrame({"résultat": list(a["outcomes"]), "n": list(a["outcomes"].values())})
        out["part"] = out["n"] / out["n"].sum()
        st.markdown("**Résultat par question**")
        st.altair_chart(alt.Chart(out).mark_arc(innerRadius=60).encode(
            theta="n:Q", color=alt.Color("résultat:N", scale=alt.Scale(
                domain=["tout juste", "partiel", "raté"], range=[COLORS["ok"], "#FAB005", COLORS["ko"]]),
                legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["résultat", "n", alt.Tooltip("part:Q", format=".0%")]).properties(height=250),
            use_container_width=True)
    with c2:
        st.markdown("**Confusions : vrai tag manqué et tag proposé à sa place**")
        conf = pd.DataFrame(a["confusions"])
        heat = alt.Chart(conf).encode(
            x=alt.X("predicted:N", title="proposé à tort", axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("true:N", title="vrai tag manqué", axis=alt.Axis(labelOverlap=False)))
        st.altair_chart((heat.mark_rect(cornerRadius=3).encode(
            color=alt.Color("n:Q", scale=alt.Scale(scheme="oranges"), title="questions"),
            tooltip=["true", "predicted", "n"]) + heat.mark_text(fontSize=11).encode(
            text="n:Q", color=alt.condition("datum.n > 4", alt.value("white"), alt.value("#16213E")))
        ).properties(height=max(240, 26 * conf["true"].nunique())), use_container_width=True)
        if not conf.empty:
            c = conf.iloc[0]
            st.caption(f"Confusion la plus fréquente : {c['n']} questions étiquetées {c['true']} où le modèle a proposé "
                       f"{c['predicted']} à la place. Survolez une case pour le détail.")

    st.markdown("**Zoom sur un tag**")
    tags = get_static("/tags")
    tag = st.selectbox("Tag", tags, index=tags.index("python") if "python" in tags else 0, label_visibility="collapsed")
    detail = admin_get("/analysis/errors", tag=tag)["tag"]
    k = st.columns(3)
    k[0].metric("Précision", f"{detail['precision']:.2f}", border=True, help="Quand le modèle propose ce tag, a-t-il raison ?")
    k[1].metric("Rappel", f"{detail['recall']:.2f}", border=True, help="Quand la question porte ce tag, le retrouve-t-il ?")
    k[2].metric("Bien retrouvé", detail["true_positives"], border=True)
    e1, e2 = st.columns(2, gap="large")
    for col, key, title in [(e1, "missed_examples", "Manqué (le tag était attendu)"),
                            (e2, "false_alarm_examples", "Proposé à tort")]:
        with col:
            st.markdown(f"*{title}*")
            ex = pd.DataFrame(detail[key])
            if not ex.empty:
                ex = ex[["title", "pred"] if key == "missed_examples" else ["title", "true"]]
            if ex.empty:
                st.caption("Aucun cas.")
            else:
                st.dataframe(ex.rename(columns={"title": "question", "true": "vrais tags", "pred": "proposés"}),
                             hide_index=True, use_container_width=True,
                             column_config={"question": st.column_config.TextColumn(width="medium"),
                                            "vrais tags": st.column_config.ListColumn(),
                                            "proposés": st.column_config.ListColumn()})

# ---------- expériences ----------
with tab_exp:
    e = admin_static("/experiments", st.session_state.get("admin_token"))
    runs = pd.DataFrame([{"configuration": r["name"], "run": r["run_id"], "déployé": r["deployed"], **r["metrics"]}
                         for r in e["runs"]]).sort_values("f1_micro_val", ascending=False)
    st.markdown(f"{len(runs)} configurations enregistrées dans MLflow (expérience `{e['experiment']}`, données "
                f"`{e['data_sha256']}`, commit `{e['git_commit']}`). Sélection : **{e['selection']}**, jamais le test.")
    long = runs.melt(id_vars=["configuration", "déployé"], value_vars=["f1_micro_val", "f1_micro_test"],
                     var_name="jeu", value_name="F1 micro")
    long["jeu"] = long["jeu"].map({"f1_micro_val": "validation", "f1_micro_test": "test"})
    order = list(runs["configuration"])
    base = alt.Chart(long).encode(y=alt.Y("configuration:N", sort=order, title=None, axis=alt.Axis(labelLimit=330)))
    rule = alt.Chart(runs).mark_rule(color=ink(), opacity=.4).encode(
        y=alt.Y("configuration:N", sort=order), x=alt.X("f1_micro_val:Q", scale=alt.Scale(domain=[0.44, 0.62])),
        x2="f1_micro_test:Q")
    dots = base.mark_circle(size=110, opacity=1).encode(
        x=alt.X("F1 micro:Q", scale=alt.Scale(domain=[0.44, 0.62]), title="F1 micro"),
        color=alt.Color("jeu:N", scale=alt.Scale(domain=["validation", "test"], range=[COLORS["tfidf"], COLORS["bert"]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["configuration", "jeu", alt.Tooltip("F1 micro:Q", format=".3f")])
    star = alt.Chart(runs[runs["déployé"]]).mark_text(text="déployé", align="left", dx=10, fontSize=11,
                                                      fontWeight="bold", color=COLORS["ok"]).encode(
        y=alt.Y("configuration:N", sort=order), x=alt.X("f1_micro_test:Q"))
    st.altair_chart((rule + dots + star).properties(height=330), use_container_width=True)
    st.dataframe(runs, hide_index=True, use_container_width=True, column_config={
        "déployé": st.column_config.CheckboxColumn("déployé"),
        "f1_micro_val": st.column_config.ProgressColumn("F1 val", format="%.3f", min_value=0, max_value=1),
        "f1_micro_test": st.column_config.NumberColumn("F1 test", format="%.3f"),
        "f1_macro_test": st.column_config.NumberColumn("F1 macro test", format="%.3f"),
        "train_time_s": st.column_config.NumberColumn("entraînement", format="%.1f s")})
    st.code("pip install mlflow\npython training/experiments.py\nmlflow ui --backend-store-uri sqlite:///mlflow.db",
            language="bash")
    st.caption("Ces commandes rejouent les expériences et ouvrent l'interface MLflow (http://localhost:5000) pour "
               "comparer les runs, leurs paramètres et leurs artefacts.")

# ---------- versions ----------
with tab_versions:
    v = api_get("/version")
    t = v["models"]["tfidf"] or {}
    st.markdown(f"**API** v{v['api_version']} · toutes les routes sous `/v1` · en-tête `X-API-Version` sur chaque réponse")
    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.markdown(f"#### TF-IDF + SVM  v{t.get('model_version', '?')}")
        st.markdown(f"""
| Propriété | Valeur |
|---|---|
| Entraîné le | {t.get('trained_at', '?')[:16].replace('T', ' ')} UTC |
| Empreinte des données | `{t.get('data_sha256', '?')}` |
| Commit du code | `{t.get('git_commit', '?')}` |
| scikit-learn / Python | {t.get('sklearn', '?')} / {t.get('python', '?')} |
""")
        st.markdown("Hyperparamètres : " + ", ".join(f"`{k}={v}`" for k, v in t.get("params", {}).items()))
    with c2, st.container(border=True):
        b = v["models"]["bert"]
        st.markdown(f"#### BERT fine-tuné  v{b['model_version']}")
        st.markdown(f"""
| Propriété | Valeur |
|---|---|
| Dépôt du Hub | `{b['hub_repo'] or 'non configuré sur ce serveur'}` |
| Révision | `{b['revision']}` |
| Chargé | {b['loaded_version'] or 'non'} |
""")
        st.caption("Pour un déploiement reproductible, on épingle la révision du Hub avec la variable BERT_REVISION "
                   "(un hash de commit) : un nouvel envoi sur le Hub ne change pas le modèle servi.")
    st.caption("Le modèle TF-IDF est réentraîné à chaque build Docker : sa version, l'empreinte des données et le commit "
               "permettent de savoir exactement ce qui tourne. L'historique des versions est dans la page Modèles et "
               "métriques et dans le CHANGELOG.")

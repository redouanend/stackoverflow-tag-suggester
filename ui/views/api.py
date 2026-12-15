"""Page API : architecture, routes et essai en direct."""
import json

import requests
import streamlit as st

from lib import API_URL, PUBLIC_API_URL

st.markdown('<div class="hero"><div class="eyebrow">Sous le capot</div><h1>L\'API</h1>'
            "<p>L'interface ne fait aucun calcul : elle appelle une API FastAPI, que n'importe quel programme peut "
            "aussi utiliser. Les deux tournent dans le même conteneur Docker, derrière nginx.</p></div>",
            unsafe_allow_html=True)
st.write("")

left, right = st.columns([1, 1], gap="large")
with left:
    st.markdown("**Architecture du déploiement**")
    st.graphviz_chart("""
digraph {
  rankdir=TB; nodesep=0.35; ranksep=0.35; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#DEE2E6", fillcolor="white"];
  edge [color="#868E96", fontname="Helvetica", fontsize=9];
  user [label="Navigateur\\nou script", fillcolor="#F1F3F5"];
  subgraph cluster_docker { label="Conteneur Docker (Render)"; fontname="Helvetica"; fontsize=10; color="#ADB5BD"; style="rounded,dashed";
    nginx [label="nginx\\nport public", fillcolor="#E7F5FF"];
    ui [label="Streamlit\\n:8501", fillcolor="#FFF4E6"];
    api [label="FastAPI\\n:8000", fillcolor="#EBFBEE"];
    tfidf [label="TF-IDF + SVM\\n(joblib, 8 Mo)"];
  }
  hub [label="Hugging Face Hub\\nBERT (440 Mo)", fillcolor="#F3F0FF"];
    db [label="SQLite\\njournal + retours", shape=cylinder, fillcolor="#FFF9DB"];
  user -> nginx; nginx -> ui [label="/"]; nginx -> api [label="/api"]; ui -> api [label="HTTP /v1"];
  api -> tfidf; api -> db; api -> hub [style=dashed, label="si BERT_MODEL_ID"];
}
""", use_container_width=True)
with right:
    st.markdown("**Les routes**")
    routes = [
        ("get", "/health", "Le service est-il vivant ? (Render)"),
        ("get", "/version", "Version de l'API et provenance des modèles"),
        ("get", "/models", "Modèles disponibles, état, version, métriques"),
        ("get", "/models/{name}", "Fiche d'un modèle, historique, F1 par tag"),
        ("get", "/metrics", "Comparaison des modèles sur le test"),
        ("get", "/tags", "Les 50 tags possibles"),
        ("get", "/examples", "Questions du test et vrais tags"),
        ("post", "/predict", "Une question : tags, scores, explication"),
        ("post", "/predict/compare", "La même question à tous les modèles"),
        ("post", "/predict/batch", "Un CSV, le même CSV avec les tags"),
        ("post", "/feedback", "Retour utilisateur sur une prédiction"),
        ("get", "/admin/stats", "Usage, latence, dérive, questions posées"),
        ("get", "/admin/analysis/errors", "Analyse d'erreurs sur le test"),
        ("get", "/admin/experiments", "Runs MLflow et configuration retenue"),
    ]
    st.markdown("".join(f'<div style="margin-bottom:.35rem"><span class="method {m}">{m.upper()}</span> '
                        f'<code>/v1{p}</code>{' <span class="method" style="background:#868E96">admin</span>' if p.startswith("/admin") else ""} <span class="legend">{d}</span></div>'
                        for m, p, d in routes),
                unsafe_allow_html=True)
    st.markdown("**Versioning** : préfixe `/v1`, en-tête `X-API-Version` sur chaque réponse, version du modèle "
                "dans chaque prédiction. Les anciennes routes sans préfixe répondent encore (compatibilité).")
    st.markdown("**Admin** : les routes `/v1/admin/...` exigent l'en-tête `X-Admin-Token` (401 s'il manque, 403 "
                "s'il est faux). Le journal contient les questions des utilisateurs.")
    st.markdown("**Codes d'erreur** : `422` entrée invalide (validation Pydantic), `400` CSV illisible ou sans "
                "colonne `title`, `401` / `403` jeton admin manquant ou faux, `413` fichier trop gros, `503` modèle indisponible.")

st.divider()
st.subheader("Essayer en direct")
TRY = {
    "POST /predict": ("post", "/predict", {"question": "How to read a CSV file into a list of dictionaries in Python",
                                           "model": "tfidf", "k_max": 3, "explain": True}),
    "POST /predict/compare": ("post", "/predict/compare", {"question": "LINQ query to group by and sum in C#", "k_max": 3}),
    "POST /predict (erreur 422)": ("post", "/predict", {"question": "", "model": "gpt"}),
    "GET /version": ("get", "/version", None),
    "GET /admin/stats sans jeton": ("get", "/admin/stats", None),
    "GET /metrics": ("get", "/metrics", None),
}
choice = st.segmented_control("Requête", list(TRY), default="POST /predict", key="try") or "POST /predict"
method, path, body = TRY[choice]
c1, c2 = st.columns(2, gap="large")
with c1:
    edited = None
    if body is not None:
        edited = st.text_area("Corps de la requête (JSON, modifiable)", json.dumps(body, indent=2, ensure_ascii=False),
                              height=170, key=f"body_{choice}")
    public = PUBLIC_API_URL if PUBLIC_API_URL.startswith("http") else f"https://<votre-domaine>{PUBLIC_API_URL}"
    curl = f"curl -i -X {method.upper()} {public}/v1{path}"
    if edited:
        curl += f" \\\n  -H 'Content-Type: application/json' \\\n  -d '{json.dumps(json.loads(edited), ensure_ascii=False)}'" \
            if edited.strip().startswith("{") else ""
    st.markdown("Équivalent en ligne de commande :")
    st.code(curl, language="bash")
    send = st.button("Envoyer la requête", type="primary", icon=":material/send:")
with c2:
    if send:
        try:
            payload = json.loads(edited) if edited else None
        except json.JSONDecodeError as e:
            st.error(f"JSON invalide : {e}")
            st.stop()
        r = requests.request(method, f"{API_URL}/v1{path}", json=payload, timeout=120)
        ok = r.status_code < 400
        st.markdown(f'<span class="method {"post" if ok else ""}" style="background:{"#2B8A3E" if ok else "#C92A2A"}">'
                    f"{r.status_code}</span> &nbsp; <span class='legend'>{r.elapsed.total_seconds() * 1000:.0f} ms · "
                    f"X-API-Version: {r.headers.get('X-API-Version')}</span>",
                    unsafe_allow_html=True)
        st.json(r.json(), expanded=2)
    else:
        st.markdown('<div class="legend" style="margin-top:2rem">La réponse de l\'API s\'affichera ici.</div>',
                    unsafe_allow_html=True)

st.link_button("Ouvrir la documentation Swagger générée par FastAPI", f"{PUBLIC_API_URL}/docs", icon=":material/open_in_new:")

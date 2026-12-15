"""Interface Streamlit : appelle l'API FastAPI (variable d'environnement API_URL).

Lancement : streamlit run ui/streamlit_app.py
Quatre pages : suggérer des tags, traiter un fichier CSV, comparer les modèles, découvrir l'API.
"""
import streamlit as st

from lib import API_URL, PUBLIC_API_URL, get_status, inject_css

st.set_page_config(page_title="Tag Suggester | Stack Overflow", page_icon=":material/sell:", layout="wide")
inject_css()

st.session_state.status = get_status()  # état des modèles, mis en cache 20 s, lu par les pages
if st.session_state.status is None:
    st.error(f"L'API ne répond pas ({API_URL}). Lancez-la avec : `uvicorn app.api:app --port 8000`")
    if st.button("Réessayer"):
        get_status.clear()
        st.session_state.status = None
        st.rerun()
    st.stop()

# Deux espaces : les pages utilisateur sont publiques, le dashboard n'apparaît qu'après connexion admin
# (il affiche les questions posées par les utilisateurs). L'API vérifie le jeton de son côté.
user_pages = [
    st.Page("views/suggest.py", title="Suggérer des tags", icon=":material/sell:", default=True),
    st.Page("views/batch.py", title="Fichier CSV", icon=":material/table_view:", url_path="fichier-csv"),
    st.Page("views/metrics.py", title="Modèles et métriques", icon=":material/monitoring:", url_path="metriques"),
    st.Page("views/api.py", title="API", icon=":material/api:", url_path="guide-api"),
]
if st.session_state.get("admin_ok"):
    admin_pages = [st.Page("views/dashboard.py", title="Dashboard", icon=":material/dashboard:", url_path="dashboard")]
else:
    admin_pages = [st.Page("views/admin_login.py", title="Connexion admin", icon=":material/lock:", url_path="admin")]
pages = {"Application": user_pages, "Administration": admin_pages}
nav = st.navigation(pages)
if st.session_state.pop("goto_dashboard", False):
    st.switch_page(admin_pages[0])

with st.sidebar:
    st.markdown('<div class="eyebrow">Projet NLP, EPF</div>', unsafe_allow_html=True)
    st.markdown("**Suggestion de tags Stack Overflow**")
    st.caption("Deux approches comparées sur les mêmes 50 tags, TF-IDF + LinearSVC et BERT fine-tuné, plus leur ensemble.")
    history = st.session_state.get("history", [])
    if history:
        st.divider()
        st.markdown("**Historique de la session**")
        for h in reversed(history[-6:]):
            st.markdown(f"<div style='font-size:.82rem;margin-bottom:.45rem'>{h['question'][:60]}"
                        f"<br><span class='legend'>{h['model']} : {', '.join(h['tags'])}</span></div>",
                        unsafe_allow_html=True)
    st.divider()
    if st.session_state.get("admin_ok"):
        st.markdown('<span class="status"><span class="dot" style="background:#2F9E44"></span>'
                    "<b>Admin</b>&nbsp;connecté</span>", unsafe_allow_html=True)
        if st.button("Se déconnecter", icon=":material/logout:", use_container_width=True):
            for k in ("admin_ok", "admin_token"):
                st.session_state.pop(k, None)
            st.rerun()
    st.link_button("Documentation interactive de l'API", f"{PUBLIC_API_URL}/docs", icon=":material/open_in_new:",
                   use_container_width=True)
    st.link_button("Code source (GitHub)", "https://github.com/redouanend/stackoverflow-tag-suggester",
                   icon=":material/code:", use_container_width=True)

nav.run()

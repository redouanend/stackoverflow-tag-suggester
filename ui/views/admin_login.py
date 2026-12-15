"""Connexion à l'espace admin : le jeton est vérifié par l'API (route /v1/admin/check)."""
import requests
import streamlit as st

from lib import API_PREFIX, API_URL, api_get

st.markdown('<div class="hero"><div class="eyebrow">Administration</div><h1>Espace admin</h1>'
            "<p>Le dashboard affiche l'usage du service, dont les questions posées par les utilisateurs : il est "
            "réservé à l'administrateur.</p></div>", unsafe_allow_html=True)
st.write("")

mode = api_get("/admin-mode")["mode"]


def enter(token: str | None):
    st.session_state.admin_token = token
    st.session_state.admin_ok = True
    st.session_state.goto_dashboard = True
    st.rerun()


_, col, _ = st.columns([1, 2, 1])
with col, st.container(border=True):
    if mode == "disabled":
        st.warning("L'espace admin est désactivé sur ce serveur : la variable d'environnement ADMIN_TOKEN n'est pas "
                   "définie.", icon=":material/block:")
    elif mode == "open":
        st.info("Mode développement : aucun jeton n'est configuré (ADMIN_TOKEN vide), l'accès admin est libre en local. "
                "En ligne, un jeton est obligatoire.", icon=":material/code:")
        if st.button("Entrer dans l'espace admin", type="primary", use_container_width=True):
            enter(None)
    else:
        with st.form("login"):
            token = st.text_input("Jeton d'administration", type="password",
                                  help="Valeur de la variable ADMIN_TOKEN du serveur")
            ok = st.form_submit_button("Se connecter", type="primary", icon=":material/login:",
                                       use_container_width=True)
        if ok:
            r = requests.get(f"{API_URL}{API_PREFIX}/admin/check", headers={"X-Admin-Token": token}, timeout=10)
            if r.status_code == 200:
                enter(token)
            else:
                st.error("Jeton refusé." if r.status_code in (401, 403) else f"Erreur {r.status_code}.")
    st.caption("Le jeton n'est vérifié que par l'API (comparaison en temps constant) ; l'interface le garde dans la "
               "session du navigateur et l'envoie dans l'en-tête X-Admin-Token.")

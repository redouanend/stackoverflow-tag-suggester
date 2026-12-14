#!/bin/bash
# Lance l'API, l'interface et le reverse proxy dans le même conteneur.
# Si l'un des trois s'arrête, le conteneur s'arrête aussi (et l'hébergeur le redémarre).
set -e
cd "$(dirname "$0")"

# Render impose le port via la variable PORT ; 7860 par défaut (Docker en local, Hugging Face)
sed "s/listen 7860;/listen ${PORT:-7860};/" deploy/nginx.conf > /tmp/nginx.conf

uvicorn app.api:app --host 127.0.0.1 --port 8000 --root-path /api &
streamlit run ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 &
nginx -c /tmp/nginx.conf -g "daemon off;" &

wait -n
exit $?

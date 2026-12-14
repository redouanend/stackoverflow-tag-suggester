#!/bin/bash
# Lance l'API, l'interface et le reverse proxy dans le même conteneur.
# Si l'un des trois s'arrête, le conteneur s'arrête aussi (et Hugging Face le redémarre).
set -e
cd "$(dirname "$0")"

uvicorn app.api:app --host 127.0.0.1 --port 8000 --root-path /api &
streamlit run ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 &
nginx -c "$(pwd)/deploy/nginx.conf" -g "daemon off;" &

wait -n
exit $?

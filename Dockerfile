FROM python:3.12-slim

# nginx sert de reverse proxy : un seul port (7860) pour l'interface et l'API
RUN apt-get update && apt-get install -y --no-install-recommends nginx \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/lib/nginx /var/log/nginx && chown -R 1000:1000 /var/lib/nginx /var/log/nginx

# Hugging Face Spaces lance le conteneur avec l'utilisateur 1000
RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/data /home/user/.cache/huggingface && chown -R user:user /home/user/data /home/user/.cache
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    API_URL=http://127.0.0.1:8000 \
    PUBLIC_API_URL=/api

WORKDIR /home/user/app

# torch en version CPU (environ 200 Mo au lieu de plusieurs Go avec CUDA)
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
# Le dossier de travail est créé par root : on le donne à l'utilisateur pour qu'il puisse y écrire models/
RUN chown user:user /home/user/app
USER user

# Commit du code, enregistré dans les métadonnées du modèle (Render fournit RENDER_GIT_COMMIT au build)
ARG GIT_COMMIT=unknown
ARG RENDER_GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT} RENDER_GIT_COMMIT=${RENDER_GIT_COMMIT}

# Le modèle TF-IDF est entraîné pendant la construction de l'image (quelques secondes) :
# il est donc toujours compatible avec la version de scikit-learn installée.
RUN python training/train_tfidf.py

EXPOSE 7860
CMD ["bash", "start.sh"]

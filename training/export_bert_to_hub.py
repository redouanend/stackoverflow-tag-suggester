"""À exécuter dans Colab, à la fin du notebook (après la cellule de sauvegarde).

Le notebook a déjà sauvegardé le checkpoint du meilleur modèle BERT dans le dossier
`bert_tag_suggester/` (poids, configuration, tokeniseur et inference_config.json avec le seuil
et la liste des tags). Ce script l'envoie sur un dépôt de modèle du Hub Hugging Face, d'où
l'application le télécharge au démarrage.

Avant : créer un token d'accès en écriture sur https://huggingface.co/settings/tokens
"""
from pathlib import Path

from huggingface_hub import HfApi, login

REPO_ID = "redouanend/bert-stackoverflow-tags"   # <nom d'utilisateur Hugging Face>/<nom du dépôt>
CHECKPOINT_DIR = Path("bert_tag_suggester")

assert (CHECKPOINT_DIR / "inference_config.json").exists(), \
    "Checkpoint introuvable : relancer le notebook jusqu'à la cellule de sauvegarde."

login()  # colle ton token quand il est demandé
api = HfApi()
api.create_repo(REPO_ID, repo_type="model", exist_ok=True)
api.upload_folder(folder_path=str(CHECKPOINT_DIR), repo_id=REPO_ID, repo_type="model",
                  commit_message="BERT fine-tuné pour la suggestion de tags Stack Overflow")
print(f"Modèle publié : https://huggingface.co/{REPO_ID}")

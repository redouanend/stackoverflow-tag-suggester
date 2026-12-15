import os
import tempfile

# Base SQLite jetable pour les tests (le journal des prédictions ne doit pas polluer /tmp)
os.environ["PREDICTION_DB"] = os.path.join(tempfile.mkdtemp(), "predictions.db")

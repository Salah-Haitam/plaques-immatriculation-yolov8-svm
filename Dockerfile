# Dashboard du projet « Plaques d'immatriculation » — CPU uniquement.
# Construction et lancement : docker compose up   (puis http://localhost:8501)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# Bibliothèques système nécessaires à OpenCV
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) PyTorch CPU d'abord (évite de télécharger la version CUDA, très lourde)
# 2) puis le reste des dépendances
COPY requirements.txt .
RUN pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# Code, modèles entraînés et résultats (les données ne sont PAS copiées :
# docker-compose les monte en lecture seule depuis ./data si elles existent)
COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY results/ results/
# Thème du dashboard (fond blanc, accent bleu)
COPY .streamlit/ .streamlit/

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

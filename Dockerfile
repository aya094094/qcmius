# Interface web QCMius — image pour un hébergement gratuit (Hugging Face Spaces, Render…)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Bibliothèques système nécessaires à l'OCR (onnxruntime / opencv)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Utilisateur non root (exigé par Hugging Face Spaces)
RUN useradd -m -u 1000 app
WORKDIR /home/app/qcm

COPY --chown=app requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY --chown=app src ./src
COPY --chown=app web ./web
# Les PDF de cours ne sont pas livrés : le texte extrait (data/processed) suffit.
COPY --chown=app data/processed ./data/processed
COPY --chown=app results ./results

USER app
EXPOSE 7860

# Un seul worker : les QCM sont stockés dans des fichiers JSON (web/instance).
# Long délai : la validation Gemini et l'OCR d'un PDF importé peuvent prendre plusieurs minutes.
CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 4 --timeout 600 --bind 0.0.0.0:${PORT} 'web.app:create_app()'"]

# QCMius — interface de test du projet N11

Génération de QCM « texte à trou » à partir de supports de cours, validation
par un QA extractif local puis par Gemini, entraînement et correction.

Ce dépôt contient uniquement ce qu'il faut pour faire tourner l'interface web
(code `src/` et `web/`, texte déjà extrait des cours dans `data/processed/`,
résultats dans `results/`). Les PDF de cours et les notebooks n'y sont pas.

## Déployer sur Render (gratuit)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/aya094094/qcmius)

Variables à saisir dans Render (jamais dans le dépôt) :

- `GEMINI_API_KEY` : active la validation Gemini ;
- `APP_PASSWORD` : mot de passe demandé pour accéder à l'interface.

## Lancer en local

```bash
docker build -t qcmius .
docker run -p 7860:7860 -e APP_PASSWORD=motdepasse qcmius
```

## Déployer sur PythonAnywhere (gratuit, sans carte)

Dans une console Bash PythonAnywhere :

```bash
git clone https://github.com/aya094094/qcmius.git
pip install --user -r qcmius/requirements-pythonanywhere.txt
```

Créer `qcmius/.env` (onglet *Files*) avec deux lignes `GEMINI_API_KEY=…` et
`APP_PASSWORD=…`, puis dans l'onglet *Web* : *Add a new web app* → *Manual
configuration* → Python 3.12 ; dans le fichier WSGI, remplacer le contenu par

```python
import sys
sys.path.insert(0, "/home/<utilisateur>/qcmius")
from wsgi import application
```

et cliquer sur *Reload*. L'OCR des PDF scannés est désactivé (pas de place pour
rapidocr dans les 512 Mo gratuits). Le site gratuit expire au bout d'un mois :
cliquer sur *Run until 1 month from today* dans l'onglet *Web* pour le prolonger.

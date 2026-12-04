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

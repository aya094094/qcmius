"""Interface web de test QCMius.

Lancement (depuis la racine du projet) :
    python -m web.app
puis ouvrir http://127.0.0.1:5050
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, url_for

from web.services import PROJECT_ROOT, QcmService, pretty_title, subject_for


def create_app(root: Path = PROJECT_ROOT, instance: Path | None = None, gemini_validator=None) -> Flask:
    # Secrets lus dans .env sur un hébergement sans variables d'environnement (PythonAnywhere).
    load_dotenv(Path(root) / ".env")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
    service = QcmService(root, instance)
    service.seed_project_set()
    app.extensions["qcm_service"] = service

    password = os.environ.get("APP_PASSWORD", "")

    @app.before_request
    def require_password():
        """Protection optionnelle (APP_PASSWORD) pour une instance publique."""
        if not password or request.endpoint == "sante":
            return None
        auth = request.authorization
        given = (auth.password or "") if auth else ""
        if auth and hmac.compare_digest(given.encode(), password.encode()):
            return None
        return Response("Accès protégé : saisir le mot de passe de l'interface.", 401,
                        {"WWW-Authenticate": 'Basic realm="QCMius", charset="UTF-8"'})

    @app.get("/sante")
    def sante():
        return {"statut": "ok"}

    @app.context_processor
    def helpers():
        return {"pretty_title": pretty_title, "subject_for": subject_for, "is_kept": service.is_kept,
                "auto_accepted": service.auto_accepted}

    def get_set(set_id):
        try:
            return service.get(set_id)
        except KeyError:
            abort(404)

    def error(message, status=400):
        return jsonify({"erreur": message}), status

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def accueil():
        sets = service.all_sets()
        return render_template("accueil.html", page="accueil", sets=sets[:3],
                               supports=service.supports(), nb_sets=len(sets))

    @app.get("/supports")
    def supports():
        return render_template("supports.html", page="supports", supports=service.supports())

    @app.get("/generer")
    def generer():
        ready = [s for s in service.supports() if s["statut"] == "pret"]
        gemini_ready = bool(os.environ.get("GEMINI_API_KEY")
                            or dotenv_values(service.paths.root / ".env").get("GEMINI_API_KEY"))
        return render_template("generer.html", page="generer", supports=ready,
                               choisi=request.args.get("support"), gemini_disponible=gemini_ready)

    @app.get("/mes-qcm")
    def mes_qcm():
        sets = service.all_sets()
        return render_template("mes_qcm.html", page="mes_qcm", sets=sets)

    @app.get("/qcm/<set_id>/validation")
    def validation(set_id):
        qcm_set = get_set(set_id)
        if not qcm_set["questions"]:
            abort(404)
        index = max(1, min(request.args.get("q", 1, type=int), len(qcm_set["questions"])))
        question = qcm_set["questions"][index - 1]
        rejected = [(i + 1, q) for i, q in enumerate(qcm_set["questions"]) if not service.auto_accepted(q)]
        return render_template("validation.html", page="validation", qcm=qcm_set, question=question,
                               index=index, contexte=service.context_for(question), rejetees=rejected,
                               acceptees=sum(service.auto_accepted(q) for q in qcm_set["questions"]))

    @app.get("/qcm/<set_id>/entrainement")
    def entrainement(set_id):
        qcm_set = get_set(set_id)
        n = max(1, min(request.args.get("n", 10, type=int), 50))
        only = request.args.get("questions")
        questions = service.training_questions(set_id, n, only.split(",") if only else None)
        if not questions:
            return redirect(url_for("validation", set_id=set_id))
        return render_template("entrainement.html", page="entrainement", qcm=qcm_set, questions=questions)

    @app.get("/qcm/<set_id>/correction/<attempt_id>")
    def correction(set_id, attempt_id):
        qcm_set = get_set(set_id)
        try:
            attempt = service.attempt(set_id, attempt_id)
        except KeyError:
            abort(404)
        return render_template("correction.html", page="correction", qcm=qcm_set, t=attempt)

    @app.get("/qcm/<set_id>/imprimer")
    def imprimer(set_id):
        qcm_set = get_set(set_id)
        kept = [q for q in qcm_set["questions"] if service.is_kept(q)]
        return render_template("imprimer.html", qcm=qcm_set, questions=kept,
                               corrige=request.args.get("corrige") == "1")

    @app.get("/evaluation")
    def evaluation():
        return render_template("evaluation.html", page="evaluation", ev=service.evaluation())

    # ------------------------------------------------------------------ API
    @app.post("/api/supports")
    def api_import_support():
        upload = request.files.get("fichier")
        if upload is None or not upload.filename:
            return error("Aucun fichier reçu.")
        try:
            support = service.import_support(upload.filename, upload.stream)
        except ValueError as exc:
            return error(str(exc))
        return jsonify(support), 201

    @app.post("/api/qcm")
    def api_generate():
        data = request.get_json(silent=True) or {}
        support = data.get("support")
        if support not in {s["fichier"] for s in service.supports() if s["statut"] == "pret"}:
            return error("Support inconnu ou pas encore prêt.")
        try:
            qcm_set = service.generate(support, int(data.get("nombre", 10)), bool(data.get("gemini")),
                                       (data.get("titre") or "").strip() or None, gemini_validator)
        except (ValueError, RuntimeError) as exc:
            return error(str(exc))
        except Exception as exc:  # erreur réseau ou quota de l'API Gemini
            return error(f"Validation Gemini impossible : {exc}", 502)
        return jsonify({"id": qcm_set["id"], "questions": len(qcm_set["questions"]),
                        "url": url_for("validation", set_id=qcm_set["id"])}), 201

    @app.post("/api/qcm/<set_id>/favori")
    def api_favorite(set_id):
        get_set(set_id)
        return jsonify({"favori": service.toggle_favorite(set_id)["favori"]})

    @app.post("/api/qcm/<set_id>/dupliquer")
    def api_duplicate(set_id):
        get_set(set_id)
        return jsonify({"id": service.duplicate(set_id)["id"]}), 201

    @app.delete("/api/qcm/<set_id>")
    def api_delete(set_id):
        get_set(set_id)
        service.delete(set_id)
        return "", 204

    @app.post("/api/qcm/<set_id>/questions/<question_id>")
    def api_question(set_id, question_id):
        get_set(set_id)
        data = request.get_json(silent=True) or {}
        try:
            if "decision" in data:
                qcm_set = service.set_decision(set_id, question_id, data["decision"])
            else:
                qcm_set = service.edit_question(set_id, question_id, data.get("question", ""),
                                                data.get("options", []), int(data.get("correct_index", -1)))
        except KeyError:
            return error("Question introuvable.", 404)
        except (ValueError, TypeError) as exc:
            return error(str(exc))
        return jsonify({"statut": qcm_set["statut"]})

    @app.post("/api/qcm/<set_id>/correction")
    def api_correction(set_id):
        get_set(set_id)
        data = request.get_json(silent=True) or {}
        answers = data.get("reponses")
        if not isinstance(answers, dict) or not answers:
            return error("Aucune réponse reçue.")
        try:
            attempt = service.correct(set_id, answers, int(data.get("duree_s", 0)))
        except KeyError:
            return error("Question inconnue.", 404)
        return jsonify({"url": url_for("correction", set_id=set_id, attempt_id=attempt["id"])}), 201

    return app


if __name__ == "__main__":
    create_app().run(debug=False, port=int(os.environ.get("PORT", 5050)))

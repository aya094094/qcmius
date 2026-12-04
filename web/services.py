"""Logique de l'interface web QCMius, branchée sur le pipeline du projet (src/).

Toutes les données affichées viennent du projet : supports de data/sources,
passages extraits, QCM générés par src.qcm_pipeline, décisions des validateurs
et fichiers de results/. Aucun chiffre n'est inventé : une mesure absente
(par exemple l'évaluation humaine non saisie) est affichée comme « en attente ».
"""

from __future__ import annotations

import json
import random
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.qcm_pipeline import (
    build_context,
    extract_pdf_pages,
    generate_mcqs,
    load_qa_model,
    split_passages,
    validate_mcqs_with_qa,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REASON_LABELS = {
    "question_non_etayee_par_le_modele_QA": "Non étayée (QA local)",
    "aucune_option_etayee": "Aucune option étayée",
    "plusieurs_options_etayees": "Plusieurs options étayées",
    "option_QA_differente_de_la_reponse_reference": "Option QA ≠ référence",
    "question_non_etayee_par_gemini": "Hors contexte",
    "preuve_gemini_absente_du_contexte": "Citation introuvable",
    "reponse_non_unique_selon_gemini": "Distracteur correct",
    "option_gemini_differente_de_la_reference": "Réponse contestée",
    "reponse_devinable_par_la_forme_selon_gemini": "Devinable par la forme",
    "options_dupliquees_avant_gemini": "Options en double",
}

SUBJECTS = [
    (r"vision", "Vision par ordinateur"),
    (r"employabilit", "Employabilité"),
    (r"mlops", "MLOps"),
    (r"spark|sql|dataframe", "Big Data / Spark"),
]


def subject_for(filename: str) -> str:
    lowered = filename.lower()
    for pattern, label in SUBJECTS:
        if re.search(pattern, lowered):
            return label
    return "Autre"


def pretty_title(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"^\d+[_-]", "", stem)
    stem = stem.replace("_", " ").replace("-", " ").strip()
    return stem[:1].upper() + stem[1:]


def reason_labels(reason: str | float | None) -> list[str]:
    if not isinstance(reason, str) or not reason:
        return []
    return [REASON_LABELS.get(code, code.replace("_", " ")) for code in reason.split(";") if code]


def _ocr_available() -> bool:
    """L'OCR (rapidocr) est facultatif : absent sur un petit hébergement gratuit."""
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class Paths:
    root: Path
    instance: Path

    @property
    def sources(self) -> Path:
        return self.root / "data" / "sources"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def uploads(self) -> Path:
        return self.instance / "supports"

    @property
    def imported_passages(self) -> Path:
        return self.instance / "passages_importes.csv"

    @property
    def sets(self) -> Path:
        return self.instance / "qcm"


class QcmService:
    def __init__(self, root: Path = PROJECT_ROOT, instance: Path | None = None):
        self.paths = Paths(Path(root), Path(instance or Path(root) / "web" / "instance"))
        for folder in (self.paths.uploads, self.paths.sets):
            folder.mkdir(parents=True, exist_ok=True)
        self._passages: pd.DataFrame | None = None

    # ------------------------------------------------------------------ supports
    def passages(self) -> pd.DataFrame:
        if self._passages is None:
            frames = []
            project = self.paths.processed / "passages.csv"
            if project.exists():
                frames.append(pd.read_csv(project))
            if self.paths.imported_passages.exists():
                frames.append(pd.read_csv(self.paths.imported_passages))
            self._passages = (
                pd.concat(frames, ignore_index=True) if frames
                else pd.DataFrame(columns=["passage_id", "source_doc", "page", "extraction_method", "text"])
            )
        return self._passages

    def supports(self) -> list[dict[str, Any]]:
        passages = self.passages()
        pages_file = self.paths.processed / "pages_extraites.csv"
        pages = pd.read_csv(pages_file) if pages_file.exists() else pd.DataFrame(columns=["source_doc", "page", "extraction_method"])
        imported_pages = self.paths.instance / "pages_importees.csv"
        if imported_pages.exists():
            pages = pd.concat([pages, pd.read_csv(imported_pages)], ignore_index=True)
        rows = []
        files = [(path, "projet") for path in sorted(self.paths.sources.glob("*.pdf"))]
        # Version en ligne : les PDF du projet peuvent être absents, seul le texte extrait est livré.
        on_disk = {path.name for path, _ in files}
        project_docs = pages_file.exists() and sorted(set(pd.read_csv(pages_file)["source_doc"]) - on_disk)
        files += [(self.paths.sources / name, "projet") for name in project_docs or []]
        files += [(path, "importé") for path in sorted(self.paths.uploads.glob("*.pdf"))]
        for path, origin in files:
            stat = path.stat() if path.exists() else None
            doc_pages = pages[pages["source_doc"] == path.name]
            doc_passages = passages[passages["source_doc"] == path.name]
            methods = doc_pages["extraction_method"].value_counts().to_dict()
            if len(doc_passages) >= 5:
                status = "pret"
            elif len(doc_pages):
                status = "erreur"
            else:
                status = "en_attente"
            rows.append({
                "fichier": path.name,
                "titre": pretty_title(path.name),
                "matiere": subject_for(path.name),
                "origine": origin,
                "pages": int(doc_pages["page"].nunique()) if len(doc_pages) else None,
                "passages": int(len(doc_passages)),
                "ocr": int(methods.get("ocr_local", 0)),
                "pages_sans_texte": int(methods.get("texte_insuffisant", 0)),
                "taille_mo": round(stat.st_size / 1e6, 1) if stat else None,
                "date": datetime.fromtimestamp(stat.st_mtime).strftime("%d/%m/%Y %H:%M") if stat else "—",
                "statut": status,
            })
        return rows

    def import_support(self, filename: str, stream) -> dict[str, Any]:
        safe = re.sub(r"[^\w.\- ]", "_", Path(filename).name).strip() or "support.pdf"
        if not safe.lower().endswith(".pdf"):
            raise ValueError("Seuls les fichiers PDF sont acceptés.")
        if (self.paths.uploads / safe).exists() or safe in {row["fichier"] for row in self.supports()}:
            raise ValueError(f"Un support nommé {safe} existe déjà.")
        target = self.paths.uploads / safe
        with open(target, "wb") as handle:
            shutil.copyfileobj(stream, handle)
        try:
            pages = extract_pdf_pages(target, use_ocr=_ocr_available())
        except Exception as error:  # PDF illisible
            target.unlink(missing_ok=True)
            raise ValueError(f"PDF illisible : {error}") from error
        pages_file = self.paths.instance / "pages_importees.csv"
        old_pages = pd.read_csv(pages_file) if pages_file.exists() else None
        all_pages = pd.concat([old_pages, pages], ignore_index=True) if old_pages is not None else pages
        all_pages.to_csv(pages_file, index=False, encoding="utf-8-sig")
        try:
            new_passages = split_passages(pages)
        except ValueError:
            new_passages = pd.DataFrame(columns=["passage_id", "source_doc", "page", "extraction_method", "text"])
        old = pd.read_csv(self.paths.imported_passages) if self.paths.imported_passages.exists() else None
        merged = pd.concat([old, new_passages], ignore_index=True) if old is not None else new_passages
        merged.to_csv(self.paths.imported_passages, index=False, encoding="utf-8-sig")
        self._passages = None
        return next(row for row in self.supports() if row["fichier"] == safe)

    # ------------------------------------------------------------------ stockage
    def _path(self, set_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9-]+", set_id):
            raise KeyError(set_id)
        return self.paths.sets / f"{set_id}.json"

    def save(self, qcm_set: dict[str, Any]) -> dict[str, Any]:
        qcm_set["statut"] = (
            "valide" if qcm_set["questions"] and all(q.get("decision") for q in qcm_set["questions"])
            else "brouillon"
        )
        self._path(qcm_set["id"]).write_text(json.dumps(qcm_set, ensure_ascii=False, indent=1), encoding="utf-8")
        return qcm_set

    def get(self, set_id: str) -> dict[str, Any]:
        path = self._path(set_id)
        if not path.exists():
            raise KeyError(set_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def all_sets(self) -> list[dict[str, Any]]:
        sets = [json.loads(path.read_text(encoding="utf-8")) for path in self.paths.sets.glob("*.json")]
        return sorted(sets, key=lambda s: s["cree_le"], reverse=True)

    def delete(self, set_id: str) -> None:
        self._path(set_id).unlink(missing_ok=False)

    def duplicate(self, set_id: str) -> dict[str, Any]:
        original = self.get(set_id)
        copy = json.loads(json.dumps(original))
        copy.update({"id": self._new_id(), "titre": f"{original['titre']} (copie)", "favori": False,
                     "cree_le": datetime.now().isoformat(timespec="seconds"), "tentatives": []})
        return self.save(copy)

    def toggle_favorite(self, set_id: str) -> dict[str, Any]:
        qcm_set = self.get(set_id)
        qcm_set["favori"] = not qcm_set.get("favori", False)
        return self.save(qcm_set)

    @staticmethod
    def _new_id() -> str:
        return uuid.uuid4().hex[:10]

    # ------------------------------------------------------------------ QCM
    def _question_record(self, row: Any, local: Any = None, gemini: Any = None) -> dict[str, Any]:
        options = json.loads(row.options) if isinstance(row.options, str) else list(row.options)
        record = {
            "id": str(row.question_id),
            "question": str(row.question),
            "options": options,
            "correct_index": int(row.correct_index),
            "reponse": str(row.answer),
            "support": str(row.source_doc),
            "page": int(row.source_page),
            "phrase_source": str(row.evidence),
            "decision": None,
            "local": None,
            "gemini": None,
        }
        if local is not None:
            record["local"] = {
                "accepte": bool(local["accepted"]),
                "repondable": bool(local["qa_answerable"]),
                "unique": bool(local["qa_unique"]),
                "correct": bool(local["qa_correct"]),
                "motifs": reason_labels(local.get("rejection_reason")),
            }
        if gemini is not None:
            supported = gemini.get("qa_supported_option_indices", "[]")
            record["gemini"] = {
                "modele": str(gemini.get("qa_model_name", "")),
                "accepte": bool(gemini["accepted"]),
                "repondable": bool(gemini["qa_answerable"]),
                "unique": bool(gemini["qa_unique"]),
                "correct": bool(gemini["qa_correct"]),
                "citation_verifiee": bool(gemini.get("qa_evidence_supported", False)),
                "indice_de_forme": bool(gemini.get("qa_form_cue", False)) if pd.notna(gemini.get("qa_form_cue", False)) else False,
                "options_defendables": json.loads(supported) if isinstance(supported, str) else [],
                "citation": str(gemini.get("qa_evidence", "") or ""),
                "motifs": reason_labels(gemini.get("rejection_reason")),
            }
        return record

    def _new_set(self, titre: str, supports: list[str], questions: list[dict[str, Any]], origine: str,
                 validation: dict[str, Any]) -> dict[str, Any]:
        subjects = sorted({subject_for(s) for s in supports})
        return {
            "id": self._new_id(),
            "titre": titre,
            "matiere": subjects[0] if len(subjects) == 1 else "Plusieurs matières",
            "supports": supports,
            "origine": origine,
            "validation": validation,
            "cree_le": datetime.now().isoformat(timespec="seconds"),
            "favori": False,
            "questions": questions,
            "tentatives": [],
        }

    def generate(self, support: str, n_questions: int, use_gemini: bool = False, titre: str | None = None,
                 gemini_validator=None) -> dict[str, Any]:
        passages = self.passages()
        doc_passages = passages[passages["source_doc"] == support]
        if len(doc_passages) < 5:
            raise ValueError("Ce support ne contient pas assez de phrases exploitables (au moins 5).")
        n_questions = max(1, min(int(n_questions), 60))
        try:
            candidates = generate_mcqs(doc_passages, limit=n_questions)
        except ValueError as error:
            raise ValueError(
                "Aucune question n'a pu être construite à partir de ce support : ses phrases sont trop "
                "courtes ou son vocabulaire trop pauvre pour trouver trois distracteurs de même forme."
            ) from error
        local = validate_mcqs_with_qa(candidates, passages, load_qa_model("local"))
        local_by_id = {row["question_id"]: row for row in local.to_dict("records")}
        gemini_by_id: dict[str, dict] = {}
        model = None
        if use_gemini:
            validator = gemini_validator or self._gemini_validator()
            gemini, model = validator(candidates, passages)
            gemini_by_id = {row["question_id"]: row for row in gemini.to_dict("records")}
        questions = [
            self._question_record(row, local_by_id.get(row.question_id), gemini_by_id.get(row.question_id))
            for row in candidates.itertuples(index=False)
        ]
        qcm_set = self._new_set(
            titre or pretty_title(support), [support], questions, "interface",
            {"local": True, "gemini": bool(use_gemini), "modele_gemini": model, "demandees": n_questions},
        )
        return self.save(qcm_set)

    @staticmethod
    def _gemini_validator():
        def run(candidates, passages):
            from src.gemini_qa import _model_name, create_gemini_client, validate_mcqs_with_gemini

            client = create_gemini_client()
            with client:
                result = validate_mcqs_with_gemini(candidates, passages, client, batch_size=10)
            return result, _model_name()
        return run

    def seed_project_set(self) -> dict[str, Any] | None:
        """Importe une fois les 120 QCM du projet (notebooks 02 et 03) avec leurs décisions."""
        if any(s.get("origine") == "projet" for s in self.all_sets()):
            return None
        candidates_path = self.paths.processed / "qcm_candidats.csv"
        if not candidates_path.exists():
            return None
        candidates = pd.read_csv(candidates_path)

        def by_id(name):
            path = self.paths.processed / name
            return {row["question_id"]: row for row in pd.read_csv(path).to_dict("records")} if path.exists() else {}

        local, gemini = by_id("qcm_valides_et_rejetes.csv"), by_id("qcm_valides_et_rejetes_gemini.csv")
        questions = [
            self._question_record(row, local.get(row.question_id), gemini.get(row.question_id))
            for row in candidates.itertuples(index=False)
        ]
        model = next((q["gemini"]["modele"] for q in questions if q["gemini"]), None)
        qcm_set = self._new_set(
            "Corpus du projet (notebooks 02–03)", sorted(candidates["source_doc"].unique()), questions, "projet",
            {"local": bool(local), "gemini": bool(gemini), "modele_gemini": model, "demandees": len(candidates)},
        )
        return self.save(qcm_set)

    def context_for(self, question: dict[str, Any]) -> list[dict[str, Any]]:
        """Contexte de la page (comme pour Gemini), phrase source repérée."""
        row = type("Row", (), {"source_doc": question["support"], "source_page": question["page"]})
        context = build_context(row, self.passages(), scope="page")
        return [{"texte": line, "source": line.strip() == question["phrase_source"].strip()}
                for line in context.splitlines() if line.strip()]

    def set_decision(self, set_id: str, question_id: str, decision: str | None) -> dict[str, Any]:
        if decision not in {"valide", "rejete", None}:
            raise ValueError("Décision inconnue.")
        qcm_set = self.get(set_id)
        question = self._find(qcm_set, question_id)
        question["decision"] = decision
        return self.save(qcm_set)

    def edit_question(self, set_id: str, question_id: str, question_text: str, options: list[str],
                      correct_index: int) -> dict[str, Any]:
        options = [str(o).strip() for o in options]
        if len(options) != 4 or any(not o for o in options):
            raise ValueError("Il faut quatre options non vides.")
        if len({o.casefold() for o in options}) != 4:
            raise ValueError("Les quatre options doivent être différentes.")
        if correct_index not in range(4) or not question_text.strip():
            raise ValueError("Question ou bonne réponse invalide.")
        qcm_set = self.get(set_id)
        question = self._find(qcm_set, question_id)
        question.update({"question": question_text.strip(), "options": options,
                         "correct_index": int(correct_index), "reponse": options[int(correct_index)],
                         "modifiee": True})
        return self.save(qcm_set)

    @staticmethod
    def _find(qcm_set: dict[str, Any], question_id: str) -> dict[str, Any]:
        for question in qcm_set["questions"]:
            if question["id"] == question_id:
                return question
        raise KeyError(question_id)

    @staticmethod
    def auto_accepted(question: dict[str, Any]) -> bool:
        checks = [v["accepte"] for v in (question.get("local"), question.get("gemini")) if v]
        return all(checks) if checks else True

    def is_kept(self, question: dict[str, Any]) -> bool:
        """Décision humaine si elle existe, sinon décision des validateurs."""
        if question.get("decision"):
            return question["decision"] == "valide"
        return self.auto_accepted(question)

    # ------------------------------------------------------------------ entraînement
    def training_questions(self, set_id: str, n: int = 10, only: list[str] | None = None,
                           seed: int | None = None) -> list[dict[str, Any]]:
        qcm_set = self.get(set_id)
        pool = [q for q in qcm_set["questions"] if self.is_kept(q)]
        if only:
            wanted = set(only)
            pool = [q for q in qcm_set["questions"] if q["id"] in wanted]
        rng = random.Random(seed)
        chosen = pool if len(pool) <= n else rng.sample(pool, n)
        return [{"id": q["id"], "question": q["question"], "options": q["options"],
                 "matiere": subject_for(q["support"])} for q in chosen]

    def correct(self, set_id: str, answers: dict[str, int | None], duration_s: int) -> dict[str, Any]:
        qcm_set = self.get(set_id)
        by_id = {q["id"]: q for q in qcm_set["questions"]}
        details = []
        for question_id, answer in answers.items():
            question = by_id.get(question_id)
            if question is None:
                raise KeyError(question_id)
            chosen = None if answer is None else int(answer)
            details.append({
                "id": question_id,
                "question": question["question"],
                "options": question["options"],
                "reponse_donnee": chosen,
                "bonne_reponse": question["correct_index"],
                "correct": chosen == question["correct_index"],
                "explication": question["phrase_source"],
                "support": question["support"],
                "page": question["page"],
            })
        score = sum(d["correct"] for d in details)
        by_support: dict[str, list[bool]] = {}
        for detail in details:
            by_support.setdefault(pretty_title(detail["support"]), []).append(detail["correct"])
        attempt = {
            "id": self._new_id(),
            "date": datetime.now().isoformat(timespec="seconds"),
            "score": score,
            "total": len(details),
            "duree_s": int(duration_s),
            "details": details,
            "par_support": {k: round(100 * sum(v) / len(v)) for k, v in by_support.items()},
        }
        qcm_set.setdefault("tentatives", []).append(attempt)
        self.save(qcm_set)
        return attempt

    def attempt(self, set_id: str, attempt_id: str) -> dict[str, Any]:
        for attempt in self.get(set_id).get("tentatives", []):
            if attempt["id"] == attempt_id:
                return attempt
        raise KeyError(attempt_id)

    # ------------------------------------------------------------------ évaluation
    def evaluation(self) -> dict[str, Any]:
        results, processed = self.paths.results, self.paths.processed

        def read(path):
            return pd.read_csv(path) if path.exists() else pd.DataFrame()

        comparison = read(results / "comparaison_filtrage.csv")
        controls = read(results / "resultats_controles_ablation.csv")
        models = read(results / "comparaison_modeles_gemini.csv")
        gemini = read(processed / "qcm_valides_et_rejetes_gemini.csv")
        candidates = read(processed / "qcm_candidats.csv")
        human = read(results / "evaluation_humaine_metrics.csv")
        grid = read(processed / "grille_evaluation_humaine.csv")

        reasons: dict[str, int] = {}
        if not gemini.empty:
            for reason in gemini.loc[~gemini["accepted"].astype(bool), "rejection_reason"]:
                for label in reason_labels(reason):
                    reasons[label] = reasons.get(label, 0) + 1
        per_support = []
        if not candidates.empty:
            kept = set(gemini.loc[gemini["accepted"].astype(bool), "question_id"]) if not gemini.empty else set()
            for doc, group in candidates.groupby("source_doc"):
                per_support.append({"support": pretty_title(doc), "total": len(group),
                                    "retenus": int(group["question_id"].isin(kept).sum()) if kept else None})
        rating_cols = [f"evaluateur_{e}_{c}" for e in (1, 2) for c in ("clarté", "difficulté", "unicité")]
        filled = int(grid[rating_cols].notna().all(axis=1).sum()) if not grid.empty and set(rating_cols) <= set(grid.columns) else 0
        return {
            "candidats": int(len(candidates)),
            "comparaison": comparison.to_dict("records"),
            "controles": controls.to_dict("records"),
            "modeles": models.to_dict("records"),
            "motifs": sorted(reasons.items(), key=lambda kv: -kv[1]),
            "par_support": per_support,
            "humain": human.to_dict("records"),
            "grille_total": int(len(grid)),
            "grille_remplie": filled,
            "grille_retenus": int(grid["accepted"].astype(bool).sum()) if "accepted" in grid else 0,
        }

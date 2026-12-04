"""Fiches d'evaluation humaine a l'aveugle (une par evaluateur).

Chaque evaluateur recoit son propre classeur Excel : questions, options et
reponse attendue, mais ni la decision des validateurs (retenu / rejete) ni les
notes de l'autre evaluateur. Le notebook 04 relit ensuite les fiches et
reporte les notes dans la grille d'analyse.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

CRITERIA = ["clarté", "difficulté", "unicité"]
SHEET = "QCM"
LETTERS = "ABCD"

INSTRUCTIONS = [
    ("Évaluation de 60 QCM « texte à trou »", ""),
    ("", ""),
    ("Travaillez seul·e", "Ne consultez pas l'autre évaluateur ni ses notes avant d'avoir terminé."),
    ("Comment noter", "Pour chaque ligne de l'onglet QCM, saisissez un entier de 1 à 5 dans les trois colonnes jaunes. Le commentaire est facultatif."),
    ("Ordre", "Notez les questions dans l'ordre, sans revenir sur une note pour l'aligner sur une autre."),
    ("", ""),
    ("Clarté", "La question et les options se comprennent-elles sans ambiguïté de formulation ?"),
    ("   1", "Incompréhensible : phrase tronquée, texte OCR illisible, trou impossible à situer."),
    ("   3", "Compréhensible avec effort : phrase lourde, contexte manquant."),
    ("   5", "Parfaitement claire."),
    ("Difficulté", "Niveau de connaissance du cours nécessaire pour répondre."),
    ("   1", "Triviale : la réponse se devine sans le cours (seule option qui va grammaticalement ou thématiquement)."),
    ("   3", "Demande d'avoir suivi le cours."),
    ("   5", "Très difficile : demande une maîtrise fine du cours."),
    ("Unicité", "La réponse attendue est-elle la seule option correcte ?"),
    ("   1", "La réponse attendue est fausse, ou plusieurs options sont clairement correctes."),
    ("   3", "Une autre option est défendable."),
    ("   5", "Une seule option correcte, sans ambiguïté."),
]


def sheet_path(folder: Path, evaluator: int, prefix: str = "fiche_evaluateur") -> Path:
    return Path(folder) / f"{prefix}_{evaluator}.xlsx"


def _blind_rows(review: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for number, row in enumerate(review.itertuples(index=False), start=1):
        options = json.loads(row.options) if isinstance(row.options, str) else list(row.options)
        correct = int(row.correct_index)
        record = {"n°": number, "question_id": row.question_id, "question": row.question}
        record.update({letter: option for letter, option in zip(LETTERS, options)})
        record["réponse attendue"] = f"{LETTERS[correct]}. {options[correct]}"
        record.update({criterion: None for criterion in CRITERIA})
        record["commentaire"] = ""
        rows.append(record)
    return pd.DataFrame(rows)


def _write_workbook(frame: pd.DataFrame, path: Path, evaluator: int) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = SHEET
    sheet.append(list(frame.columns))
    for record in frame.itertuples(index=False):
        sheet.append(list(record))
    widths = {"n°": 5, "question_id": 10, "question": 70, "A": 16, "B": 16, "C": 16, "D": 16,
              "réponse attendue": 18, "clarté": 9, "difficulté": 10, "unicité": 9, "commentaire": 40}
    yellow = PatternFill("solid", fgColor="FFF2CC")
    validation = DataValidation(type="whole", operator="between", formula1="1", formula2="5",
                                showErrorMessage=True, errorTitle="Note invalide",
                                error="Saisir un entier de 1 à 5.")
    sheet.add_data_validation(validation)
    for column_index, name in enumerate(frame.columns, start=1):
        letter = sheet.cell(row=1, column=column_index).column_letter
        sheet.column_dimensions[letter].width = widths.get(name, 14)
        sheet.cell(row=1, column=column_index).font = Font(bold=True)
        for row_index in range(2, len(frame) + 2):
            cell = sheet.cell(row=row_index, column=column_index)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if name in CRITERIA:
                cell.fill = yellow
        if name in CRITERIA:
            validation.add(f"{letter}2:{letter}{len(frame) + 1}")
    sheet.freeze_panes = "D2"

    guide = workbook.create_sheet("Consignes", 0)
    guide.append([f"Fiche de l'évaluateur {evaluator}", ""])
    for line in INSTRUCTIONS:
        guide.append(list(line))
    guide.column_dimensions["A"].width = 26
    guide.column_dimensions["B"].width = 110
    for row in guide.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    guide["A1"].font = Font(bold=True, size=13)
    workbook.save(path)


def export_blind_sheets(review: pd.DataFrame, folder: Path, evaluators: Iterable[int] = (1, 2)) -> list[Path]:
    """Crée les fiches absentes ; ne réécrit jamais une fiche existante.

    Une fiche existante doit porter sur les mêmes questions que la grille,
    sinon une erreur est levée (la grille a été retirée au sort entre-temps).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frame = _blind_rows(review)
    created = []
    for evaluator in evaluators:
        path = sheet_path(folder, evaluator)
        if path.exists():
            existing = pd.read_excel(path, sheet_name=SHEET)
            if list(existing["question_id"]) != list(frame["question_id"]):
                raise ValueError(
                    f"{path.name} porte sur d'autres questions que la grille actuelle. "
                    "Ne pas relancer le notebook 03 après distribution des fiches ; "
                    "sinon archiver les fiches avant de les recréer."
                )
            continue
        _write_workbook(frame, path, evaluator)
        created.append(path)
    return created


def read_blind_sheets(
    folder: Path,
    question_ids: Iterable[str],
    evaluators: Iterable[int] = (1, 2),
    prefix: str = "fiche_evaluateur",
    column_prefix: str = "evaluateur",
) -> pd.DataFrame:
    """Relit les notes des fiches et les renvoie au format de la grille d'analyse.

    column_prefix distingue les sources de notes : « evaluateur » pour les
    humains ; un autre préfixe permet de lire une autre série de fiches.
    """
    ids = list(question_ids)
    merged = pd.DataFrame({"question_id": ids})
    for evaluator in evaluators:
        path = sheet_path(folder, evaluator, prefix)
        if not path.exists():
            continue
        sheet = pd.read_excel(path, sheet_name=SHEET)
        if list(sheet["question_id"]) != ids:
            raise ValueError(f"{path.name} ne correspond pas aux questions de la grille.")
        notes = sheet[["question_id", *CRITERIA, "commentaire"]].copy()
        for criterion in CRITERIA:
            values = pd.to_numeric(notes[criterion], errors="coerce")
            invalid = notes[criterion].notna() & (values.isna() | ~values.between(1, 5) | (values % 1 != 0))
            if invalid.any():
                bad = ", ".join(notes.loc[invalid, "question_id"].astype(str).head(5))
                raise ValueError(f"{path.name} : notes de {criterion} hors de 1 à 5 ({bad}).")
            notes[criterion] = values
        notes["commentaire"] = notes["commentaire"].astype(object).where(notes["commentaire"].notna(), "").astype(str)
        notes = notes.rename(columns={
            **{criterion: f"{column_prefix}_{evaluator}_{criterion}" for criterion in CRITERIA},
            "commentaire": f"commentaire_{column_prefix}_{evaluator}",
        })
        merged = merged.merge(notes, on="question_id", how="left", validate="one_to_one")
    return merged


def rating_metrics(frame: pd.DataFrame, accepted: pd.Series, column_prefix: str = "evaluateur") -> pd.DataFrame:
    """Accord entre les deux sources de notes et comparaison retenus / rejetés.

    frame contient les colonnes {column_prefix}_1_{critère} et
    {column_prefix}_2_{critère}, toutes renseignées de 1 à 5 ; accepted est la
    décision finale des validateurs pour chaque ligne.
    """
    from scipy.stats import mannwhitneyu, spearmanr
    from sklearn.metrics import cohen_kappa_score

    kept = accepted.astype(bool).to_numpy()
    rows = []
    for criterion in CRITERIA:
        score_a = pd.to_numeric(frame[f"{column_prefix}_1_{criterion}"], errors="raise")
        score_b = pd.to_numeric(frame[f"{column_prefix}_2_{criterion}"], errors="raise")
        if score_a.isna().any() or score_b.isna().any():
            raise ValueError(f"Notes manquantes pour {criterion} ({column_prefix}).")
        mean = (score_a + score_b) / 2
        kept_scores, rejected_scores = mean[kept], mean[~kept]
        p_value = (
            mannwhitneyu(kept_scores, rejected_scores, alternative="two-sided").pvalue
            if min(len(kept_scores), len(rejected_scores)) >= 2 else float("nan")
        )
        rows.append({
            "critere": criterion,
            "kappa_simple": cohen_kappa_score(score_a, score_b),
            "kappa_pondere_quadratique": cohen_kappa_score(score_a, score_b, weights="quadratic"),
            "spearman": spearmanr(score_a, score_b).statistic,
            "accord_exact": (score_a == score_b).mean(),
            "accord_a_un_point": ((score_a - score_b).abs() <= 1).mean(),
            "moyenne_retenues": kept_scores.mean(),
            "moyenne_rejetees": rejected_scores.mean(),
            "p_mann_whitney": p_value,
        })
    return pd.DataFrame(rows)

"""Pipeline local et reproductible pour le projet de generation de QCM N11.

Version 2 :
- generation de QCM « texte a trou » repartis entre tous les supports ;
- distracteurs = termes du meme support, de meme forme, absents de la phrase ;
- validation QA sur le contexte naturel de la page (la reponse n'est plus
  placee en tete du contexte) et verification de l'unicite par substitution.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


RANDOM_STATE = 42
MIN_PASSAGE_CHARS = 55
MAX_CONTEXT_CHARS = 2800
BLANK = "_____"
ALIGNMENT_WINDOW = 3
STOPWORDS = {
    "alors", "aucun", "aussi", "autre", "aux", "avec", "avoir", "bien", "car",
    "ceci", "cela", "celle", "celles", "celui", "cependant", "certain", "cette",
    "ceux", "chaque", "comme", "comment", "dans", "deja", "depuis", "des",
    "donc", "dont", "elle", "elles", "encore", "entre", "est", "etant", "etre",
    "eux", "fait", "font", "hors", "ici", "ils", "mais", "meme", "moins",
    "notre", "nous", "par", "parce", "pas", "peut", "plus", "pour", "pourquoi",
    "quand", "que", "quel", "quelle", "quelles", "quels", "qui", "quoi", "sans",
    "selon", "sera", "sont", "sous", "sur", "tandis", "tous", "tout", "tres",
    "une", "vers", "votre", "vous", "affirmation", "concernant", "correcte",
    "decrit", "mieux", "cours", "support", "dit",
}
# Mots trop generaux pour servir de reponse ou de distracteur.
NON_TARGET_WORDS = STOPWORDS | {
    "ainsi", "apres", "autres", "avant", "chapitre", "contexte", "doivent",
    "devient", "effectue", "egalement", "exemple", "exemples", "general",
    "generale", "lorsque", "leurs", "nombre", "notes", "partie", "permet",
    "permettent", "peuvent", "plusieurs", "possede", "puisque", "seulement",
    "souvent", "toujours", "toute", "toutes", "utilise", "utilisee",
    "utilisees", "utilises", "utiliser", "certaines", "certains", "differentes",
    "differents", "premier", "premiere", "suivant", "suivante", "simple",
    "grande", "grandes", "petit", "petite", "nouveau", "nouvelle", "nouvelles",
    "objectif", "objectifs", "comprendre", "pendant", "chose", "choses",
    "these", "there", "their", "which", "where", "with", "from", "that", "this",
}
NOISE_CHARS = set("{}=→←•❖✓×#|<>\\")
TOKEN_PATTERN = r"(?u)\b[a-zA-ZÀ-ÿ][a-zA-ZÀ-ÿ0-9-]{2,}\b"
_WORD_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_VOWELS = set("aeiouyh")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", text).strip()


def _tfidf(**overrides: Any) -> TfidfVectorizer:
    """Configuration TF-IDF commune a la generation et a la validation."""
    params: dict[str, Any] = {
        "lowercase": True,
        "strip_accents": "unicode",
        "ngram_range": (1, 2),
        "token_pattern": TOKEN_PATTERN,
        "stop_words": list(STOPWORDS),
    }
    params.update(overrides)
    return TfidfVectorizer(**params)


def _words(text: str) -> list[re.Match[str]]:
    return list(_WORD_RE.finditer(str(text)))


def _tokens(text: str) -> list[str]:
    return [_normalize(match.group()) for match in _words(text)]


# ---------------------------------------------------------------------------
# 1. Extraction et segmentation
# ---------------------------------------------------------------------------

def _ocr_page(page: Any, ocr_engine: Any) -> str:
    import fitz

    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    result, _ = ocr_engine(image)
    if not result:
        return ""
    return " ".join(
        str(item[1]).strip()
        for item in result
        if len(item) >= 3 and float(item[2]) >= 0.35 and str(item[1]).strip()
    )


def extract_pdf_pages(pdf_path: Path, use_ocr: bool = True, ocr_engine: Any = None) -> pd.DataFrame:
    """Extrait le texte de chaque page d'un PDF, avec OCR local si le PDF est scanne."""
    # Imports locaux : les notebooks 02 a 04 n'ont pas besoin des outils PDF/OCR.
    import fitz
    from pypdf import PdfReader

    pdf_path = Path(pdf_path)
    reader = PdfReader(str(pdf_path))
    extracted_text = [(page.extract_text() or "").strip() for page in reader.pages]
    short_pages = sum(len(text) < MIN_PASSAGE_CHARS for text in extracted_text)
    scanned_document = bool(reader.pages) and short_pages / len(reader.pages) >= 0.6
    if use_ocr and scanned_document and ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        ocr_engine = RapidOCR()
    rendered = fitz.open(str(pdf_path)) if use_ocr and scanned_document else None
    records: list[dict[str, Any]] = []
    for page_index, text in enumerate(extracted_text):
        extraction_method = "texte_pdf"
        if len(text) < MIN_PASSAGE_CHARS and rendered is not None and ocr_engine is not None:
            text = _ocr_page(rendered[page_index], ocr_engine)
            extraction_method = "ocr_local"
        elif len(text) < MIN_PASSAGE_CHARS:
            extraction_method = "texte_insuffisant"
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\s*\n\s*", " ", text).strip()
        records.append(
            {
                "source_doc": pdf_path.name,
                "page": page_index + 1,
                "extraction_method": extraction_method,
                "text": text,
            }
        )
    if rendered is not None:
        rendered.close()
    return pd.DataFrame.from_records(records, columns=["source_doc", "page", "extraction_method", "text"])


def extract_course_passages(source_dir: Path, use_ocr: bool = True) -> pd.DataFrame:
    """Extrait les pages des six supports, avec OCR local pour les pages scannees."""
    pdf_paths = sorted(Path(source_dir).glob("*.pdf"))
    if len(pdf_paths) < 5:
        raise FileNotFoundError(
            f"Au moins cinq supports PDF sont requis dans {source_dir}; "
            f"{len(pdf_paths)} fichier(s) trouve(s)."
        )
    frames = [extract_pdf_pages(pdf_path, use_ocr=use_ocr) for pdf_path in pdf_paths]
    pages = pd.concat(frames, ignore_index=True)
    if pages.empty:
        raise ValueError("Aucun texte n'a pu etre extrait des supports fournis.")
    return pages


def split_passages(pages: pd.DataFrame) -> pd.DataFrame:
    """Transforme les pages en phrases informatives, en conservant leur provenance."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in pages.itertuples(index=False):
        fragments = re.split(r"(?<=[.!?])\s+|(?<=:)\s+", row.text)
        for fragment in fragments:
            sentence = re.sub(r"\s+", " ", fragment).strip(" \t\r\n-•")
            normalized = _normalize(sentence)
            if len(sentence) < MIN_PASSAGE_CHARS or len(normalized.split()) < 8:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            rows.append(
                {
                    "passage_id": f"{row.source_doc}#p{row.page:03d}-{len(rows) + 1:05d}",
                    "source_doc": row.source_doc,
                    "page": row.page,
                    "extraction_method": row.extraction_method,
                    "text": sentence,
                }
            )
    passages = pd.DataFrame.from_records(rows)
    if passages.empty:
        raise ValueError("Aucune phrase exploitable n'a ete extraite des supports.")
    return passages


# ---------------------------------------------------------------------------
# 2. Generation de QCM « texte a trou »
# ---------------------------------------------------------------------------

def _boilerplate_ngrams(texts: list[str], pages: list[int], n: int = 4) -> set[tuple[str, ...]]:
    """N-grammes repetes sur au moins trois pages (en-tetes, pieds de page)."""
    pages_by_ngram: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for text, page in zip(texts, pages):
        tokens = _tokens(text)
        for start in range(len(tokens) - n + 1):
            pages_by_ngram[tuple(tokens[start : start + n])].add(page)
    return {ngram for ngram, seen in pages_by_ngram.items() if len(seen) >= 3}


def _is_clean_sentence(text: str, boilerplate: set[tuple[str, ...]]) -> bool:
    """Garde les vraies phrases : pas de code, d'en-tete repete ni d'OCR colle."""
    text = str(text).strip()
    if not 60 <= len(text) <= 260 or not text[0].isupper() or text[-1] not in ".!?":
        return False
    if any(char in NOISE_CHARS for char in text) or '"""' in text:
        return False
    visible = [char for char in text if not char.isspace()]
    if sum(char.isalpha() for char in visible) / max(len(visible), 1) < 0.8:
        return False
    words = [match.group() for match in _words(text)]
    if len(words) < 8 or max(map(len, words)) > 20 or np.mean([len(w) for w in words]) > 8.5:
        return False
    if re.search(r"\b[A-ZÀ-Ý]{2,}\s+[A-ZÀ-Ý]{2,}\s+[A-ZÀ-Ý]{2,}\b", text):
        return False  # titre de diapositive en majuscules colle a la phrase
    tokens = _tokens(text)
    return not any(tuple(tokens[i : i + 4]) in boilerplate for i in range(len(tokens) - 3))


def _word_class(word: str, position: int) -> str | None:
    """Classe de forme d'un mot : acronyme, nom propre ou mot courant."""
    if word.isupper() and 2 <= len(word) <= 8 and word.isalpha():
        return "acronyme"
    if not word.isalpha() and "-" not in word:
        return None
    if word[0].isupper():
        return "majuscule" if position > 0 and len(word) >= 4 else None
    return "minuscule" if len(word) >= 5 else None


def _is_plural(word: str) -> bool:
    return _normalize(word).endswith(("s", "x"))


def _compatible(answer: str, candidate: str, word_class: str, previous: str | None) -> bool:
    """Le distracteur doit pouvoir remplacer la reponse sans indice de forme."""
    answer_n, candidate_n = _normalize(answer), _normalize(candidate)
    if answer_n == candidate_n or answer_n[:5] == candidate_n[:5]:
        return False
    if answer_n in candidate_n or candidate_n in answer_n:
        return False
    if abs(len(candidate) - len(answer)) > max(3, 0.5 * len(answer)):
        return False
    if word_class == "minuscule" and _is_plural(answer) != _is_plural(candidate):
        return False
    if previous is not None:
        previous_n = _normalize(previous)
        starts_with_vowel = candidate_n[:1] in _VOWELS
        if previous_n in {"l", "d", "qu", "j", "n", "s", "c"} and not starts_with_vowel:
            return False
        if previous_n in {"le", "la", "de", "que", "ce", "je", "ne", "se"} and starts_with_vowel:
            return False
    return True


def _document_vocabulary(texts: list[str]) -> tuple[dict[str, dict[str, str]], Counter]:
    """Vocabulaire d'un support : forme de surface la plus frequente par classe."""
    surfaces: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    document_frequency: Counter = Counter()
    lowercase_seen = {
        _normalize(match.group()) for text in texts for match in _words(text)
        if match.group()[:1].islower()
    }
    for text in texts:
        seen_here: set[str] = set()
        for position, match in enumerate(_words(text)):
            word = match.group()
            word_class = _word_class(word, position)
            normalized = _normalize(word)
            if word_class is None or normalized in NON_TARGET_WORDS:
                continue
            if word_class == "majuscule" and normalized in lowercase_seen:
                continue  # majuscule de position (titre, debut de puce), pas un nom propre
            surface = word if word_class != "minuscule" else word.lower()
            surfaces[word_class][normalized][surface] += 1
            seen_here.add(normalized)
        document_frequency.update(seen_here)
    vocabulary = {
        word_class: {
            normalized: counts.most_common(1)[0][0]
            for normalized, counts in by_word.items()
            if document_frequency[normalized] >= 2
        }
        for word_class, by_word in surfaces.items()
    }
    return vocabulary, document_frequency


def _build_cloze(
    text: str,
    vocabulary: dict[str, dict[str, str]],
    document_frequency: Counter,
    n_texts: int,
    related_counts: Counter,
) -> dict[str, Any] | None:
    """Choisit le terme a masquer et trois distracteurs compatibles."""
    matches = _words(text)
    normalized_tokens = [_normalize(match.group()) for match in matches]
    sentence_tokens = set(normalized_tokens)
    sentence_stems = Counter(token[:5] for token in normalized_tokens)
    options_by_target = []
    for position, match in enumerate(matches):
        word = match.group()
        word_class = _word_class(word, position)
        normalized = normalized_tokens[position]
        if word_class is None or normalized not in vocabulary.get(word_class, {}):
            continue
        if document_frequency[normalized] < 2 or sentence_stems[normalized[:5]] > 1:
            continue  # terme non recurrent, ou repete dans la phrase (indice)
        idf = math.log((n_texts + 1) / (document_frequency[normalized] + 1)) + 1
        options_by_target.append((idf, position, match, word_class))
    for _, position, match, word_class in sorted(options_by_target, key=lambda x: (-x[0], x[1])):
        answer = match.group()
        before = text[: match.start()]
        previous = None
        if before.endswith(("'", "’")):
            previous = before[:-1].split()[-1] if before[:-1].split() else "l"
            previous = re.split(r"[^\w]", previous)[-1] or "l"
        elif position > 0:
            previous = matches[position - 1].group()
        pool = [
            surface
            for normalized, surface in vocabulary.get(word_class, {}).items()
            if normalized not in sentence_tokens
            and _compatible(answer, surface, word_class, previous)
        ]
        suffix = _normalize(answer)[-2:]
        pool.sort(key=lambda s: (
            _normalize(s)[-2:] != suffix,  # meme terminaison : meme categorie probable
            -related_counts[_normalize(s)],
            -document_frequency[_normalize(s)],
            s,
        ))
        if word_class == "minuscule":
            pool = [s for s in pool if _normalize(s)[-2:] == suffix]
        distractors: list[str] = []
        for surface in pool:
            if all(_normalize(surface)[:5] != _normalize(d)[:5] for d in distractors):
                distractors.append(surface)
            if len(distractors) == 3:
                break
        if len(distractors) == 3:
            stem = text[: match.start()] + BLANK + text[match.end() :]
            return {"answer": answer, "stem": stem, "distractors": distractors}
    return None


def generate_mcqs(passages: pd.DataFrame, limit: int = 120) -> pd.DataFrame:
    """Genere des QCM « texte a trou » repartis equitablement entre les supports.

    Pour chaque phrase propre, le terme recurrent le plus specifique (IDF dans
    le support) est masque. Les trois distracteurs sont des termes du meme
    support, de meme forme (classe, nombre, elision), absents de la phrase et
    frequents dans les passages les plus proches : aucune option ne se
    distingue par un mot repris de la question.
    """
    if len(passages) < 5:
        raise ValueError("Il faut au moins cinq passages pour construire les QCM.")
    passages = passages.reset_index(drop=True)
    texts = passages["text"].astype(str).tolist()
    matrix = _tfidf(max_features=12000).fit_transform(texts)
    rng = np.random.default_rng(RANDOM_STATE)

    per_document: dict[str, list[dict[str, Any]]] = {}
    for document, group in passages.groupby("source_doc", sort=True):
        indices = group.index.to_numpy()
        doc_texts = [texts[i] for i in indices]
        vocabulary, document_frequency = _document_vocabulary(doc_texts)
        boilerplate = _boilerplate_ngrams(doc_texts, group["page"].astype(int).tolist())
        similarities = cosine_similarity(matrix[indices])
        token_sets = [set(_tokens(text)) for text in doc_texts]
        doc_candidates = []
        for local_index in rng.permutation(len(indices)):
            global_index = int(indices[local_index])
            text = texts[global_index]
            if not _is_clean_sentence(text, boilerplate):
                continue
            neighbours = [j for j in np.argsort(similarities[local_index])[::-1] if j != local_index][:20]
            related_counts = Counter(token for j in neighbours for token in token_sets[j])
            cloze = _build_cloze(text, vocabulary, document_frequency, len(doc_texts), related_counts)
            if cloze is None:
                continue
            options = [cloze["answer"], *cloze["distractors"]]
            order = np.random.default_rng(RANDOM_STATE + global_index).permutation(4)
            shuffled = [options[k] for k in order]
            row = passages.iloc[global_index]
            doc_candidates.append(
                {
                    "question_id": f"Q{global_index + 1:04d}",
                    "source_doc": document,
                    "source_page": int(row["page"]),
                    "passage_id": row.get("passage_id", ""),
                    "evidence": text,
                    "topic": cloze["answer"],
                    "question": (
                        "Selon le support, quel terme complète correctement la phrase "
                        f"suivante : « {cloze['stem']} » ?"
                    ),
                    "options": json.dumps(shuffled, ensure_ascii=False),
                    "answer": cloze["answer"],
                    "correct_index": int(np.flatnonzero(order == 0)[0]),
                    "generation_method": "extractif_tfidf_texte_a_trou",
                }
            )
        per_document[document] = doc_candidates

    # Tourniquet entre supports : chaque support contribue autant que possible.
    candidates: list[dict[str, Any]] = []
    queues = {document: list(items) for document, items in per_document.items()}
    while len(candidates) < limit and any(queues.values()):
        for document in sorted(queues):
            if queues[document] and len(candidates) < limit:
                candidates.append(queues[document].pop(0))
    if not candidates:
        raise ValueError(
            "Aucun QCM n'a pu etre genere. Verifiez la qualite du texte extrait "
            "et la presence de suffisamment de passages par support."
        )
    frame = pd.DataFrame.from_records(candidates)
    return frame.sort_values(["source_doc", "source_page", "question_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Validation par question-reponse
# ---------------------------------------------------------------------------

def build_context(
    row: Any,
    passages: pd.DataFrame,
    max_chars: int = MAX_CONTEXT_CHARS,
    scope: str = "page",
) -> str:
    """Contexte naturel d'une question, dans l'ordre du document.

    scope="page" : la page de la question, puis les pages voisines tant que
    max_chars le permet (contexte court, pour Gemini). scope="document" : tout
    le support (pour le QA local, qui recupere lui-meme la bonne phrase).
    Dans les deux cas la phrase source n'est pas mise en tete et la reponse de
    reference n'est jamais ajoutee a part.
    """
    document = passages.loc[passages["source_doc"] == row.source_doc]
    if scope == "document":
        return "\n".join(document.sort_values("page", kind="stable")["text"].astype(str).str.strip())
    if scope != "page":
        raise ValueError("scope doit etre 'page' ou 'document'.")
    page = int(row.source_page)
    selected: list[tuple[int, int, str]] = []
    total = 0
    for priority, page_number in enumerate([page, page - 1, page + 1]):
        for position, text in document.loc[document["page"] == page_number, "text"].astype(str).items():
            if priority > 0 and total + len(text) + 1 > max_chars:
                continue
            selected.append((page_number, int(position), text.strip()))
            total += len(text) + 1
    return "\n".join(text for _, _, text in sorted(selected) if text)


def _cloze_parts(question: str) -> tuple[str, str] | None:
    match = re.search(r"«\s*(.*)\s*»", str(question), flags=re.S)
    stem = match.group(1) if match else str(question)
    if BLANK not in stem:
        return None
    left, right = stem.split(BLANK, 1)
    return left, right


def _context_sentences(context: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", str(context))
    return [part.strip() for part in parts if len(part.strip()) >= 20]


def _align_blank(left: str, right: str, sentence: str, max_span: int = 4) -> str | None:
    """Retrouve dans une phrase le segment situe entre le contexte gauche et droit."""
    left_tokens = _tokens(left)[-ALIGNMENT_WINDOW:]
    right_tokens = _tokens(right)[:ALIGNMENT_WINDOW]
    words = _words(sentence)
    tokens = [_normalize(match.group()) for match in words]
    for start in range(len(left_tokens), len(tokens) + 1):
        if tokens[start - len(left_tokens) : start] != left_tokens:
            continue
        ends = range(start + 1, min(start + max_span, len(tokens)) + 1)
        for end in ends:
            if not right_tokens or tokens[end : end + len(right_tokens)] == right_tokens:
                if not right_tokens and end != start + 1:
                    continue
                return sentence[words[start].start() : words[end - 1].end()]
    return None


def supported_options(question: str, options: list[str], context: str) -> list[int]:
    """Options qui completent le trou mot pour mot quelque part dans le contexte.

    Une option est etayee si « contexte gauche + option + contexte droit »
    (fenetre de trois mots de chaque cote) apparait dans le contexte. Plusieurs
    options etayees signalent une question ambigue.
    """
    parts = _cloze_parts(question)
    if parts is None:
        return []
    left_tokens = _tokens(parts[0])[-ALIGNMENT_WINDOW:]
    right_tokens = _tokens(parts[1])[:ALIGNMENT_WINDOW]
    context_tokens = " " + " ".join(_tokens(context)) + " "
    supported = []
    for index, option in enumerate(options):
        pattern = " " + " ".join([*left_tokens, *_tokens(option), *right_tokens]) + " "
        if _tokens(option) and pattern in context_tokens:
            supported.append(index)
    return supported


class LocalExtractiveQAModel:
    """QA local : recuperation TF-IDF de la phrase, puis extraction du segment du trou.

    Pour une question sans trou, renvoie la phrase la plus proche (comportement
    de la premiere version).
    """

    def __call__(self, question: str, context: str) -> dict[str, Any]:
        sentences = _context_sentences(context)
        if not sentences:
            return {"answer": "", "score": 0.0}
        parts = _cloze_parts(question)
        query = " ".join(parts) if parts else str(question)
        try:
            matrix = _tfidf().fit_transform([query] + sentences)
        except ValueError:
            return {"answer": "", "score": 0.0}
        scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        ranking = np.argsort(scores)[::-1]
        if parts is None:
            best = int(ranking[0])
            return {"answer": sentences[best], "score": float(scores[best])}
        for index in ranking[:3]:
            span = _align_blank(parts[0], parts[1], sentences[int(index)])
            if span:
                return {"answer": span, "score": float(scores[int(index)])}
        return {"answer": "", "score": 0.0}


def load_qa_model(
    backend: str = "local",
    model_name: str = "illuin/camembert-base-fquad",
):
    """Charge le QA lexical local ou, sur demande, le modele neuronal CamemBERT."""
    if backend == "local":
        return LocalExtractiveQAModel()
    if backend != "camembert":
        raise ValueError("backend doit etre 'local' ou 'camembert'.")
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "Le backend CamemBERT requiert transformers et torch. "
            "Installez requirements-camembert.txt."
        ) from exc
    return pipeline(
        "question-answering",
        model=model_name,
        tokenizer=model_name,
        device=-1,
        token=False,
    )


def _match_score(option: str, answer: str) -> float:
    """Recouvrement de mots (tous les mots, accents ignores) entre option et reponse."""
    option_tokens, answer_tokens = set(_tokens(option)), set(_tokens(answer))
    if not option_tokens or not answer_tokens:
        return 0.0
    overlap = len(option_tokens & answer_tokens)
    if not overlap:
        return 0.0
    precision, recall = overlap / len(option_tokens), overlap / len(answer_tokens)
    return 2 * precision * recall / (precision + recall)


def validate_mcqs_with_qa(
    candidates: pd.DataFrame,
    passages: pd.DataFrame,
    qa_model: Any,
    min_model_confidence: float = 0.2,
    min_option_match: float = 0.5,
    context_scope: str = "document",
) -> pd.DataFrame:
    """Valide chaque QCM avec un modele QA qui ne voit que la question et le support.

    Par defaut le contexte est le support entier : une option qui complete le
    trou ailleurs dans le cours (ex. « plan logique » et « plan physique »)
    rend la question ambigue.

    - repondable : le modele extrait un segment avec une confiance suffisante ;
    - correcte : ce segment correspond a l'option de reference ;
    - unique : une seule option complete le trou d'apres le contexte.
    """
    results: list[dict[str, Any]] = []
    for row in candidates.itertuples(index=False):
        options = json.loads(row.options) if isinstance(row.options, str) else list(row.options)
        context = build_context(row, passages, scope=context_scope)
        if context:
            prediction = qa_model(question=str(row.question), context=context)
            answer = str(prediction.get("answer", "")).strip()
            confidence = float(prediction.get("score", 0.0))
        else:
            answer, confidence = "", 0.0
        scores = [_match_score(option, answer) for option in options]
        best = max(scores, default=0.0)
        predicted_index = int(np.argmax(scores)) if best >= min_option_match else -1
        supported = supported_options(str(row.question), options, context)
        answerable = bool(answer) and confidence >= min_model_confidence
        unique = len(supported) == 1
        correct = predicted_index == int(row.correct_index) and supported == [int(row.correct_index)]
        accepted = answerable and unique and correct
        reasons = []
        if not answerable:
            reasons.append("question_non_etayee_par_le_modele_QA")
        if not unique:
            reasons.append(
                "aucune_option_etayee" if not supported else "plusieurs_options_etayees"
            )
        if not correct:
            reasons.append("option_QA_differente_de_la_reponse_reference")
        results.append(
            {
                "question_id": row.question_id,
                "qa_evidence": answer,
                "qa_model_confidence": confidence,
                "qa_predicted_index": predicted_index,
                "qa_predicted_answer": options[predicted_index] if predicted_index >= 0 else "",
                "qa_option_match": best,
                "qa_supported_option_indices": json.dumps(supported),
                "qa_answerable": answerable,
                "qa_unique": unique,
                "qa_correct": correct,
                "accepted": accepted,
                "rejection_reason": ";".join(reasons),
            }
        )
    return candidates.merge(pd.DataFrame(results), on="question_id", validate="one_to_one")


def make_filter_challenges(candidates: pd.DataFrame, count: int = 12) -> pd.DataFrame:
    """Construit des controles que tout validateur fiable doit rejeter.

    - doublon_de_la_reponse : un distracteur devient une variante typographique
      de la bonne reponse (controle de base) ;
    - reponse_retiree : la bonne reponse est remplacee par un terme d'une autre
      question du meme support ; plus aucune option n'est correcte ;
    - question_hors_support : la question et les options d'un autre support sont
      posees avec le contexte de cette page.
    """
    rows = list(candidates.itertuples(index=False))
    by_document: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        by_document[row.source_doc].append(row)
    sample: list[Any] = []
    queues = {document: list(items) for document, items in sorted(by_document.items())}
    while len(sample) < min(count, len(rows)) and any(queues.values()):
        for document in sorted(queues):
            if queues[document] and len(sample) < count:
                sample.append(queues[document].pop(0))

    challenges: list[dict[str, Any]] = []
    for row in sample:
        options = json.loads(row.options) if isinstance(row.options, str) else list(row.options)
        correct = int(row.correct_index)
        base = row._asdict()

        duplicated = list(options)
        duplicated[(correct + 1) % 4] = options[correct].upper()
        challenges.append({**base, "question_id": f"{row.question_id}_DUP",
                           "options": json.dumps(duplicated, ensure_ascii=False),
                           "challenge_type": "doublon_de_la_reponse"})

        used = {_normalize(option) for option in options}
        replacement = next(
            (other.answer for other in by_document[row.source_doc]
             if _normalize(other.answer) not in used),
            None,
        )
        if replacement is not None:
            removed = list(options)
            removed[correct] = replacement
            challenges.append({**base, "question_id": f"{row.question_id}_RET",
                               "options": json.dumps(removed, ensure_ascii=False),
                               "answer": replacement,
                               "challenge_type": "reponse_retiree"})

        foreign = next((other for other in rows if other.source_doc != row.source_doc), None)
        if foreign is not None:
            challenges.append({**base, "question_id": f"{row.question_id}_HORS",
                               "question": foreign.question,
                               "options": foreign.options,
                               "answer": foreign.answer,
                               "correct_index": int(foreign.correct_index),
                               "challenge_type": "question_hors_support"})
    return pd.DataFrame.from_records(challenges)


def cohen_kappa_from_review(
    reviews: pd.DataFrame, evaluator_a: str, evaluator_b: str, metric: str
) -> float:
    """Calcule le kappa de Cohen sur les notes completes de deux evaluateurs."""
    from sklearn.metrics import cohen_kappa_score

    columns = [evaluator_a, evaluator_b]
    if any(column not in reviews.columns for column in columns):
        raise KeyError(f"Colonnes d'evaluateurs absentes: {columns}")
    paired = reviews[columns].dropna()
    if paired.empty:
        raise ValueError(f"Aucune note commune renseignee pour {metric}.")
    return float(cohen_kappa_score(paired[evaluator_a], paired[evaluator_b]))

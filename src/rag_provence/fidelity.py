"""Relecture manuelle de fidélité.

Prépare un fichier Markdown que l'auteur remplit à la main (trois champs oui ou
non par réponse), puis compte les verdicts saisis. Aucun modèle ne juge.
"""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_provence.config import Settings
from rag_provence.evaluation import EvalQuestion
from rag_provence.passages import Passage
from rag_provence.pipeline import Answer, Rag

# Tirage de 20 réponses parmi les questions avec réponse.
SAMPLE_SIZE = 20
# Valeur de départ, consignée dans le fichier ; même valeur que la graine de génération.
DEFAULT_DRAW_SEED = 42

VERDICT_LABELS = (
    "Fidèle aux sources citées",
    "Sources citées correctes",
    "Répond à la question",
)
_ANSWERABLE_HEADING = "Questions avec réponse (tirées au sort)"
_UNANSWERABLE_HEADING = "Questions sans réponse"
_VERDICT_LINE = re.compile(r"^- (" + "|".join(VERDICT_LABELS) + r") :(.*)$")


def draw_sample(
    questions: Sequence[EvalQuestion], size: int, seed: int
) -> list[EvalQuestion]:
    """Tire `size` questions avec réponse à graine fixe, rendues dans l'ordre des identifiants."""
    answerable = sorted(
        (q for q in questions if q.reference_page_ids is not None), key=lambda q: q.id
    )
    if size > len(answerable):
        raise ValueError(
            f"{size} réponses demandées, mais le Jeu d'évaluation n'a que "
            f"{len(answerable)} questions avec réponse"
        )
    drawn = random.Random(seed).sample(answerable, size)
    return sorted(drawn, key=lambda q: q.id)


def build_review(
    rag: Rag,
    questions: Sequence[EvalQuestion],
    settings: Settings,
    models: dict[str, dict[str, str | None]],
    size: int = SAMPLE_SIZE,
    seed: int = DEFAULT_DRAW_SEED,
    source: str = "",
) -> str:
    """Fichier de relecture : réponses tirées, Questions sans réponse, champs vides."""
    drawn = draw_sample(questions, size, seed)
    unanswerable = sorted(
        (q for q in questions if q.reference_page_ids is None), key=lambda q: q.id
    )
    lines = [
        "# Relecture de fidélité",
        "",
        "Fichier à remplir à la main. Pour chaque réponse, écrire `oui` ou "
        "`non` après les trois deux-points des champs de verdict, sans rien d'autre. "
        "Les citations en retrait (`>`) reprennent le texte tel que généré.",
        "",
        f"- Graine du tirage : {seed}",
        f"- Jeu d'évaluation : {source}",
        f"- Réponses tirées : {len(drawn)} sur "
        f"{sum(1 for q in questions if q.reference_page_ids is not None)} "
        "questions avec réponse",
        f"- Questions sans réponse : {len(unanswerable)}",
        f"- Température : {settings.llm_temperature}",
        f"- Graine de génération : {settings.llm_seed}",
        f"- Modèle de génération : {_model(models['llm'])}",
        f"- Modèle d'embeddings : {_model(models['embeddings'])}",
        f"- Reranker : {_model(models['reranker'])}",
        "",
        f"## {_ANSWERABLE_HEADING}",
    ]
    for question in drawn:
        lines += _entry(question, *rag.ask_with_passages(question.text))
    lines += ["", f"## {_UNANSWERABLE_HEADING}"]
    for question in unanswerable:
        lines += _entry(question, *rag.ask_with_passages(question.text))
    return "\n".join(lines) + "\n"


def _model(info: dict[str, str | None]) -> str:
    detail = info.get("digest") or info.get("revision")
    return f"{info['nom']} ({detail})" if detail else str(info["nom"])


def _quote(text: str) -> list[str]:
    return [f"> {line}".rstrip() for line in text.splitlines()] or [">"]


def _entry(
    question: EvalQuestion, answer: Answer, passages: Sequence[Passage]
) -> list[str]:
    lines = [
        "",
        f"### {question.id}",
        "",
        f"**Question** : {question.text}",
        "",
        "**Réponse** :",
        "",
        *_quote(answer.text),
        "",
        "**Sources citées** :",
        "",
    ]
    if answer.sources:
        lines += [
            f"- [{s.number}] {s.article_title} > {s.section_title} "
            f"(révision {s.revision_id}) {s.permalink}"
            for s in answer.sources
        ]
    else:
        lines.append("- aucune")
    lines += ["", "**Passages fournis** :"]
    if not passages:
        lines += ["", "(aucun)"]
    for number, passage in enumerate(passages, start=1):
        lines += [
            "",
            f"#### [{number}] {passage.article_title} > {passage.section_title}",
            "",
            *_quote(passage.text),
        ]
    lines += ["", "**Verdicts** (oui ou non) :", ""]
    lines += [f"- {label} :" for label in VERDICT_LABELS]
    return lines


@dataclass(frozen=True)
class GroupCount:
    """Comptes bruts d'un groupe de questions."""

    heading: str
    questions: int
    yes: dict[str, int]
    unfilled: dict[str, int]


def count_verdicts(text: str) -> list[GroupCount]:
    """Compte les `oui` par verdict et par groupe, sans pourcentage.

    Un champ vide est compté comme non renseigné. Une valeur autre que oui ou
    non lève une `ValueError` qui nomme la question.
    """
    groups: list[GroupCount] = []
    heading = ""
    current_id = ""
    for line in text.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            groups.append(
                GroupCount(heading, 0, dict.fromkeys(VERDICT_LABELS, 0),
                           dict.fromkeys(VERDICT_LABELS, 0))
            )
        elif line.startswith("### ") and groups:
            current_id = line[4:].strip()
            last = groups[-1]
            groups[-1] = GroupCount(last.heading, last.questions + 1, last.yes, last.unfilled)
        else:
            match = _VERDICT_LINE.match(line)
            if match is None or not groups:
                continue
            label, raw = match.group(1), match.group(2).strip().lower()
            if raw == "oui":
                groups[-1].yes[label] += 1
            elif raw == "":
                groups[-1].unfilled[label] += 1
            elif raw != "non":
                raise ValueError(
                    f"{current_id} : valeur « {raw} » pour « {label} », "
                    "attendu oui ou non"
                )
    return groups


def format_counts(groups: Sequence[GroupCount]) -> str:
    """Comptes bruts, par exemple « 17 sur 20 », sans pourcentage."""
    lines: list[str] = []
    for group in groups:
        lines.append(f"{group.heading} : {group.questions}")
        for label in VERDICT_LABELS:
            line = f"  {label[0].lower() + label[1:]} : {group.yes[label]} sur {group.questions}"
            if group.unfilled[label]:
                line += f" ({group.unfilled[label]} non renseignés)"
            lines.append(line)
    return "\n".join(lines)

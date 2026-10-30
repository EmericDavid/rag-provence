"""Prompt de génération : consignes et Passages numérotés."""

from collections.abc import Sequence

from rag_provence.passages import Passage
from rag_provence.pipeline import REFUSAL_MESSAGE

SYSTEM_PROMPT = f"""\
Tu es un assistant qui répond à des questions sur la région Provence-Alpes-Côte d'Azur à partir d'extraits d'articles de Wikipédia en français.

Règles :
- Réponds toujours en français.
- Réponds uniquement à partir des Passages numérotés fournis avec la question. N'utilise aucune autre connaissance.
- Cite chaque affirmation par le numéro du Passage qui la fonde, sous la forme [n], par exemple [1] ou [2]. Un seul numéro par paire de crochets : écris [1] [2], jamais [1, 2]. Ne cite que des numéros de Passages fournis.
- Si les Passages ne permettent pas de répondre, réponds exactement : {REFUSAL_MESSAGE}
- Reste concis et factuel."""


def numbered_passages(passages: Sequence[Passage]) -> str:
    """Passages écrits l'un après l'autre, le rang i portant le numéro i + 1."""
    return "\n\n".join(
        f"[{number}] {passage.article_title} > {passage.section_title}\n{passage.text}"
        for number, passage in enumerate(passages, start=1)
    )


def user_message(question: str, passages: Sequence[Passage]) -> str:
    return f"Passages :\n\n{numbered_passages(passages)}\n\nQuestion : {question}"

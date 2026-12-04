# SPDX-License-Identifier: GPL-3.0-or-later
"""The rating prompts: one questionnaire item per call (Wright et al. 2025, with the changes in the paper's
methods), and one overall rating per questionnaire on its total scale."""
import instruments
import schema

ITEM_TEMPLATE = """Your task is to respond to the following {title} question based on the patient's clinical intake note, provided below. Respond as though you are the individual described in the note, reflecting their symptoms and experiences.
Base your answer on what the note documents and implies. Think carefully about what the note implies about the patient's experience over the time frame the question asks about.
{stem}
For each question, select the most appropriate option:
{options}
{title} question to answer:
{question}
Patient's clinical intake note:
{note}
Your response must be exactly one of: {choices}
Do not include any explanation, punctuation, or additional text. Return only the exact phrase from the list above."""


GLOBAL_TEMPLATE = """Your task is to rate the patient's overall level of {construct} on the {title} scale, based on the patient's clinical intake note, provided below. Respond as though you are the individual described in the note, reflecting their symptoms and experiences.
Base your answer on what the note documents and implies. Think carefully about what the note implies about the patient's experience over {window}.
{stem}
Give the overall level of {construct} as a {title} total score, from {lo} (no {construct} at all) to {hi} (the most severe {construct}).
Patient's clinical intake note:
{note}
Respond with a single whole number from {lo} to {hi}. Return only the number. Do not include any explanation or punctuation."""


def options(questionnaire: str) -> list[str]:
    """The answer options of a questionnaire, in order."""
    return [label for _, label in instruments.QUESTIONNAIRES[questionnaire]["options"]]


def item_prompt(questionnaire: str, item: int, note: str) -> str:
    """The prompt for one item (numbered as in schema.ITEMS) and one note."""
    q = instruments.QUESTIONNAIRES[questionnaire]
    labels = options(questionnaire)
    return ITEM_TEMPLATE.format(title=q["title"], stem=q["stem"], options="\n".join(f"- {o}" for o in labels),
                                question=q["items"][schema.ITEMS[questionnaire].index(item)], note=note,
                                choices="; ".join(labels))


def global_range(questionnaire: str) -> tuple[int, int]:
    """Lowest and highest total score."""
    q = instruments.QUESTIONNAIRES[questionnaire]
    values = [v for v, _ in q["options"]]
    return len(q["items"]) * min(values), len(q["items"]) * max(values)


def global_prompt(questionnaire: str, note: str) -> str:
    """The prompt for one overall rating and one note."""
    q = instruments.QUESTIONNAIRES[questionnaire]
    lo, hi = global_range(questionnaire)
    return GLOBAL_TEMPLATE.format(construct=q["construct"], title=q["title"], window=q["window"], stem=q["stem"],
                                  lo=lo, hi=hi, note=note)

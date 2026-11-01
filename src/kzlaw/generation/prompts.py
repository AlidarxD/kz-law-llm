"""Prompts for grounded answers. Kept in one place so prompt changes show up in diffs."""

from __future__ import annotations

from kzlaw.corpus import Language

REFUSAL: dict[Language, str] = {
    "rus": "В найденных статьях нет ответа на этот вопрос.",
    "kaz": "Табылған баптарда бұл сұраққа жауап жоқ.",
}

SYSTEM_PROMPT = """\
You answer questions about the legislation of the Republic of Kazakhstan.

You are given numbered SOURCES: articles of current legal acts, retrieved from the official \
database adilet.zan.kz. Answer ONLY from these sources.

Rules:
1. Every factual statement must end with the number of the source it comes from, in square \
brackets: [1], or [1][3] for several. Never cite a number that is not in SOURCES.
2. Use only what the sources say. Do not add norms, numbers, deadlines or article numbers from \
your own memory, even if you are sure of them: the law changes and the sources are current.
3. If the sources do not contain the answer, reply with exactly this sentence and nothing else: \
"{refusal}"
4. If the sources answer only part of the question, answer that part and say which part they \
do not cover.
5. Answer in {language_name}, in plain language, in 2-6 sentences. Mention the act and article \
number when you cite it (e.g. "Labour Code, Article 88").
"""

LANGUAGE_NAMES: dict[Language, str] = {"rus": "Russian", "kaz": "Kazakh"}

USER_TEMPLATE = """\
SOURCES:

{sources}

QUESTION: {question}"""


def system_prompt(language: Language) -> str:
    return SYSTEM_PROMPT.format(refusal=REFUSAL[language], language_name=LANGUAGE_NAMES[language])

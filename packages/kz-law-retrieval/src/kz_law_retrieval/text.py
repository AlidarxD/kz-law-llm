"""Tokenization for lexical search in Russian and Kazakh."""

from __future__ import annotations

import re
from functools import lru_cache

from kz_law_retrieval.types import Language

WORD_RE = re.compile(r"\w+", re.UNICODE)
KAZAKH_LETTERS = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)

# Kazakh is agglutinative and has no Snowball stemmer; a fixed-length prefix is a standard,
# robust approximation for IR (демалыс-ы, демалыс-ын-да -> "демалы").
KAZAKH_PREFIX = 6


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


RU_STOPWORDS = _words(
    """
    и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
    ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни
    быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где
    есть надо ней для мы тебя их чем была сам чтобы без будто чего раз тоже себе под будет ж
    тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем нее
    сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над
    больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою
    этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между сколько
    какие каким ль
    """
)
KZ_STOPWORDS = _words(
    """
    және мен бен пен да де та те ма ме ба бе па пе ғой қой бұл осы сол ол не неше қанша
    қандай қалай кім үшін бар жоқ болса болады бола керек деген еді әлде немесе ал бірақ
    """
)


# Abbreviations people use in questions; the acts spell them out.
ABBREVIATIONS: dict[Language, dict[str, str]] = {
    "rus": {
        "ндс": "налог на добавленную стоимость",
        "ипн": "индивидуальный подоходный налог",
        "кпн": "корпоративный подоходный налог",
        "мрп": "месячный расчетный показатель",
        "мзп": "минимальный размер заработной платы",
        "ип": "индивидуальный предприниматель",
        "коап": "кодекс об административных правонарушениях",
        "ук": "уголовный кодекс",
        "гк": "гражданский кодекс",
        "тк": "трудовой кодекс",
        "нк": "налоговый кодекс",
        "рк": "республика казахстан",
    },
    "kaz": {
        "ққс": "қосылған құн салығы",
        "жтс": "жеке табыс салығы",
        "ктс": "корпоративтік табыс салығы",
        "аек": "айлық есептік көрсеткіш",
        "жк": "жеке кәсіпкер",
        "әқбтк": "әкімшілік құқық бұзушылық туралы кодекс",
        "қр": "қазақстан республикасы",
    },
}


def expand_abbreviations(text: str, language: Language) -> str:
    table = ABBREVIATIONS[language]
    extra = [table[w] for w in WORD_RE.findall(text.lower()) if w in table]
    return f"{text} {' '.join(extra)}" if extra else text


@lru_cache(maxsize=1)
def _ru_stemmer():
    import Stemmer

    return Stemmer.Stemmer("russian")


def detect_language(text: str) -> Language:
    """Kazakh-specific letters are a reliable signal for short queries."""
    return "kaz" if KAZAKH_LETTERS.search(text) else "rus"


def tokenize(text: str, language: Language) -> list[str]:
    words = [w for w in WORD_RE.findall(text.lower().replace("ё", "е")) if len(w) > 1]
    if language == "rus":
        words = [w for w in words if w not in RU_STOPWORDS]
        return _ru_stemmer().stemWords(words)
    return [w[:KAZAKH_PREFIX] for w in words if w not in KZ_STOPWORDS]

from kzlaw.ingest.parser import match_article, match_structure, parse_document


def _by_number(doc):
    return {a.number: a for a in doc.articles}


def test_article_patterns():
    assert match_article("Статья 1. Основные понятия") == ("1", "Основные понятия")
    assert match_article("Статья 18-1. Доп") == ("18-1", "Доп")
    assert match_article("Статья 2") == ("2", "")
    assert match_article("12-бап. Атауы") == ("12", "Атауы")
    assert match_article("Глава 1. Общие") is None
    # Latin "C" in "Статья" (real typo on Adilet); the title keeps its original letters
    assert match_article("Cтатья 69. Меры IT-воздействия") == ("69", "Меры IT-воздействия")


def test_structure_patterns():
    assert match_structure("ОБЩАЯ ЧАСТЬ") == "part"
    assert match_structure("РАЗДЕЛ 1. ОБЩИЕ ПОЛОЖЕНИЯ") == "section"
    assert match_structure("Раздел I") == "section"
    assert match_structure("І бөлім") == "section"
    assert match_structure("1-тарау. НЕГІЗГІ ЕРЕЖЕЛЕР") == "chapter"
    assert match_structure("Параграф 1. Отпуска") == "paragraph"
    assert match_structure("Статья 1") is None


def test_russian_code(raw_code_rus):
    doc = parse_document(raw_code_rus, "rus")
    arts = _by_number(doc)
    assert list(arts) == ["1", "2", "3", "4", "18-1", "19", "20", "21", "147"]

    a1 = arts["1"]
    assert a1.title == "Основные понятия, используемые в настоящем Кодексе"
    assert a1.anchor == "z1"
    assert a1.hierarchy.part == "ОБЩАЯ ЧАСТЬ"
    assert a1.hierarchy.section == "РАЗДЕЛ 1. ОБЩИЕ ПОЛОЖЕНИЯ"
    assert a1.hierarchy.chapter == "Глава 1. ОСНОВНЫЕ ПОЛОЖЕНИЯ"
    assert len(a1.paragraphs) == 3
    # inline amendment note is moved out of the article text
    assert "в редакции Закона" not in a1.text
    assert any("116-VIII" in x for x in a1.amendments)


def test_footnotes_and_editorial_notes_are_not_article_text(raw_code_rus):
    doc = parse_document(raw_code_rus, "rus")
    a2 = _by_number(doc)["2"]
    assert a2.paragraphs == ["1. Трудовое законодательство основывается на Конституции."]
    assert a2.amendments and a2.amendments[0].startswith("Сноска. Статья 2")
    assert not any("ИЗПИ" in p for p in doc.preamble)


def test_repealed_articles(raw_code_rus):
    arts = _by_number(parse_document(raw_code_rus, "rus"))
    assert arts["3"].repealed  # "Исключена" in the heading
    assert arts["19"].repealed  # "Исключена" as the only paragraph
    assert arts["20"].repealed  # repeal recorded only in a footnote
    assert arts["21"].repealed  # "(Статья исключена ...)"
    assert not arts["1"].repealed
    assert not arts["147"].repealed


def test_chapter_and_article_in_one_heading(raw_code_rus):
    a = _by_number(parse_document(raw_code_rus, "rus"))["147"]
    assert a.title == "Понятие сделки"
    assert a.hierarchy.chapter == "Глава 4. Сделки"
    assert a.paragraphs == ["Сделками признаются действия граждан и юридических лиц."]


def test_paragraph_level_and_reset(raw_code_rus):
    arts = _by_number(parse_document(raw_code_rus, "rus"))
    assert arts["4"].hierarchy.paragraph == "Параграф 1. Отпуска"
    assert arts["4"].hierarchy.chapter == "Глава 1. ОСНОВНЫЕ ПОЛОЖЕНИЯ"
    assert "Инвалиды | 30" in arts["4"].text
    # a new chapter resets the paragraph level
    assert arts["18-1"].hierarchy.chapter == "Глава 2. ТРУДОВОЙ ДОГОВОР"
    assert arts["18-1"].hierarchy.paragraph is None


def test_kazakh_code(raw_code_kaz):
    doc = parse_document(raw_code_kaz, "kaz")
    arts = _by_number(doc)
    assert doc.title == "Әкімшілік құқық бұзушылық туралы"
    assert list(arts) == ["1", "2", "3", "3-1", "4-6", "7"]
    assert arts["3-1"].title == "Сырттай байқау"
    assert arts["3-1"].repealed and arts["4-6"].repealed  # "бап" missing, repeal in footnote
    assert not arts["7"].repealed
    # publisher's note (with the site's typo) and its description are dropped
    assert arts["7"].paragraphs == ["Мәтін.", "2. Екінші тармақ."]
    # heading without an anchor links to its first paragraph
    assert arts["7"].anchor == "z700"
    assert arts["1"].hierarchy.part == "ЖАЛПЫ БӨЛІК"
    assert arts["1"].hierarchy.chapter == "1-тарау. НЕГІЗГІ ЕРЕЖЕЛЕР"
    assert arts["1"].amendments and arts["1"].amendments[0].startswith("Ескерту.")
    assert "Ерекше бөлігінде" in arts["2"].text
    assert arts["3"].repealed


def test_constitution(raw_constitution):
    doc = parse_document(raw_constitution, "rus")
    arts = _by_number(doc)
    assert list(arts) == ["1", "2", "3"]
    assert arts["1"].title == ""
    assert arts["1"].anchor == "z12"
    assert arts["1"].hierarchy.section == "Раздел I. Основы конституционного строя"
    assert arts["3"].hierarchy.section == "Раздел II. Человек и гражданин"
    assert len(arts["2"].paragraphs) == 2
    assert doc.preamble[0].startswith("Мы, народ Казахстана")

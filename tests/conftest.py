from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def make_raw(name: str, ngr: str, title_ru: str, title_kz: str = "") -> dict:
    return {
        "group_number": ngr,
        "title_ru": title_ru,
        "title_kz": title_kz,
        "official_name": "",
        "status": "upd",
        "text_content": (FIXTURES / name).read_text(encoding="utf-8"),
    }


@pytest.fixture
def raw_code_rus() -> dict:
    return make_raw("code_rus.html", "K1500000414", "Трудовой кодекс Республики Казахстан")


@pytest.fixture
def raw_code_kaz() -> dict:
    return make_raw("code_kaz.html", "K1400000235", "", "Әкімшілік құқық бұзушылық туралы")


@pytest.fixture
def raw_constitution() -> dict:
    return make_raw("constitution_rus.html", "K2600000000", "Конституция Республики Казахстан")

import json
import re
from pathlib import Path
from typing import Any

from natasha import Segmenter, NewsEmbedding, NewsNERTagger, Doc


INPUT_FILE = "input.json"
OUTPUT_FILE = "output.json"


segmenter = Segmenter()
emb = NewsEmbedding()
ner_tagger = NewsNERTagger(emb)


PERSON_REGEXES = [
    # Иванов Иван Иванович
    re.compile(
        r"\b[А-ЯЁ][а-яё]+(?:ов|ова|ев|ева|ин|ина|ский|ская|цкий|цкая)?\s+"
        r"[А-ЯЁ][а-яё]+\s+"
        r"[А-ЯЁ][а-яё]+(?:ич|на|вич|вна)\b"
    ),

    # Иванов Иван
    re.compile(
        r"\b[А-ЯЁ][а-яё]+(?:ов|ова|ев|ева|ин|ина|ский|ская|цкий|цкая)?\s+"
        r"[А-ЯЁ][а-яё]+\b"
    ),

    # Иванов И.И.
    re.compile(
        r"\b[А-ЯЁ][а-яё]+(?:ов|ова|ев|ева|ин|ина|ский|ская|цкий|цкая)?\s+"
        r"[А-ЯЁ]\.\s?[А-ЯЁ]\.\b"
    ),

    # И.И. Иванов
    re.compile(
        r"\b[А-ЯЁ]\.\s?[А-ЯЁ]\.\s?"
        r"[А-ЯЁ][а-яё]+(?:ов|ова|ев|ева|ин|ина|ский|ская|цкий|цкая)?\b"
    ),

    # Иванов Илья П.
    re.compile(
        r"\b[А-ЯЁ][а-яё]+(?:ов|ова|ев|ева|ин|ина|ский|ская|цкий|цкая)?\s+"
        r"[А-ЯЁ][а-яё]+\s+[А-ЯЁ]\.\b"
    ),

    # Иванов И.
    re.compile(
        r"\b[А-ЯЁ][а-яё]+(?:ов|ова|ев|ева|ин|ина|ский|ская|цкий|цкая)?\s+"
        r"[А-ЯЁ]\.\b"
    ),

    # Имя Фамилия
    re.compile(
        r"\b[А-ЯЁ][а-яё]+\s+"
        r"[А-ЯЁ][а-яё]+(?:ов|ова|ев|ева|ин|ина|ский|ская|цкий|цкая)\b"
    ),
]


REPLACEMENTS = [
    # Email
    (re.compile(r"[\w\.-]+@[\w\.-]+\.\w+"), "[EMAIL]"),

    # Telegram username
    (re.compile(r"(?<!\w)@[A-Za-z0-9_]{3,32}"), "[TELEGRAM]"),

    # Phone
    (re.compile(r"\+?\d[\d\s\-\(\)]{7,}\d"), "[PHONE]"),

    # IP
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),

    # Document/order numbers
    (re.compile(r"№\s*[\w\-\/]+"), "[DOC_NUMBER]"),

    # Dates: 24.04.2026
    (re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b"), "[DATE]"),

    # Dates: 8 июля 2026 года
    (re.compile(
        r"\b\d{1,2}\s+"
        r"(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)"
        r"\s+\d{4}\s*(года|г\.)?\b",
        re.IGNORECASE
    ), "[DATE]"),

    # URLs
    (re.compile(r"https?://\S+|www\.\S+"), "[URL]"),
]


SENSITIVE_KEYS = {
    "name", "first_name", "last_name", "middle_name", "surname",
    "full_name", "fio", "email", "phone", "mobile", "tel",
    "username", "login", "account", "account_name",
    "telegram", "tg", "instagram", "vk",
    "address", "passport", "inn", "snils",
    "ip", "token", "user_id"
}


def anonymize_persons_by_ner(text: str) -> str:
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_ner(ner_tagger)

    result = text

    for span in reversed(doc.spans):
        if span.type == "PER":
            result = result[:span.start] + "[PERSON]" + result[span.stop:]

    return result


def anonymize_text(text: str) -> str:
    text = anonymize_persons_by_ner(text)

    for pattern in PERSON_REGEXES:
        text = pattern.sub("[PERSON]", text)

    for pattern, replacement in REPLACEMENTS:
        text = pattern.sub(replacement, text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def anonymize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        result = {}

        for key, value in obj.items():
            normalized_key = key.lower().strip()

            if normalized_key in SENSITIVE_KEYS:
                result[key] = "[REDACTED]"
            else:
                result[key] = anonymize_json(value)

        return result

    if isinstance(obj, list):
        return [anonymize_json(item) for item in obj]

    if isinstance(obj, str):
        return anonymize_text(obj)

    return obj


def main() -> None:
    input_path = Path(INPUT_FILE)
    output_path = Path(OUTPUT_FILE)

    data = json.loads(input_path.read_text(encoding="utf-8"))
    anonymized_data = anonymize_json(data)

    output_path.write_text(
        json.dumps(anonymized_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"Готово: {output_path}")


if __name__ == "__main__":
    main()
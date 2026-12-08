"""Persian text normalization, especially number verbalization for correct TTS pronunciation."""

import re

_AR_SUBS = {
    "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "أ": "ا", "إ": "ا", "ؤ": "و",
    "ة": "ه", "ـ": "",  # tatweel
}

_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_DIGIT_MAP = {ord(d): str(i) for i, d in enumerate(_PERSIAN_DIGITS)}
_DIGIT_MAP.update({ord(d): str(i) for i, d in enumerate(_ARABIC_DIGITS)})

_YEKYAN = ["", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه"]
_DAHGAN = ["", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود"]
_DAH = ["ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده"]
_SADGAN = ["", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد"]
_SCALE = ["", "هزار", "میلیون", "میلیارد", "هزار میلیارد"]


def normalize_chars(text: str) -> str:
    for src, dst in _AR_SUBS.items():
        text = text.replace(src, dst)
    text = text.translate(_DIGIT_MAP)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)  # Arabic diacritics/tatweel marks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?([،؛؟!.:,;?!]) ?", r"\1 ", text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _three_digit_words(n: int) -> str:
    parts = []
    h, rem = divmod(n, 100)
    if h:
        parts.append(_SADGAN[h])
    if 10 <= rem < 20:
        parts.append(_DAH[rem - 10])
    else:
        d, y = divmod(rem, 10)
        if d:
            parts.append(_DAHGAN[d])
        if y:
            parts.append(_YEKYAN[y])
    return " و ".join(p for p in parts if p)


def int_to_words(n: int) -> str:
    if n == 0:
        return "صفر"
    if n < 0:
        return "منفی " + int_to_words(-n)
    groups = []
    idx = 0
    while n > 0:
        n, r = divmod(n, 1000)
        if r:
            w = _three_digit_words(r)
            if idx:
                w += " " + _SCALE[idx]
            groups.append(w)
        idx += 1
        if idx >= len(_SCALE):
            break
    return " و ".join(reversed(groups))


def digits_to_words(text: str) -> str:
    def repl_int(m):
        s = m.group(0)
        s = s.replace(",", "").replace("،", "")
        if len(s) > 15:
            return " ".join(int_to_words(int(d)) for d in s)
        return int_to_words(int(s))

    def repl_float(m):
        whole, frac = m.group(1), m.group(2)
        return f"{int_to_words(int(whole))} ممیز " + " ".join(int_to_words(int(d)) for d in frac)

    text = re.sub(r"(?<![\d])(\d+)[.,](\d{1,2})(?![\d])", repl_float, text)
    text = re.sub(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d+)(?!\d)", repl_int, text)
    return text


def normalize_for_tts(text: str) -> str:
    """Character-normalize and verbalize numbers so Piper reads them correctly."""
    text = normalize_chars(text)
    text = text.replace("٬", ",").replace("٫", ".")
    text = re.sub(r"\b(ن?می) (?=[آ-ی])", lambda m: m.group(1) + "\u200c", text)
    text = re.sub(r"([آ-ی]{2,}) ?ها\b", lambda m: m.group(1) + "\u200cها", text)
    text = re.sub(r"(?<=\d):\s?(?=\d{2})", " و ", text)
    text = re.sub(r"(?<=\d)/(?=\d)", " ", text)
    text = digits_to_words(text)
    text = text.replace("%", " درصد ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_diacritics(text: str) -> str:
    return re.sub(r"[\u064B-\u065F\u0670]", "", text)

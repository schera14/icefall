# Copyright 2026  (ktelspeech recipe authors)
# Licensed under the Apache License, Version 2.0 (the "License")
"""
Deterministic 6-stage Korean ASR transcript normalizer and validator for
AIHub telephony / call-center datasets (AIHub 100 상담 음성, AIHub 571 저음질 전화망).

Handles real-world human transcription corruptions including:
- Mixed or mismatched dual-transcription brackets: [hi]/(하이), (hi)/[하이], [hi)/(하이]
- Dual transcriptions containing internal slashes: (A/S)/(에이에스), (1/2)/(이분의 일)
- Missing single or outer brackets / spaced slashes:
    hi) / (하이), (hi / (하이), (hi) / 하이), (hi) / (하이, (hi/하이), hi/(하이), (hi)/하이
- Reversed dual transcriptions: (에이알에스)/(ARS), (백 프로)/(100%)
- Malformed ETRI noise markers: o/, /o, / o, o /, o/네, 네/b, (o/), and slash-omitted
  standalone lowercase o, b, l, n
- Unintelligible speech Drop triggers: u/, /u, / u, u /, u/네, standalone lowercase u, [청취불능]
- Conservative Drop of unpaired general English words in phonetic mode (e.g. standalone [hi]),
  unbalanced half-deleted brackets, PII masking (<이름>, ***, 김*수, OOO), standalone Jamo (ㅋㅋ),
  and strict final regex gate verification.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TranscriptMode = str  # "phonetic" | "orthographic"

# ---------------------------------------------------------------------------
# Final validation, used by stage 6 and on the written manifests
# ---------------------------------------------------------------------------
# Only . , ? ! are kept, glued to the preceding word ("네, 그래요?"), at most one mark per word.
FINAL_PHONETIC_RE = re.compile(r"^[가-힣]+[.,?!]?(?: [가-힣]+[.,?!]?)*$")
FINAL_ORTHOGRAPHIC_RE = re.compile(
    r"^[가-힣A-Za-z0-9]+[.,?!]?(?: [가-힣A-Za-z0-9]+[.,?!]?)*$"
)

# Explicit residual corruption patterns that must NEVER appear in valid output
FORBIDDEN_RESIDUAL_RE = re.compile(
    r"[/\(\)\[\]\{\}<>\+\*~:;\"'`\\|@#$%^&=_]"
    r"|[ㄱ-ㅎㅏ-ㅣ]"
    r"|\s{2,}"
    r"|^\s|\s$"  # leading or trailing space
)

STANDALONE_JAMO_RE = re.compile(r"[ㄱ-ㅎㅏ-ㅣ]")
HANGUL_SYLLABLE_RE = re.compile(r"[가-힣]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
UNBALANCED_BRACKET_RE = re.compile(r"[\(\)\[\]\{\}<>]")

# Full-width -> Half-width ASCII folding table
_FULLWIDTH_MAP = str.maketrans(
    {
        "（": "(",
        "）": ")",
        "［": "[",
        "］": "]",
        "｛": "{",
        "｝": "}",
        "＜": "<",
        "＞": ">",
        "／": "/",
        "＋": "+",
        "＊": "*",
        "％": "%",
        "～": "~",
        "，": ",",
        "．": ".",
        "？": "?",
        "！": "!",
        "：": ":",
        "；": ";",
        "－": "-",
        "＿": "_",
        "＆": "&",
        "＄": "$",
        "　": " ",
        **{chr(0xFF10 + i): chr(0x30 + i) for i in range(10)},  # ０-９
        **{chr(0xFF21 + i): chr(0x41 + i) for i in range(26)},  # Ａ-Ｚ
        **{chr(0xFF41 + i): chr(0x61 + i) for i in range(26)},  # ａ-ｚ
    }
)

_INVISIBLE_CHARS_RE = re.compile(
    r"[\ufeff\u200b\u200c\u200d\u00ad\x00-\x08\x0b\x0c\x0e-\x1f]"
)
_WHITESPACE_CHARS_RE = re.compile(r"[\r\n\t\u00a0]+")

# ---------------------------------------------------------------------------
# Stage 1: Immediate Drop Patterns (Unintelligible & PII Masking)
# ---------------------------------------------------------------------------
_EXPLICIT_UNINTELLIGIBLE_RE = re.compile(
    r"[\(\[\{<]\s*(?:"
    r"청취\s*불능|판독\s*불가|인식\s*불가|식별\s*불가|청취\s*불가|전사\s*불가|"
    r"불명확|알아들을\s*수\s*없음|불분명|unk|unintelligible|\?+"
    r")\s*[\)\]\}>]",
    re.IGNORECASE,
)

# u/ or u / (not preceded by ASCII letter/digit/open-bracket so "you/" or "(u/(유)" isn't false-matched,
# and not followed by "(유)" or "유" dual transcription of alphabet U)
_U_SLASH_FORWARD_RE = re.compile(
    r"(?<![A-Za-z0-9\(\[\{])[uU]\s*/+(?!\s*[\(\[\{]?\s*유(?![가-힣]))"
)
# /u or / u (not preceded by bracket/alnum or "유", and not followed by ASCII letters like "/usr")
_U_SLASH_REVERSE_RE = re.compile(
    r"(?<![\(\[\{\)\]\}A-Za-z0-9유])/+\s*[uU](?![A-Za-z0-9\)\]\}/])"
)
_BRACKETED_U_SLASH_RE = re.compile(r"[\(\[\{]\s*(?:[uU]\s*/+|/+\s*[uU])\s*[\)\]\}]")

_PII_TAG_RE = re.compile(
    r"[\(\[\{<]\s*(?:"
    r"이름|성명|개인\s*정보|전화\s*번호|휴대폰(?:\s*번호)?|핸드폰(?:\s*번호)?|"
    r"계좌(?:\s*번호)?|카드(?:\s*번호)?|주민(?:등록)?\s*번호|생년월일|"
    r"주소|이메일|메일\s*주소|비밀\s*번호|기관명|회사명|상호명|학교명|병원명|지점명|은행명|"
    r"차량\s*번호|고객명|상담원명|상담사명|마스킹|비식별|익명|"
    r"pii|name|phone|address|account|personal[_\s]*info"
    r")\s*[\)\]\}>]",
    re.IGNORECASE,
)

# Masking character runs: ***, 홍**, 김*수, OOO, 홍OO, XXX, ■■■, ▲▲, ○○
_PII_MASK_SYMBOLS_RE = re.compile(
    r"\*{2,}"
    r"|[가-힣]\*[가-힣]"
    r"|(?:^|[\s\(\[\{])[OX○◯〇●■▲□△♡♥#]{2,}(?=$|[\s\)\]\},.?!가-힣])"
    r"|[가-힣][O○◯〇X●■▲#]{2,}"
    r"|[O○◯〇X●■▲#]{2,}(?:님|씨|고객|상담|사원|선생|회원|지점|은행|카드|병원|학교)"
)

# AIHub 571 uncertain-hearing mask: ((xx께서)), ((수업x)). Lowercase x hides unheard syllables.
# Not an English word (e.g. ((xbox))), so x must not touch another Latin letter.
_UNCERTAIN_X_MASK_RE = re.compile(
    r"\(\([^()]*(?<![A-Za-z])x+(?![A-Za-z])[^()]*\)\)"
    # single-paren form (xx할까요); skip dual halves like (x축)/(엑스축)
    r"|(?<!/)(?<!/\s)\([^()]*(?:(?<=[가-힣])x+|x+(?=[가-힣]))[^()]*\)(?!\s*/)"
    # bare run of 2+ x with no brackets ("xx가게", "xx1234"); a single x stays
    r"|(?<![A-Za-z])[xX]{2,}(?![A-Za-z])"
)
# Three or more chained duals, e.g. (가)/(가 반)/(나)/(나 반)/(다)/(다 반). The pairing is
# ambiguous, so the utterance is dropped. Two pairs, such as (3월)/(삼 월)/(2일)/(이 일),
# resolve fine.
_DUAL_CHAIN_RE = re.compile(
    r"(?:[\(\[\{][^()\[\]{}]*[\)\]\}]\s*/+\s*){5}[\(\[\{][^()\[\]{}]*[\)\]\}]"
)
# Stray "/" after a finished dual, e.g. (3)/(삼)/ 은. If kept, it swallows the next word.
_DUAL_TRAILING_SLASH_RE = re.compile(r"(\)\s*/\s*\([^()]*\))\s*/+(?=\s|$|[가-힣.,?!~])")

# ---------------------------------------------------------------------------
# Stage 2: Explicit Non-Speech / Acoustic Event Bracketed Tags
# ---------------------------------------------------------------------------
_KOREAN_NOISE_TAG_RE = re.compile(
    r"[\(\[\{<]\s*(?:"
    r"잡음|배경음|배경\s*잡음|소음|노이즈|주변\s*소음|"
    r"웃음|웃음\s*소리|미소|숨소리|호흡|한숨|날숨|들숨|"
    r"기침|헛기침|재채기|하품|트림|딸꾹질|박수|박수\s*소리|"
    r"기계음|전화\s*소리|전화벨|벨\s*소리|신호음|통화\s*연결음|대기음|연결음|"
    r"버튼음|키보드|타이핑|클릭|마우스|"
    r"음악|배경\s*음악|노래|묵음|침묵|무음|공백|"
    r"겹침|말\s*겹침|중복\s*발화|동시\s*발화|"
    r"울음|훌쩍|목청|입\s*소리|딸깍|삐|삐\s*소리|치직|지지직|"
    r"noise|laugh|laughter|breath|breathing|cough|sigh|applause|music|silence|overlap|beep"
    r")\s*[\)\]\}>]",
    re.IGNORECASE,
)

# AIHub 100 pseudonym prefix: @홍길동, @한국시, @(80년)/(팔십 년)
# Matches token-leading '@' (or Hangul-attached '@') while excluding ASCII email user@domain
_DEID_AT_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9])@+\s*(?=[가-힣\(\[\{A-Za-z0-9])")

# ---------------------------------------------------------------------------
# Stage 3: Slash-Attached ETRI Noise Markers (o/, b/, l/, n/ & malformed variants)
# ---------------------------------------------------------------------------
_NOISE_LETTER_TO_KO = {"o": "오", "b": "비", "l": "엘", "n": "엔"}

_BRACKETED_NOISE_SLASH_RE = re.compile(
    r"[\(\[\{]\s*(?:[oblnOBLN]\s*/+|/+\s*[oblnOBLN])\s*[\)\]\}]"
)

# A dual can follow a noise marker directly, e.g. "n/ (20)/(이십)". Only uppercase
# half-bracketed letters such as "O/(오)" are duals; _repl_noise_forward keeps those.
_NOISE_SLASH_FORWARD_RE = re.compile(
    r"(?<![A-Za-z0-9\(\[\{])(?P<letter>[oblnOBLN])(?P<sp1>\s*)/+"
)

_UPPER_LETTER_HALF_DUAL_TAIL_RE = re.compile(
    r"^\s*[\(\[\{]\s*(?P<ko>[가-힣]+)\s*[\)\]\}](?!\s*/)"
)

# Noise-tag typos p/ I/ br/ dk/ ul/ 0/ (also Hangul-attached 아I/): 1-2 letters or 0, then "/" and
# a space or end. Not a naked dual transcription, so the left token is stripped and the next word kept.
_NOISE_TYPO_SLASH_RE = re.compile(
    r"(?<![A-Za-z0-9\(\[\{/])(?P<left>[A-Za-z0-9]{1,2})/+(?=\s|$|[.,?!~]|[가-힣])"
)
# Leftover noise typos in the middle of a sentence (dj/ ul/ dk/ ol/ without the slash)
_MID_NOISE_RESIDUE_RE = re.compile(r"(?:^| )(?:DJ|UL|DK|OL)[.,?!]?(?= |$)")
# Empty bracket (), ( ), (( )): audio has speech, text has nothing. Same policy as unbalanced (()).
_EMPTY_BRACKET_RE = re.compile(r"[\(\[\{]\s*[\)\]\}]")
# ")" typed as "0", e.g. (5월0/(오 월)
_ZERO_FOR_BRACKET_RE = re.compile(r"[\(\[\{][^()\[\]{}]*[가-힣]0(?=[\s./,?!~]|$)")
# A noise word that is really spoken, as one half of a dual, e.g. (B)/(삐), (click)/(클릭).
# Stage 2 would delete it and the leftover "/" would swallow the next word, so drop it.
_NOISE_TAG_IN_DUAL_RE = re.compile(
    r"[\)\]\}]\s*/+\s*"
    + _KOREAN_NOISE_TAG_RE.pattern
    + r"|"
    + _KOREAN_NOISE_TAG_RE.pattern
    + r"\s*/+\s*[\(\[\{가-힣A-Za-z0-9]",
    re.IGNORECASE,
)
_LEADING_NOISE_RESIDUE_RE = re.compile(r"(?:I|P|UL|0(?! 점))[.,?!]? [가-힣]")
_SLASHLESS_NOISE_RE = re.compile(r"(?:^|(?<=\s))[obln](?=\s|$|[.,?!~])")
_NEXT_HANGUL_WORD_RE = re.compile(r"\s*[\(\[\{]?\s*([가-힣]*)")

_NOISE_SLASH_REVERSE_RE = re.compile(
    r"(?<![\(\[\{\)\]\}A-Za-z0-9])(?P<before>[가-힣]+)?(?P<sp0>\s*)/+(?P<sp1>\s*)(?P<letter>[oblnOBLN])(?![A-Za-z0-9\)\]\}/])"
)

# ---------------------------------------------------------------------------
# Stage 4: Dual-Transcription & Call-Center Acronym / Number Pronunciations
# ---------------------------------------------------------------------------
_LETTER_PRON: Dict[str, str] = {
    "A": "에이",
    "B": "비",
    "C": "씨",
    "D": "디",
    "E": "이",
    "F": "에프",
    "G": "지",
    "H": "에이치",
    "I": "아이",
    "J": "제이",
    "K": "케이",
    "L": "엘",
    "M": "엠",
    "N": "엔",
    "O": "오",
    "P": "피",
    "Q": "큐",
    "R": "알",
    "S": "에스",
    "T": "티",
    "U": "유",
    "V": "브이",
    "W": "더블유",
    "X": "엑스",
    "Y": "와이",
    "Z": "제트",
}

# Call-center initialisms and telecom terms with a fixed pronunciation. General English
# words are left out on purpose: phonetic mode drops them when no reading is given.
CALLCENTER_ACRONYM_PRON: Dict[str, str] = {
    "ARS": "에이알에스",
    "AS": "에이에스",
    "CS": "씨에스",
    "VIP": "브이아이피",
    "VVIP": "브이브이아이피",
    "SMS": "에스엠에스",
    "MMS": "엠엠에스",
    "LMS": "엘엠에스",
    "SNS": "에스엔에스",
    "KT": "케이티",
    "SK": "에스케이",
    "SKT": "에스케이티",
    "LG": "엘지",
    "LGU": "엘지유",
    "LTE": "엘티이",
    "5G": "파이브지",
    "4G": "포지",
    "3G": "쓰리지",
    "TV": "티비",
    "IPTV": "아이피티비",
    "PC": "피씨",
    "ID": "아이디",
    "PW": "피더블유",
    "URL": "유알엘",
    "OTP": "오티피",
    "ATM": "에이티엠",
    "CD": "씨디",
    "DVD": "디브이디",
    "USB": "유에스비",
    "OK": "오케이",
    "FAQ": "에프에이큐",
    "QNA": "큐앤에이",
    "QR": "큐알",
    "PIN": "핀",
    "CVC": "씨브이씨",
    "CVV": "씨브이브이",
    "AI": "에이아이",
    "IT": "아이티",
    "IOT": "아이오티",
    "VOD": "브이오디",
    "USIM": "유심",
    "ESIM": "이심",
    "WIFI": "와이파이",
    "POS": "포스",
    "CCTV": "씨씨티비",
    "GPS": "지피에스",
    "PDF": "피디에프",
    "APP": "앱",
    "KB": "케이비",
    "NH": "엔에이치",
    "IBK": "아이비케이",
    "SC": "에스씨",
    "KTX": "케이티엑스",
    "SRT": "에스알티",
}

# Single uppercase alphabet + Korean classifier allowed without dual-transcription
_SINGLE_ALPHA_SUFFIXES = (
    "형",
    "등급",
    "타입",
    "코스",
    "그룹",
    "동",
    "호",
    "열",
    "석",
    "안",
    "팀",
    "반",
    "조",
    "구역",
    "라인",
)

# Nested double brackets: ((hi)) -> (hi), [[hi]] -> [hi]
_NESTED_PAREN_RE = re.compile(r"\(\(\s*([^\(\)\[\]\{\}]+?)\s*\)\)")
_NESTED_BRACKET_RE = re.compile(r"\[\[\s*([^\(\)\[\]\{\}]+?)\s*\]\]")

# 4-A1: Balanced brackets on both sides separated by / or // (allows internal / like (A/S)/(에이에스))
_DUAL_BOTH_BRACKETS_RE = re.compile(
    r"(?P<l_open>[\(\[\{])\s*(?P<left>[^\(\)\[\]\{\}]+?)\s*(?P<l_close>[\)\]\}])"
    r"(?P<sep>\s*/+\s*)"
    r"(?P<r_open>[\(\[\{])\s*(?P<right>[^\(\)\[\]\{\}]+?)\s*(?P<r_close>[\)\]\}])"
)

# 4-A2: Balanced brackets on both sides with missing slash: (hi)(하이) or (hi) (하이)
_DUAL_MISSING_SLASH_RE = re.compile(
    r"(?P<l_open>[\(\[\{])\s*(?P<left>[^\(\)\[\]\{\}/]+?)\s*(?P<l_close>[\)\]\}])"
    r"\s*"
    r"(?P<r_open>[\(\[\{])\s*(?P<right>[^\(\)\[\]\{\}/]+?)\s*(?P<r_close>[\)\]\}])"
)

# 4-B2: Missing left-close bracket: (hi / (하이), [100% / (백 프로)
_DUAL_MISSING_LCLOSE_RE = re.compile(
    r"[\(\[\{]\s*(?P<left>[^\(\)\[\]\{\}/]+?)\s*/+\s*[\(\[\{]\s*(?P<right>[^\(\)\[\]\{\}]+?)\s*[\)\]\}]"
)

# 4-B3: Missing right-open bracket: (hi) / 하이), (100%) / 백 프로)
_DUAL_MISSING_ROPEN_RE = re.compile(
    r"[\(\[\{]\s*(?P<left>[^\(\)\[\]\{\}]+?)\s*[\)\]\}]\s*/+\s*(?P<right>[^\(\)\[\]\{\}/]+?)\s*[\)\]\}]"
)

# 4-B1: Missing left-open bracket: hi) / (하이), "안녕하세요 hi) / (하이)"
_DUAL_MISSING_LOPEN_RE = re.compile(
    r"(?P<prefix>[^\(\)\[\]\{\}/]+?)\s*[\)\]\}]\s*/+\s*[\(\[\{]\s*(?P<right>[^\(\)\[\]\{\}]+?)\s*[\)\]\}]"
)

# 4-B4: Missing right-close bracket: (hi) / (하이, "(hi) / (하이 고객님"
_DUAL_MISSING_RCLOSE_RE = re.compile(
    r"[\(\[\{]\s*(?P<left>[^\(\)\[\]\{\}]+?)\s*[\)\]\}]\s*/+\s*[\(\[\{]\s*(?P<tail>[^\(\)\[\]\{\}/]+)"
)

# 4-C1: Single outer bracket wrapping slash: (hi/하이), [hi/하이]
_DUAL_SINGLE_OUTER_RE = re.compile(
    r"[\(\[\{]\s*(?P<left>[^\(\)\[\]\{\}/]+?)\s*/+\s*(?P<right>[^\(\)\[\]\{\}/]+?)\s*[\)\]\}]"
)

# 4-C2: Only right side bracketed: hi/(하이), hi / (하이), 100%/(백 프로)
_DUAL_ONLY_RIGHT_BRACKET_RE = re.compile(
    r"(?<![\(\[\{\w가-힣])(?P<left>[A-Za-z0-9]+(?:[.,%\-&][A-Za-z0-9%℃]+)*|[0-9]+[가-힣]*)"
    r"\s*/+\s*[\(\[\{]\s*(?P<right>[^\(\)\[\]\{\}]+?)\s*[\)\]\}]"
)

# 4-C3: Only left side bracketed: (hi)/하이, (ARS) / 에이알에스
_DUAL_ONLY_LEFT_BRACKET_RE = re.compile(
    r"[\(\[\{]\s*(?P<left>[^\(\)\[\]\{\}]+?)\s*[\)\]\}]\s*/+\s*(?P<right>[가-힣]+)"
)

# 4-C4: Naked inline slash pair: hi/하이, 100%/백프로, ARS/에이알에스
_DUAL_NAKED_SLASH_RE = re.compile(
    r"(?<![A-Za-z0-9가-힣\(\[\{])(?P<left>[A-Za-z0-9]+[%℃]?)\s*/\s*(?P<right>[가-힣]+)"
)

# 4-E: Remaining single balanced bracket group: [hi], [ARS], (안녕하세요), ()
_SINGLE_BRACKET_GROUP_RE = re.compile(
    r"[\(\[\{]\s*(?P<inner>[^\(\)\[\]\{\}]*)\s*[\)\]\}]"
)

# Lowercase o, b, l, n and u are noise markers when they stand alone. In a dual such as
# (u)/(유) they are spoken letters. Those are replaced with private use characters
# until the noise markers have been handled, and are restored after that.
_SPOKEN_LETTER_RE = re.compile(r"(?<![A-Za-z0-9])[oblnu](?![A-Za-z0-9])")
_RESTORE_LETTERS = str.maketrans({chr(0xE000 + ord(c)): c for c in "oblnu"})

# A/S shorthand outside dual transcription
_AS_SLASH_RE = re.compile(r"(?<![A-Za-z0-9])a\s*/\s*s(?![A-Za-z0-9])", re.IGNORECASE)

# Digit normalization helpers
_DIGIT_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_DIGIT_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_SINO_DIGITS = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_SINO_SMALL_UNITS = ("", "십", "백", "천")
_SINO_LARGE_UNITS = ("", "만", "억", "조")

_NATIVE_HOUR = {
    1: "한",
    2: "두",
    3: "세",
    4: "네",
    5: "다섯",
    6: "여섯",
    7: "일곱",
    8: "여덟",
    9: "아홉",
    10: "열",
    11: "열한",
    12: "열두",
}
_NATIVE_COUNT = {
    1: "한",
    2: "두",
    3: "세",
    4: "네",
    5: "다섯",
    6: "여섯",
    7: "일곱",
    8: "여덟",
    9: "아홉",
    10: "열",
    20: "스무",
}
# "분" and "번" are read with Sino-Korean numbers (일분, 일번), so they are not here.
_STRICT_NATIVE_COUNTERS = ("개", "명", "살", "달", "시", "시간", "가지", "곳", "군데", "마리")


@dataclass
class CleanResult:
    """Result of cleaning and validating a single utterance transcript."""

    text: str
    dropped: bool
    drop_reason: Optional[str] = None
    recovered_tags: Tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Korean Number & Acronym Conversion Helpers
# ---------------------------------------------------------------------------
def int_to_sino_korean(n: int) -> str:
    """Convert non-negative integer to Sino-Korean reading (e.g. 100 -> 백, 1230 -> 천이백삼십)."""
    if n == 0:
        return "영"
    if n > 9999_9999_9999_9999:
        return "".join(_SINO_DIGITS[int(ch)] for ch in str(n))

    parts: List[str] = []
    group_idx = 0
    rem = n
    while rem > 0:
        rem, chunk = divmod(rem, 10000)
        if chunk > 0:
            chunk_parts: List[str] = []
            for unit_idx in range(3, -1, -1):
                digit = (chunk // (10**unit_idx)) % 10
                if digit == 0:
                    continue
                unit = _SINO_SMALL_UNITS[unit_idx]
                if digit == 1 and unit_idx > 0:
                    # In Korean, 10/100/1000 is 십/백/천, and 10000 is 만 (or 일만)
                    chunk_parts.append(unit)
                else:
                    chunk_parts.append(_SINO_DIGITS[digit] + unit)
            large_unit = _SINO_LARGE_UNITS[group_idx]
            if chunk == 1 and group_idx == 1 and rem == 0:
                parts.append("만")
            else:
                parts.append("".join(chunk_parts) + large_unit)
        group_idx += 1
    return "".join(reversed(parts))


def digits_to_korean_phonetic(num_str: str, suffix: str = "") -> str:
    """Convert digit token (+ optional Korean counter suffix) into Hangul syllables."""
    # Leading zero sequence (e.g. "010", "02", "007") -> digit-by-digit phone/code reading
    if len(num_str) > 1 and num_str.startswith("0"):
        digit_map = ("공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
        return "".join(digit_map[int(ch)] for ch in num_str) + suffix

    val = int(num_str)
    if suffix in ("시", "시간") and val in _NATIVE_HOUR:
        return _NATIVE_HOUR[val] + suffix
    if suffix in _STRICT_NATIVE_COUNTERS and val in _NATIVE_COUNT:
        return _NATIVE_COUNT[val] + suffix
    # Very long numbers (>= 9 digits, e.g. phone/order numbers) -> digit-by-digit
    if len(num_str) >= 9:
        digit_map = ("공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
        return "".join(digit_map[int(ch)] for ch in num_str) + suffix
    return int_to_sino_korean(val) + suffix


_PHONETIC_DECIMAL_RE = re.compile(r"(\d+)\.(\d+)")
_PHONETIC_NUM_COUNTER_RE = re.compile(r"(\d+)([가-힣]*)")
# Longest first. A match must not be part of a longer Latin word.
_ACRONYM_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(sorted(CALLCENTER_ACRONYM_PRON, key=len, reverse=True))
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# A single uppercase letter before a Korean classifier, e.g. A형, C타입
_SINGLE_ALPHA_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z])"
    r"(?=(?:{0})(?![가-힣])|\s+(?:{0})\b)".format("|".join(_SINGLE_ALPHA_SUFFIXES))
)


def _convert_known_acronyms_and_numbers_phonetic(text: str) -> Tuple[str, bool]:
    """
    Convert curated call-center acronyms, single uppercase alphabet + Korean classifier
    (e.g. A형, B등급, O형), unit symbols (%, ℃), and Arabic digits into Korean phonetic Hangul.
    Leaves unknown general English words (e.g. 'hi', 'hello') intact so conservative
    phonetic mode detects and drops them.
    Returns (converted_text, changed).
    """
    orig = text

    # A/S -> 에이에스
    text = _AS_SLASH_RE.sub("에이에스", text)

    # Thousand commas: 1,000 -> 1000
    text = _DIGIT_COMMA_RE.sub("", text)

    # Decimal numbers: 3.5 -> 삼점오
    def _repl_dec(m: re.Match) -> str:
        left_d, right_d = m.group(1), m.group(2)
        right_ko = "".join(_SINO_DIGITS[int(c)] for c in right_d)
        return f"{digits_to_korean_phonetic(left_d)}점{right_ko}"

    text = _PHONETIC_DECIMAL_RE.sub(_repl_dec, text)

    # Unit symbols attached to digits/words
    text = text.replace("%", " 퍼센트 ").replace("℃", " 도 ")

    def _repl_acr(m: re.Match) -> str:
        token = m.group(1)
        upper = token.upper()
        # Lowercase "as" and "it" are more likely English words than A/S and IT.
        if token in ("as", "it", "in") and token.islower():
            return token
        return CALLCENTER_ACRONYM_PRON[upper]

    text = _ACRONYM_RE.sub(_repl_acr, text)

    # Single uppercase letter + Korean classifier (e.g. A형, B형, O형, A등급, C타입)
    text = _SINGLE_ALPHA_RE.sub(lambda m: _LETTER_PRON[m.group(1)], text)

    # Remaining digits (+ optional immediate Korean counter suffix)
    def _repl_num(m: re.Match) -> str:
        return digits_to_korean_phonetic(m.group(1), m.group(2))

    text = _PHONETIC_NUM_COUNTER_RE.sub(_repl_num, text)

    return text, (text != orig)


def _remove_slash(m: re.Match) -> str:
    """A/S -> AS, a / s -> as"""
    return re.sub(r"[\s/]", "", m.group(0))


def _normalize_orthographic_fragment(orth: str, phon_hint: str = "") -> str:
    """Normalize orthographic side into allowed charset [가-힣A-Za-z0-9 ]."""
    orth = _AS_SLASH_RE.sub(_remove_slash, orth)
    orth = _DIGIT_COMMA_RE.sub("", orth)
    orth = _DIGIT_DECIMAL_RE.sub(r"\1점\2", orth)
    if "%" in orth:
        pct_word = "프로" if "프로" in phon_hint and "퍼센트" not in phon_hint else "퍼센트"
        orth = orth.replace("%", pct_word)
    orth = orth.replace("℃", "도").replace("&", "앤").replace("$", "달러")
    # Hyphenated English words like Wi-Fi, e-mail -> WiFi, email; number hyphens 02-123 -> 02 123
    orth = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "", orth)
    orth = re.sub(r"[/\-_]", " ", orth)
    return _SPOKEN_LETTER_RE.sub(lambda m: chr(0xE000 + ord(m.group(0))), orth)


# ---------------------------------------------------------------------------
# Stage 4 Helpers: Missing-Bracket Boundary Slicers & Dual Pair Resolution
# ---------------------------------------------------------------------------
def _count_hangul_syllables(s: str) -> int:
    return len(HANGUL_SYLLABLE_RE.findall(s))


def _estimate_syllable_budget(left: str) -> int:
    """Estimate expected Korean pronunciation syllable count for missing-close-paren slicing."""
    h_cnt = _count_hangul_syllables(left)
    if h_cnt > 0 and not ASCII_LETTER_RE.search(left) and not re.search(r"\d", left):
        return h_cnt
    # Count acronyms, letters, digits, symbols
    s = left.strip()
    upper = s.upper().replace("/", "")
    if upper in CALLCENTER_ACRONYM_PRON:
        return _count_hangul_syllables(CALLCENTER_ACRONYM_PRON[upper])
    budget = h_cnt
    if "%" in s:
        budget += 3
    for tok in re.findall(r"[A-Za-z]+|\d+", s):
        if tok.isdigit():
            budget += max(1, min(len(tok) * 2, 6))
        elif tok.isupper() and len(tok) <= 5:
            budget += len(tok) * 2
        else:
            budget += max(1, (len(tok) + 1) // 2 + 1)
    return max(1, budget)


def _split_prefix_for_missing_lopen(prefix: str, right: str) -> Tuple[str, str]:
    """
    Given '<prefix>) / (<right>)', split <prefix> into (keep_before, dual_left).
    Example:
      prefix='안녕하세요 hi', right='하이' -> ('안녕하세요 ', 'hi')
      prefix='네 100%', right='백 프로' -> ('네 ', '100%')
      prefix='지금 콜 센터', right='콜 센타' -> ('지금 ', '콜 센터')
    """
    matches = list(re.finditer(r"\S+", prefix))
    if not matches:
        return "", prefix.strip()
    if len(matches) == 1:
        m0 = matches[0]
        return prefix[: m0.start()], m0.group(0)

    def _is_non_hangul_or_num_token(tok: str) -> bool:
        return bool(re.search(r"[A-Za-z0-9%℃$&]", tok))

    # Case 1: Trailing token(s) contain ASCII/digits/symbols (e.g. "안녕하세요 hi", "네 A R S")
    if _is_non_hangul_or_num_token(matches[-1].group(0)):
        idx = len(matches) - 1
        target_syl = max(1, _count_hangul_syllables(right))
        consumed_syl = _estimate_syllable_budget(matches[idx].group(0))
        while idx > 0 and _is_non_hangul_or_num_token(matches[idx - 1].group(0)):
            prev_est = _estimate_syllable_budget(matches[idx - 1].group(0))
            if consumed_syl + prev_est <= target_syl + 2:
                idx -= 1
                consumed_syl += prev_est
            else:
                break
        split_pos = matches[idx].start()
        return prefix[:split_pos], prefix[split_pos:].strip()

    # Case 2: Pure Hangul tokens on left — match syllable count of right side
    target_syl = max(1, _count_hangul_syllables(right))
    best_idx = len(matches) - 1
    best_diff = abs(_count_hangul_syllables(matches[-1].group(0)) - target_syl)
    cum_syl = _count_hangul_syllables(matches[-1].group(0))
    for idx in range(len(matches) - 2, -1, -1):
        cum_syl += _count_hangul_syllables(matches[idx].group(0))
        diff = abs(cum_syl - target_syl)
        if diff <= best_diff:
            best_diff = diff
            best_idx = idx
        if cum_syl > target_syl + 2:
            break
    split_pos = matches[best_idx].start()
    return prefix[:split_pos], prefix[split_pos:].strip()


def _split_tail_for_missing_rclose(left: str, tail: str) -> Tuple[str, str]:
    """
    Given '(<left>) / (<tail>', split <tail> into (dual_right, keep_after).
    Example:
      left='hi', tail='하이 고객님' -> ('하이', ' 고객님')
      left='100%', tail='백 프로 입니다' -> ('백 프로', ' 입니다')
    """
    matches = list(re.finditer(r"\S+", tail))
    if not matches:
        return tail.strip(), ""
    if len(matches) == 1:
        m0 = matches[0]
        return m0.group(0), tail[m0.end() :]

    budget = _estimate_syllable_budget(left)
    end_idx = 0
    consumed = _count_hangul_syllables(matches[0].group(0))
    # Stop if punctuation ends the first token
    while (
        end_idx + 1 < len(matches)
        and consumed < budget
        and not re.search(r"[.,?!~]$", matches[end_idx].group(0))
    ):
        next_tok = matches[end_idx + 1].group(0)
        next_syl = _count_hangul_syllables(next_tok)
        if next_syl == 0:
            break
        if abs((consumed + next_syl) - budget) <= abs(consumed - budget):
            consumed += next_syl
            end_idx += 1
        else:
            break

    cut_pos = matches[end_idx].end()
    return tail[:cut_pos].strip(), tail[cut_pos:]


def _resolve_dual_pair(
    left: str, right: str, mode: TranscriptMode, tags: List[str]
) -> str:
    """Select and normalize orthographic or phonetic side from a dual-transcription pair."""
    left_s = left.strip().strip("+*")
    right_s = right.strip().strip("+*")

    if not left_s and not right_s:
        return " "
    if not right_s:
        right_s = left_s
    elif not left_s:
        left_s = right_s

    # Auto-detect reversed (발음)/(철자) typo, e.g. (에이알에스)/(ARS) or (백 프로)/(100%)
    left_has_non_ko = bool(re.search(r"[A-Za-z0-9%℃$&]", left_s))
    right_has_non_ko = bool(re.search(r"[A-Za-z0-9%℃$&]", right_s))
    left_has_ko = bool(HANGUL_SYLLABLE_RE.search(left_s))
    if left_has_ko and not left_has_non_ko and right_has_non_ko:
        left_s, right_s = right_s, left_s
        tags.append("reversed_dual_transcription")

    if mode == "phonetic":
        chosen = right_s
        # In case right side still has digits/acronyms (e.g. (100%)/(100 프로))
        if re.search(r"[A-Za-z0-9%℃]", chosen):
            chosen, _ = _convert_known_acronyms_and_numbers_phonetic(chosen)
        return chosen
    else:
        chosen = _normalize_orthographic_fragment(left_s, phon_hint=right_s)
        return chosen


# ---------------------------------------------------------------------------
# Final check, also used on the written manifests
# ---------------------------------------------------------------------------
def verify_cleaned_text(
    text: str, mode: TranscriptMode = "phonetic"
) -> Tuple[bool, Optional[str]]:
    """
    Run final strict regex verification on a cleaned utterance string.
    Returns (is_valid, failure_reason).
    """
    if not text:
        return False, "empty_after_clean"
    if STANDALONE_JAMO_RE.search(text):
        return False, "standalone_jamo"
    if FORBIDDEN_RESIDUAL_RE.search(text):
        return False, "forbidden_residual_pattern"

    if mode == "phonetic":
        if not FINAL_PHONETIC_RE.fullmatch(text):
            if ASCII_LETTER_RE.search(text):
                return False, "unpaired_english_in_phonetic"
            return False, "invalid_char_phonetic"
    elif mode == "orthographic":
        if not FINAL_ORTHOGRAPHIC_RE.fullmatch(text):
            return False, "invalid_char_orthographic"
    else:
        raise ValueError(f"Unsupported transcript mode: {mode}")

    return True, None


# ---------------------------------------------------------------------------
# Main 6-Stage Cleaning Entry Point
# ---------------------------------------------------------------------------
def clean_transcript(
    raw_text: str,
    mode: TranscriptMode = "phonetic",
    duration: Optional[float] = None,
    min_duration: float = 1.0,
    max_duration: float = 20.0,
    min_cps: float = 0.5,
    max_cps: float = 12.0,
) -> CleanResult:
    """
    Clean and validate a raw Korean speech transcript through the 6-stage pipeline.
    """
    if mode not in ("phonetic", "orthographic"):
        raise ValueError(f"mode must be 'phonetic' or 'orthographic', got: {mode}")

    if duration is not None and (duration < min_duration or duration > max_duration):
        return CleanResult(
            text="",
            dropped=True,
            drop_reason="duration_out_of_range",
            recovered_tags=(),
        )

    if raw_text is None:
        return CleanResult(
            text="", dropped=True, drop_reason="empty_raw", recovered_tags=()
        )

    tags: List[str] = []

    def drop(reason: str) -> CleanResult:
        return CleanResult(
            text="",
            dropped=True,
            drop_reason=reason,
            recovered_tags=tuple(dict.fromkeys(tags)),
        )

    # -----------------------------------------------------------------------
    # Stage 0: Control chars, Unicode NFC, Full-width -> Half-width folding
    # -----------------------------------------------------------------------
    text = _INVISIBLE_CHARS_RE.sub("", raw_text)
    text = _WHITESPACE_CHARS_RE.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    folded = text.translate(_FULLWIDTH_MAP)
    if folded != text:
        tags.append("fullwidth_folded")
        text = folded
    text = text.strip()
    if not text:
        return CleanResult(
            text="", dropped=True, drop_reason="empty_raw", recovered_tags=()
        )

    # -----------------------------------------------------------------------
    # Stage 1: Immediate Semantic Drop Markers (Unintelligible u/ & PII Masking)
    # -----------------------------------------------------------------------
    if (
        _EXPLICIT_UNINTELLIGIBLE_RE.search(text)
        or _BRACKETED_U_SLASH_RE.search(text)
        or _U_SLASH_FORWARD_RE.search(text)
        or _U_SLASH_REVERSE_RE.search(text)
    ):
        return drop("unintelligible_u")

    if _DUAL_CHAIN_RE.search(text):
        return drop("malformed_dual_chain")

    for pat, reason in (
        (_EMPTY_BRACKET_RE, "empty_bracket"),
        (_ZERO_FOR_BRACKET_RE, "zero_for_bracket_typo"),
        (_NOISE_TAG_IN_DUAL_RE, "noise_tag_in_dual"),
    ):
        if pat.search(text):
            return drop(reason)

    if _UNCERTAIN_X_MASK_RE.search(text):
        return drop("unintelligible_masked")

    if _PII_TAG_RE.search(text) or _PII_MASK_SYMBOLS_RE.search(text):
        return drop("pii_masked")

    # -----------------------------------------------------------------------
    # Stage 2: AIHub 100 '@' Pseudonym Prefix & Non-Speech Acoustic Event Tags
    # -----------------------------------------------------------------------
    if _DEID_AT_PREFIX_RE.search(text):
        text = _DEID_AT_PREFIX_RE.sub("", text)
        tags.append("deid_at_prefix")

    if _KOREAN_NOISE_TAG_RE.search(text):
        text = _KOREAN_NOISE_TAG_RE.sub(" ", text)
        tags.append("noise_tag_bracketed")

    # -----------------------------------------------------------------------
    # Stage 3: Slash-Attached ETRI Noise Markers (o/, b/, l/, n/ & /o, / o, o/네)
    # -----------------------------------------------------------------------
    if _BRACKETED_NOISE_SLASH_RE.search(text):
        text = _BRACKETED_NOISE_SLASH_RE.sub(" ", text)
        tags.append("malformed_noise_tag")

    def _repl_noise_forward(m: re.Match) -> str:
        raw_letter = m.group("letter")
        letter = raw_letter.lower()
        sp1 = m.group("sp1") or ""
        rest = m.string[m.end() :]

        # Protect genuine uppercase half-bracketed alphabet dual transcription:
        # e.g., "O/(오) 번" or "N/(엔)" (where (오) is NOT followed by another "/(...)")
        if raw_letter.isupper():
            tail_m = _UPPER_LETTER_HALF_DUAL_TAIL_RE.match(rest)
            if tail_m and tail_m.group("ko") == _NOISE_LETTER_TO_KO[letter]:
                return m.group(0)
            # Also protect naked uppercase "O/오", "B/비", "L/엘", "N/엔" (no space, no trailing /)
            ko_pron = _NOISE_LETTER_TO_KO[letter]
            if sp1 == "" and rest.startswith(ko_pron):
                after_ko = rest[len(ko_pron) :]
                if not after_ko or (
                    not HANGUL_SYLLABLE_RE.match(after_ko)
                    and not after_ko.startswith("/")
                ):
                    return m.group(0)

        # Classify standard "o/" (lowercase, single slash, no space before /, followed by space or end)
        is_standard = (
            raw_letter.islower()
            and sp1 == ""
            and (rest == "" or rest[0].isspace())
            and "//" not in m.group(0)
        )
        tags.append("standard_noise_tag" if is_standard else "malformed_noise_tag")
        return " "

    text = _NOISE_SLASH_FORWARD_RE.sub(_repl_noise_forward, text)

    def _repl_noise_reverse(m: re.Match) -> str:
        letter = m.group("letter").lower()
        before = m.group("before") or ""
        if before and before == _NOISE_LETTER_TO_KO[letter]:
            return m.group(0)
        tags.append("malformed_noise_tag")
        return f"{before} " if before else " "

    text = _NOISE_SLASH_REVERSE_RE.sub(_repl_noise_reverse, text)

    def _repl_noise_typo(m: re.Match) -> str:
        left = m.group("left").upper()
        if (
            left in CALLCENTER_ACRONYM_PRON
        ):  # PC/ 노트북, TV/ 티비: real token, not a noise typo
            return m.group(0)
        if m.string[m.end() : m.end() + 1].isalpha():
            # p/어 지금, I/환불: no space after "/". Only a single letter whose spelled-out reading
            # does not start the next word is a typo; hi/하이, I/아이고 stay as dual pairs.
            nxt = _NEXT_HANGUL_WORD_RE.match(m.string, m.end()).group(1)
            if set(left) <= set(
                "oO0"
            ):  # 0/아 네, oo/그럼: "o/" noise tag typed with zero/doubled
                if left == "0" and nxt.startswith(("영", "공")):
                    return m.group(0)
            elif (
                len(left) != 1
                or not left.isalpha()
                or nxt.startswith(_LETTER_PRON[left])
            ):
                return m.group(0)
            tags.append("noise_typo_slash")
            return " "
        if re.match(
            r"\s*[A-Za-z0-9]", m.string[m.end() :]
        ):  # next token not Hangul: ambiguous, leave
            return m.group(0)
        next_word = _NEXT_HANGUL_WORD_RE.match(m.string, m.end()).group(1)
        # digits: 0 -> 영/공, 9 -> 구 (sino reading)
        prons = tuple(
            ("영", "공")
            if c == "0"
            else (_SINO_DIGITS[int(c)],)
            if c.isdigit()
            else (_LETTER_PRON[c],)
            for c in left
        )
        prons = tuple("".join(x) for x in itertools.product(*prons))
        if (
            next_word in prons
        ):  # I/ 아이, I/ (아이): genuine spaced dual (exact, so I/ 아이디 is a typo)
            return m.group(0)
        tags.append("noise_typo_slash")
        return " "

    text = _NOISE_TYPO_SLASH_RE.sub(_repl_noise_typo, text)

    # -----------------------------------------------------------------------
    # Stage 4: Dual-Transcription & Malformed Bracket/Slash Recovery
    # -----------------------------------------------------------------------
    if _NESTED_PAREN_RE.search(text) or _NESTED_BRACKET_RE.search(text):
        text = _NESTED_PAREN_RE.sub(r"(\1)", text)
        text = _NESTED_BRACKET_RE.sub(r"[\1]", text)
        tags.append("malformed_dual_nested_bracket")

    text = _DUAL_TRAILING_SLASH_RE.sub(r"\1", text)

    # 4-A1: Both sides bracketed with / or // (handles (A/S)/(에이에스), [hi]/(하이), (hi) / (하이))
    def _repl_dual_both(m: re.Match) -> str:
        is_std = (
            m.group("l_open") == "("
            and m.group("l_close") == ")"
            and m.group("r_open") == "("
            and m.group("r_close") == ")"
            and m.group("sep") == "/"
        )
        tags.append(
            "dual_transcription" if is_std else "malformed_dual_bracket_or_space"
        )
        return _resolve_dual_pair(m.group("left"), m.group("right"), mode, tags)

    text = _DUAL_BOTH_BRACKETS_RE.sub(_repl_dual_both, text)

    # 4-A2: Both sides bracketed, missing slash: (hi)(하이) or (hi) (하이)
    def _repl_dual_no_slash(m: re.Match) -> str:
        left, right = m.group("left"), m.group("right")
        if not (HANGUL_SYLLABLE_RE.search(left) or HANGUL_SYLLABLE_RE.search(right)):
            return m.group(0)
        tags.append("malformed_dual_missing_slash")
        return _resolve_dual_pair(left, right, mode, tags)

    text = _DUAL_MISSING_SLASH_RE.sub(_repl_dual_no_slash, text)

    # 4-B2: Missing left-close bracket: (hi / (하이)
    def _repl_missing_lclose(m: re.Match) -> str:
        tags.append("malformed_dual_missing_bracket")
        return _resolve_dual_pair(m.group("left"), m.group("right"), mode, tags)

    text = _DUAL_MISSING_LCLOSE_RE.sub(_repl_missing_lclose, text)

    # 4-B3: Missing right-open bracket: (hi) / 하이)
    def _repl_missing_ropen(m: re.Match) -> str:
        tags.append("malformed_dual_missing_bracket")
        return _resolve_dual_pair(m.group("left"), m.group("right"), mode, tags)

    text = _DUAL_MISSING_ROPEN_RE.sub(_repl_missing_ropen, text)

    # 4-B1: Missing left-open bracket: hi) / (하이)
    def _repl_missing_lopen(m: re.Match) -> str:
        keep_before, dual_left = _split_prefix_for_missing_lopen(
            m.group("prefix"), m.group("right")
        )
        if not dual_left:
            return m.group(0)
        tags.append("malformed_dual_missing_bracket")
        resolved = _resolve_dual_pair(dual_left, m.group("right"), mode, tags)
        return f"{keep_before}{resolved}"

    text = _DUAL_MISSING_LOPEN_RE.sub(_repl_missing_lopen, text)

    # 4-B4: Missing right-close bracket: (hi) / (하이
    def _repl_missing_rclose(m: re.Match) -> str:
        dual_right, keep_after = _split_tail_for_missing_rclose(
            m.group("left"), m.group("tail")
        )
        if not dual_right:
            return m.group(0)
        tags.append("malformed_dual_missing_bracket")
        resolved = _resolve_dual_pair(m.group("left"), dual_right, mode, tags)
        return f"{resolved}{keep_after}"

    text = _DUAL_MISSING_RCLOSE_RE.sub(_repl_missing_rclose, text)

    # 4-C1: Single outer bracket wrapping slash: (hi/하이), [hi/하이]
    # Guard: at least one side must contain Hangul so [A/S] is NOT split into ("A", "S")!
    def _repl_single_outer(m: re.Match) -> str:
        left, right = m.group("left"), m.group("right")
        if not (HANGUL_SYLLABLE_RE.search(left) or HANGUL_SYLLABLE_RE.search(right)):
            return m.group(0)
        tags.append("malformed_dual_single_outer_bracket")
        return _resolve_dual_pair(left, right, mode, tags)

    text = _DUAL_SINGLE_OUTER_RE.sub(_repl_single_outer, text)

    # 4-C2: Only right side bracketed: hi/(하이), 100%/(백 프로)
    def _repl_only_right(m: re.Match) -> str:
        left, right = m.group("left"), m.group("right")
        if not (HANGUL_SYLLABLE_RE.search(left) or HANGUL_SYLLABLE_RE.search(right)):
            return m.group(0)
        tags.append("malformed_dual_missing_bracket")
        return _resolve_dual_pair(left, right, mode, tags)

    text = _DUAL_ONLY_RIGHT_BRACKET_RE.sub(_repl_only_right, text)

    # 4-C3: Only left side bracketed: (hi)/하이
    def _repl_only_left(m: re.Match) -> str:
        tags.append("malformed_dual_missing_bracket")
        return _resolve_dual_pair(m.group("left"), m.group("right"), mode, tags)

    text = _DUAL_ONLY_LEFT_BRACKET_RE.sub(_repl_only_left, text)

    # 4-C4: Naked inline slash pair: hi/하이, 100%/백프로, O/오
    def _repl_naked_slash(m: re.Match) -> str:
        left, right = m.group("left"), m.group("right")
        if len(left) == 1 and left.lower() in _NOISE_LETTER_TO_KO:
            if right != _NOISE_LETTER_TO_KO[left.lower()]:
                return m.group(0)
        tags.append("malformed_dual_no_bracket")
        return _resolve_dual_pair(left, right, mode, tags)

    text = _DUAL_NAKED_SLASH_RE.sub(_repl_naked_slash, text)

    # 4-E: Remaining single balanced bracket groups: (), [안녕하세요], [ARS], [A/S], [hi]
    unpaired_en_drop = False

    def _repl_single_bracket(m: re.Match) -> str:
        nonlocal unpaired_en_drop
        inner = m.group("inner").strip().strip("+*")
        if not inner:
            tags.append("empty_bracket")
            return " "
        # Standalone [u] or (u) without phonetic pair -> unintelligible drop
        if inner.lower() == "u":
            return " u "
        # Standalone [o], [b], [l], [n] noise typo
        if inner.lower() in _NOISE_LETTER_TO_KO:
            tags.append("malformed_noise_tag")
            return " "
        # Standalone [A/S] or (A/S)
        m_as = _AS_SLASH_RE.fullmatch(inner)
        if m_as:
            tags.append("unpaired_bracket_acronym")
            return "에이에스" if mode == "phonetic" else _remove_slash(m_as)
        # Pure Hangul inside brackets (e.g. (안녕하세요), (뭐+ 뭔))
        if not re.search(r"[A-Za-z0-9]", inner) and HANGUL_SYLLABLE_RE.search(inner):
            tags.append("unpaired_bracket_hangul")
            return inner
        # Alphanumeric inside brackets without phonetic pair (e.g. [ARS], [100], [hi])
        if mode == "orthographic":
            tags.append("unpaired_bracket_alnum")
            return _normalize_orthographic_fragment(inner)
        else:
            converted, _ = _convert_known_acronyms_and_numbers_phonetic(inner)
            if ASCII_LETTER_RE.search(converted):
                # Conservative phonetic policy: general English word like [hi] -> Drop!
                unpaired_en_drop = True
                return converted
            tags.append("unpaired_bracket_acronym_or_num")
            return converted

    text = _SINGLE_BRACKET_GROUP_RE.sub(_repl_single_bracket, text)

    if unpaired_en_drop:
        return drop("unpaired_english_in_phonetic")

    # -----------------------------------------------------------------------
    # Stage 5: Unbalanced Brackets, Slashless Noise Markers, Slashes & Punct
    # -----------------------------------------------------------------------
    # 5.1 Any surviving (, ), [, ], {, }, <, > is a half-deleted / broken bracket -> Conservative Drop!
    if UNBALANCED_BRACKET_RE.search(text):
        return drop("unbalanced_bracket")

    # 5.2 Slash-omitted standalone lowercase u -> Drop; standalone lowercase o, b, l, n -> Strip
    if re.search(r"(?:^|\s)u(?=\s|$|[.,?!~])", text):
        return drop("unintelligible_u")

    if _SLASHLESS_NOISE_RE.search(text):
        text = _SLASHLESS_NOISE_RE.sub(" ", text)
        tags.append("slashless_noise_tag")

    # 5.3 Mode-specific acronym / digit normalization on naked text
    if mode == "phonetic":
        if re.search(r"[A-Za-z0-9%℃]", text):
            converted, changed = _convert_known_acronyms_and_numbers_phonetic(text)
            if changed:
                tags.append("naked_acronym_or_num_phonetic")
            text = converted
            if ASCII_LETTER_RE.search(text):
                return drop("unpaired_english_in_phonetic")
    else:
        if re.search(r"[a-z0-9%℃,&$]|a\s*/\s*s", text, re.IGNORECASE):
            text = _AS_SLASH_RE.sub(_remove_slash, text)
            text = _DIGIT_COMMA_RE.sub("", text)
            text = _DIGIT_DECIMAL_RE.sub(r"\1점\2", text)
            text = (
                text.replace("%", "퍼센트")
                .replace("℃", "도")
                .replace("&", "앤")
                .replace("$", "달러")
            )
            text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "", text)

    # The remaining noise markers are gone, so the spoken letters can be restored.
    text = text.translate(_RESTORE_LETTERS)

    # 5.4 Stray slashes (/ alone, trailing hesitation 어/, or Hangul list 월/수/금)
    if "/" in text:
        # Hangul/Hangul (e.g. 월/수/금) -> space
        text, n1 = re.subn(r"(?<=[가-힣A-Za-z0-9])/+(?=[가-힣A-Za-z0-9])", " ", text)
        # Trailing hesitation slash (어/) or standalone slash (/ , //)
        text, n2 = re.subn(
            r"(?:(?<=[가-힣A-Za-z0-9])\s*/+(?=\s|$|[.,?!~]))|(?:(?:^|\s)/+(?=\s|$|[.,?!~]))",
            " ",
            text,
        )
        if n1 + n2 > 0:
            tags.append("stray_slash")

    # 5.5 ETRI disfluency marks (+, single *) and standard punctuation
    if "+" in text or "*" in text:
        text = re.sub(r"[\+\*]+", " ", text)
        tags.append("disfluency_mark")

    # Strip quotes/apostrophes cleanly, turn sentence punctuation into spaces
    text = re.sub(r"['\"“”‘’`]", "", text)
    text = re.sub(
        r"[~…]+", ".", text
    )  # trailing-off marks end the phrase like a period
    text = re.sub(r"[·:;\-_]+", " ", text)
    # Keep . , ? ! : one mark per run, glued to the previous word, drop marks with no word before them
    text = re.sub(r"\s*([.,?!])[.,?!\s]*", r"\1 ", text)
    text = re.sub(r"(?:^|(?<=\s))[.,?!]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # -----------------------------------------------------------------------
    # Stage 6: Final Strict Regex Verification & CPS Quality Gate
    # -----------------------------------------------------------------------
    is_valid, fail_reason = verify_cleaned_text(text, mode=mode)
    if not is_valid:
        return drop(fail_reason or "final_regex_failed")

    # Leftover noise-tag typo as the first token (I/P/UL/0 + Hangul); "0 점 5" is a real number.
    upper = text.upper()
    if _LEADING_NOISE_RESIDUE_RE.match(upper) or _MID_NOISE_RESIDUE_RE.search(upper):
        return drop("noise_residue")

    if duration is not None:
        num_chars = len(re.sub(r"[ .,?!]", "", text))
        cps = num_chars / duration if duration > 0 else 0.0
        if cps < min_cps or cps > max_cps:
            return drop("cps_outlier")

    return CleanResult(
        text=text,
        dropped=False,
        drop_reason=None,
        recovered_tags=tuple(dict.fromkeys(tags)),
    )


def read_text_with_fallback(path: Path) -> str:
    """Read a transcript file. AIHub archives mix UTF-8 and CP949 files."""
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")

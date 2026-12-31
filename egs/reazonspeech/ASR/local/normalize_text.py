# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Text normalization for ReazonSpeech that keeps punctuation.

Full-width and half-width forms are handled exactly like in
lhotse.recipes.reazonspeech.normalize(): only full-width letters and digits are
converted (to half-width), while punctuation and katakana keep their width.
Numbers become kanji, also like in lhotse. The difference is that lhotse removes
most punctuation, whereas only quotation marks are removed here.
"""

import re

import num2words
from lhotse.recipes.reazonspeech import ZEN2HAN

QUOTES = "「」『』｢｣"

REMOVE_QUOTES = str.maketrans("", "", QUOTES)

# Everything ignored by local/score_without_punctuation.py
PUNCTUATION = "。｡、､.．,，?？!！・･…‥⋯"


def normalize(text: str) -> str:
    # Japanese is written without spaces. Dropping every kind of whitespace
    # (incl. the full-width U+3000) here keeps it out of tokens.txt, whose format
    # is whitespace-separated.
    text = "".join(text.split())
    text = text.translate(ZEN2HAN).translate(REMOVE_QUOTES)
    # Different ways to write an ellipsis: "...", "‥" and "……" -> "…"
    text = re.sub(r"\.{3,}|[…‥⋯]+", "…", text)
    # 1,000 -> 1000, but keep other commas.
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    return re.sub(
        r"\d+(?:\.\d+)?", lambda m: num2words.num2words(m.group(0), lang="ja"), text
    )


def remove_punctuation(text: str) -> str:
    return "".join(c for c in text if c not in PUNCTUATION)

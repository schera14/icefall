#!/usr/bin/env python3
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
Compute CER with and without punctuation from the recogs-*.txt files written by
the decoding scripts. A missing or extra punctuation mark counts as an error in
the CER they print; use the number without punctuation to judge recognition.

Usage:

./local/score_without_punctuation.py zipformer_8k/exp-char/greedy_search/recogs-*.txt
"""

import argparse
import ast
from pathlib import Path

import kaldialign
from normalize_text import remove_punctuation


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("recogs", type=Path, nargs="+")
    return parser.parse_args()


def read_recogs(path: Path):
    """Yield (ref, hyp) strings."""
    ref = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            _, content = line.rstrip("\n").split(":\t", maxsplit=1)
            kind, tokens = content.split("=", maxsplit=1)
            text = "".join(ast.literal_eval(tokens))
            if kind == "ref":
                ref = text
            else:
                yield ref, text


def cer(pairs) -> float:
    errors, total = 0, 0
    for ref, hyp in pairs:
        errors += kaldialign.edit_distance(list(ref), list(hyp))["total"]
        total += len(ref)
    return 100 * errors / max(total, 1)


def main():
    print("CER\tCER without punctuation\tfile")
    for path in get_args().recogs:
        pairs = list(read_recogs(path))
        no_punct = [(remove_punctuation(r), remove_punctuation(h)) for r, h in pairs]
        print(f"{cer(pairs):.2f}\t{cer(no_punct):.2f}\t{path}")


if __name__ == "__main__":
    main()

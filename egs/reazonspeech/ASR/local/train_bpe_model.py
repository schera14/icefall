#!/usr/bin/env python3
# Copyright    2021  Xiaomi Corp.        (authors: Fangjun Kuang)
#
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


# You can install sentencepiece via:
#
#  pip install sentencepiece
#
# Due to an issue reported in
# https://github.com/google/sentencepiece/pull/642#issuecomment-857972030
#
# Please install a version >=0.1.96

import argparse
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict

import sentencepiece as spm


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lang-dir",
        type=str,
        help="""Input and output directory.
        The generated bpe.model is saved to this directory.
        """,
    )

    parser.add_argument(
        "--transcript",
        type=str,
        help="Training transcript.",
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        help="Vocabulary size for BPE training",
    )

    parser.add_argument(
        "--character-coverage",
        type=float,
        default=0.9995,
        help="""Used only if the transcript has more distinct characters than fit
        into --vocab-size. It is the fraction of characters covered by the model;
        the rarest characters become <unk>. Otherwise all characters are kept.""",
    )

    parser.add_argument(
        "--input-sentence-size",
        type=int,
        default=10000000,
        help="Number of randomly sampled sentences used to train the model.",
    )

    return parser.parse_args()


def generate_tokens(lang_dir: Path):
    """
    Generate the tokens.txt from a bpe model.
    """
    sp = spm.SentencePieceProcessor()
    sp.load(str(lang_dir / "bpe.model"))
    token2id: Dict[str, int] = {sp.id_to_piece(i): i for i in range(sp.vocab_size())}
    with open(lang_dir / "tokens.txt", "w", encoding="utf-8") as f:
        for sym, i in token2id.items():
            f.write(f"{sym} {i}\n")


def main():
    args = get_args()
    vocab_size = args.vocab_size
    lang_dir = Path(args.lang_dir)

    model_type = "unigram"

    model_prefix = f"{lang_dir}/{model_type}_{vocab_size}"
    train_text = args.transcript
    character_coverage = args.character_coverage
    input_sentence_size = args.input_sentence_size

    user_defined_symbols = ["<blk>", "<sos/eos>"]
    unk_id = len(user_defined_symbols)
    # Note: unk_id is fixed to 2.
    # If you change it, you should also change other
    # places that are using it.

    # sentencepiece also needs its word boundary symbol.
    chars = Counter()
    with open(train_text, encoding="utf-8") as f:
        for line in f:
            chars.update(line.strip())
    num_required = len(set(chars) | {"\u2581"}) + len(user_defined_symbols) + 1
    if num_required <= vocab_size:
        # Keep every character, even if it is not in the sampled sentences.
        required_chars = "".join(sorted(chars))
        logging.info(f"Keeping all {len(chars)} distinct characters")
    else:
        required_chars = ""
        # Leave room for multi-character pieces: single characters take at most
        # 80% of the vocab.
        top = chars.most_common(int(0.8 * vocab_size))
        max_coverage = sum(n for _, n in top) / sum(chars.values())
        character_coverage = min(character_coverage, max_coverage)
        logging.warning(
            f"{len(chars)} distinct characters do not fit into {vocab_size} tokens. "
            f"Using character coverage {character_coverage:.5f}: rare characters become "
            "<unk>. Increase the vocab size to keep them."
        )

    model_file = Path(model_prefix + ".model")
    if not model_file.is_file():
        spm.SentencePieceTrainer.train(
            input=train_text,
            vocab_size=vocab_size,
            model_type=model_type,
            model_prefix=model_prefix,
            input_sentence_size=input_sentence_size,
            shuffle_input_sentence=True,
            character_coverage=character_coverage,
            required_chars=required_chars,
            # Keep the text as it is, so that CER is comparable with characters.
            normalization_rule_name="identity",
            # Small subsets may not have enough distinct pieces.
            hard_vocab_limit=False,
            user_defined_symbols=user_defined_symbols,
            unk_id=unk_id,
            bos_id=-1,
            eos_id=-1,
        )
    else:
        print(f"{model_file} exists - skipping")
        return

    shutil.copyfile(model_file, f"{lang_dir}/bpe.model")

    generate_tokens(lang_dir)
    (lang_dir / "lang_type").write_text("bpe")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    main()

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
Turn the 16 kHz manifests written by `lhotse prepare reazonspeech` and
`lhotse prepare musan` into 8 kHz, audio-only cut manifests for on-the-fly
feature extraction.

No audio or feature is written to disk. `resample()` only records the transform
in the manifest and lhotse applies it whenever a cut is loaded.

Input:   {src-dir}/reazonspeech_cuts_{train,dev,test}.jsonl.gz
         {src-dir}/musan_recordings_{music,noise,speech}.jsonl.gz
Output:  {output-dir}/reazonspeech_cuts_train.jsonl (not compressed, see below)
         {output-dir}/reazonspeech_cuts_{dev,test}.jsonl.gz
         {output-dir}/musan_cuts.jsonl.gz

The training manifest is plain JSONL because lhotse>=2.0 can save the state of a
sampler, which icefall does in every checkpoint, only for indexed manifests.
prepare_8k.sh creates the index after shuffling.
"""

import argparse
import logging
import unicodedata
from collections import Counter
from pathlib import Path

from lhotse import CutSet, load_manifest_lazy
from lhotse.recipes.utils import read_manifests_if_cached
from normalize_text import normalize


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--src-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests_8k"))
    parser.add_argument("--sampling-rate", type=int, default=8000)
    parser.add_argument(
        "--dataset", choices=["reazonspeech", "musan"], default="reazonspeech"
    )
    return parser.parse_args()


def prepare_reazonspeech(src_dir: Path, output_dir: Path, sampling_rate: int):
    for part in ("train", "dev", "test"):
        src = src_dir / f"reazonspeech_cuts_{part}.jsonl.gz"
        suffix = "jsonl" if part == "train" else "jsonl.gz"
        dst = output_dir / f"reazonspeech_cuts_{part}.{suffix}"
        num_kept, num_empty = 0, 0
        symbols = Counter()
        with CutSet.open_writer(dst, overwrite=True) as writer:
            for cut in load_manifest_lazy(src):
                assert len(cut.supervisions) == 1, cut.id
                text = normalize(cut.supervisions[0].text)
                if not any(c.isalnum() for c in text):
                    num_empty += 1
                    continue
                assert cut.supervisions[0].end <= cut.duration + 1e-3, cut.id
                cut = cut.drop_features().resample(sampling_rate)
                cut.supervisions[0].text = text
                writer.write(cut)
                num_kept += 1
                symbols.update(c for c in text if unicodedata.category(c)[0] in "PS")
        logging.info(f"{dst}: kept {num_kept} cuts, dropped {num_empty} without text")
        logging.info(f"Punctuation and symbols in {part}: {symbols.most_common()}")


def prepare_musan(src_dir: Path, output_dir: Path, sampling_rate: int):
    parts = ("music", "speech", "noise")
    manifests = read_manifests_if_cached(
        dataset_parts=parts, output_dir=src_dir, prefix="musan", suffix="jsonl.gz"
    )
    assert manifests is not None and len(manifests) == len(parts), manifests

    # Same chunking as local/compute_fbank_musan.py: 5 to 10 seconds.
    cuts = CutSet.from_cuts(
        cut
        for part in parts
        for cut in CutSet.from_manifests(recordings=manifests[part]["recordings"])
        .resample(sampling_rate)
        .cut_into_windows(10.0)
        .filter(lambda c: c.duration > 5)
    )
    dst = output_dir / "musan_cuts.jsonl.gz"
    cuts.to_file(dst)
    logging.info(f"{dst}: {len(cuts)} cuts")


def main():
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "musan":
        prepare_musan(args.src_dir, args.output_dir, args.sampling_rate)
    else:
        prepare_reazonspeech(args.src_dir, args.output_dir, args.sampling_rate)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    main()

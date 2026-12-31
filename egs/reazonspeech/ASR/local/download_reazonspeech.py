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
Download ReazonSpeech like `lhotse download reazonspeech`, but keep the original
transcription. lhotse's version removes punctuation before it writes
dataset.json. Here the text is normalized later, by local/prepare_cuts_8k.py.

The audio goes to the same cache as with lhotse, {target-dir}/ReazonSpeech, so
nothing is downloaded twice. The output,
{target-dir}/ReazonSpeech_raw_text/{subset}/dataset.json, has the format expected by
`lhotse prepare reazonspeech`.
"""

import argparse
import logging
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--subset", type=str, default="large")
    parser.add_argument("--num-jobs", type=int, default=1)
    parser.add_argument("target_dir", type=Path)
    return parser.parse_args()


def format_example(example: dict, idx: int) -> dict:
    path = example["audio"]["path"]
    return {
        "id": str(idx),
        "audio_filepath": path,
        "text": example["transcription"],
        "duration": sf.info(path).duration,
    }


def main():
    args = get_args()
    ds = load_dataset(
        "reazon-research/reazonspeech",
        args.subset,
        trust_remote_code=True,
        cache_dir=str(args.target_dir / "ReazonSpeech"),
        num_proc=args.num_jobs,
    )["train"]

    # Only the path is needed, so do not decode the audio.
    ds = ds.cast_column("audio", Audio(decode=False))
    ds = ds.map(
        format_example,
        with_indices=True,
        remove_columns=ds.column_names,
        num_proc=args.num_jobs,
    )

    output_dir = args.target_dir / "ReazonSpeech_raw_text" / args.subset
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = output_dir / "dataset.json.tmp"
    ds.to_json(
        tmp,
        num_proc=args.num_jobs,
        force_ascii=False,
        indent=4,
        lines=False,
        batch_size=ds.num_rows,
    )
    tmp.rename(output_dir / "dataset.json")
    logging.info(f"Wrote {ds.num_rows} utterances to {output_dir / 'dataset.json'}")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    main()

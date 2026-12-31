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
Precompute 80-dim fbank for training with `--on-the-fly-feats 0`. Optional:
the default is to compute features on-the-fly.

The telephone codec is applied to ReazonSpeech once, here, and is thus the same
in every epoch. MUSAN gets no codec, like with on-the-fly features, and it is
mixed with the speech in the feature domain during training.

Input:   {src-dir}/reazonspeech_cuts_train.jsonl
         {src-dir}/reazonspeech_cuts_{dev,test}.jsonl.gz
         {src-dir}/musan_cuts.jsonl.gz
Output:  the same file names in {output-dir}, with features stored next to them.
"""

import argparse
import logging
import sys
from functools import partial
from pathlib import Path

import torch
from lhotse import LilcomChunkyWriter, load_manifest_lazy

# Use the very same fbank settings as training and decoding.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "zipformer_8k"))
from asr_datamodule import apply_narrowband, get_fbank_extractor  # noqa: E402

# Torch's thread pool is very slow in multiprocessing settings.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--src-dir", type=Path, default=Path("data/manifests_8k"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fbank_8k"))
    parser.add_argument(
        "--codec",
        type=str,
        default="mulaw",
        help="Codec applied to ReazonSpeech (train, dev and test). "
        "An empty string disables it.",
    )
    parser.add_argument("--num-workers", type=int, default=15)
    parser.add_argument(
        "--batch-duration",
        type=float,
        default=1000.0,
        help="Seconds of audio processed per batch.",
    )
    return parser.parse_args()


def compute(src: Path, dst: Path, codec: str, args) -> None:
    if dst.is_file():
        logging.info(f"{dst} exists, skipping")
        return
    logging.info(f"Computing fbank for {src} (codec: {codec or 'none'})")
    cuts = load_manifest_lazy(src)
    if codec:
        cuts = cuts.map(partial(apply_narrowband, codec=codec))
    name = dst.name.split(".")[0].replace("_cuts", "_feats")
    # Write to a temporary manifest first, so that an interrupted run is redone.
    tmp = dst.with_name("tmp_" + dst.name)
    cuts.compute_and_store_features_batch(
        extractor=get_fbank_extractor(),
        storage_path=args.output_dir / name,
        manifest_path=tmp,
        batch_duration=args.batch_duration,
        num_workers=args.num_workers,
        storage_type=LilcomChunkyWriter,
        overwrite=True,
    )
    tmp.rename(dst)


def main():
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "reazonspeech_cuts_train.jsonl",
        "reazonspeech_cuts_dev.jsonl.gz",
        "reazonspeech_cuts_test.jsonl.gz",
    ]:
        compute(args.src_dir / name, args.output_dir / name, args.codec, args)
    compute(
        args.src_dir / "musan_cuts.jsonl.gz",
        args.output_dir / "musan_cuts.jsonl.gz",
        "",
        args,
    )


if __name__ == "__main__":
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    logging.basicConfig(format=formatter, level=logging.INFO)
    main()

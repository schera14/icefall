#!/usr/bin/env python3
# Copyright    2021  Xiaomi Corp.        (authors: Fangjun Kuang)
# Copyright    2026  (ktelspeech recipe authors)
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
"""
This file computes 8 kHz fbank features of the ktelspeech datasets.
It looks for manifests in the directory data/manifests.

The generated fbank features are saved in data/fbank.
"""

import argparse
import logging
import os
import shutil
from pathlib import Path

import torch
from lhotse import CutSet, Fbank, FbankConfig, LilcomChunkyWriter
from lhotse.recipes.utils import read_manifests_if_cached

from icefall.utils import get_executor, str2bool

# Torch's multithreaded behavior needs to be disabled or
# it wastes a lot of CPU and slow things down.
# Do this outside of main() in case it needs to take effect
# even when we are not invoking the main (e.g. when spawning subprocesses).
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

SAMPLING_RATE = 8000
NUM_MEL_BINS = 80


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--dataset",
        default="aihub_100",
        choices=["aihub_100", "aihub_571"],
        help="Prefix of the manifest files",
    )

    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))

    parser.add_argument("--output-dir", type=Path, default=Path("data/fbank"))

    parser.add_argument(
        "--partitions",
        nargs="+",
        default=["dev", "test", "train"],
        choices=["dev", "test", "train"],
        help="Partitions to compute, in this order",
    )

    parser.add_argument(
        "--perturb-speed",
        type=str2bool,
        default=True,
        help="Perturb speed with factor 0.9 and 1.1 on train subset.",
    )

    parser.add_argument("--num-jobs", type=int, default=15)

    return parser.parse_args()


def compute_fbank_ktelspeech(args):
    # Partitions with a cuts file are finished. Do not load their manifests.
    partitions = []
    for part in args.partitions:
        if (args.output_dir / f"{args.dataset}_cuts_{part}.jsonl.gz").is_file():
            logging.info(f"{part} already exists - skipping.")
        else:
            partitions.append(part)
    if not partitions:
        return

    manifests = read_manifests_if_cached(
        dataset_parts=partitions,
        output_dir=args.manifest_dir,
        prefix=args.dataset,
        suffix="jsonl.gz",
    )
    if manifests is None or len(manifests) != len(partitions):
        raise FileNotFoundError(
            f"Could not find the manifests of {partitions} in {args.manifest_dir}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    extractor = Fbank(
        FbankConfig(sampling_rate=SAMPLING_RATE, num_mel_bins=NUM_MEL_BINS)
    )
    num_jobs = min(args.num_jobs, os.cpu_count())

    with get_executor() as ex:  # Initialize the executor only once.
        for part in partitions:
            m = manifests[part]
            logging.info(f"Processing {part}")

            storage_path = args.output_dir / f"{args.dataset}_feats_{part}"
            if storage_path.exists():
                # The writer appends, so remove what an interrupted run has left.
                logging.info(f"Removing incomplete features: {storage_path}")
                shutil.rmtree(storage_path)

            cut_set = CutSet.from_manifests(
                recordings=m["recordings"],
                supervisions=m["supervisions"],
            )
            if part == "train" and args.perturb_speed:
                logging.info("Doing speed perturb")
                cut_set = (
                    cut_set + cut_set.perturb_speed(0.9) + cut_set.perturb_speed(1.1)
                )
            cut_set = cut_set.compute_and_store_features(
                extractor=extractor,
                storage_path=str(storage_path),
                # when an executor is specified, make more partitions
                num_jobs=num_jobs if ex is None else max(80, num_jobs),
                executor=ex,
                storage_type=LilcomChunkyWriter,
            )
            cut_set.to_file(args.output_dir / f"{args.dataset}_cuts_{part}.jsonl.gz")


if __name__ == "__main__":
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"

    logging.basicConfig(format=formatter, level=logging.INFO)
    args = get_args()
    logging.info(vars(args))
    compute_fbank_ktelspeech(args)

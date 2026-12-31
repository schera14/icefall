# Copyright      2021  Piotr Żelasko
# Copyright      2022  Xiaomi Corporation     (Author: Mingshuang Luo)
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


import argparse
import inspect
import logging
import random
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from lhotse import CutSet, Fbank, FbankConfig, load_manifest, load_manifest_lazy
from lhotse.cut import Cut
from lhotse.dataset import (
    CutConcatenate,
    CutMix,
    DynamicBucketingSampler,
    K2SpeechRecognitionDataset,
    SimpleCutSampler,
    SpecAugment,
)
from lhotse.dataset.input_strategies import OnTheFlyFeatures, PrecomputedFeatures
from lhotse.utils import fix_random_seed
from torch.utils.data import DataLoader

from icefall.utils import str2bool


class _SeedWorkers:
    def __init__(self, seed: int):
        self.seed = seed

    def __call__(self, worker_id: int):
        fix_random_seed(self.seed + worker_id)


# Telephone audio is 8 kHz. Every script of this recipe gets its features from
# get_fbank_extractor(), so that training and decoding cannot diverge.
SAMPLING_RATE = 8000
NUM_MEL_BINS = 80


def get_fbank_extractor() -> Fbank:
    # The default high_freq=-400 is relative to Nyquist, i.e., 3600 Hz here.
    return Fbank(FbankConfig(sampling_rate=SAMPLING_RATE, num_mel_bins=NUM_MEL_BINS))


def apply_narrowband(cut: Cut, codec: str) -> Cut:
    """Pass a cut through lhotse's telephone codec and keep it at 8 kHz."""
    return cut.narrowband(codec=codec, restore_orig_sr=False, affix_id=False)


class RandomNarrowband:
    """Cut transform that applies `apply_narrowband()` with probability p.

    It has to run before CutMix, because lhotse supports narrowband() for
    plain recordings only and not for mixed cuts.
    """

    def __init__(self, codecs: List[str], p: float):
        self.codecs = codecs
        self.p = p

    def __call__(self, cuts: CutSet) -> CutSet:
        return CutSet.from_cuts(
            (
                apply_narrowband(c, random.choice(self.codecs))
                if random.random() < self.p
                else c
            )
            for c in cuts
        )


class ReazonSpeechAsrDataModule:
    """
    DataModule for k2 ASR experiments on 8 kHz ReazonSpeech.
    Features are computed on-the-fly from audio by default, or read from disk
    with --on-the-fly-feats 0 (see local/compute_fbank_8k.py).

    It contains all the common data pipeline modules used in ASR
    experiments, e.g.:
    - dynamic batch size,
    - bucketing samplers,
    - cut concatenation,
    - augmentation,
    - on-the-fly feature extraction

    This class should be derived for specific corpora used in ASR tasks.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args
        if args.manifest_dir is None:
            args.manifest_dir = Path(
                "data/manifests_8k" if args.on_the_fly_feats else "data/fbank_8k"
            )

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser):
        group = parser.add_argument_group(
            title="ASR data related options",
            description="These options are used for the preparation of "
            "PyTorch DataLoaders from Lhotse CutSet's -- they control the "
            "effective batch sizes, sampling strategies, applied data "
            "augmentations, etc.",
        )
        group.add_argument(
            "--manifest-dir",
            type=Path,
            default=None,
            help="Path to directory with train/valid/test cuts. Defaults to "
            "data/manifests_8k, or data/fbank_8k with --on-the-fly-feats 0.",
        )
        group.add_argument(
            "--on-the-fly-feats",
            type=str2bool,
            default=True,
            help="When enabled, compute fbank from audio while training. "
            "Otherwise read the fbank stored by stage 6 of prepare_8k.sh. "
            "The codec is then fixed at that time: --narrowband-* options and "
            "--eval-narrowband-codec are ignored.",
        )
        group.add_argument(
            "--max-duration",
            type=int,
            default=800.0,
            help="Maximum pooled recordings duration (seconds) in a "
            "single batch. You can reduce it if it causes CUDA OOM.",
        )
        group.add_argument(
            "--bucketing-sampler",
            type=str2bool,
            default=True,
            help="When enabled, the batches will come from buckets of "
            "similar duration (saves padding frames).",
        )
        group.add_argument(
            "--num-buckets",
            type=int,
            default=30,
            help="The number of buckets for the DynamicBucketingSampler"
            "(you might want to increase it for larger datasets).",
        )
        group.add_argument(
            "--concatenate-cuts",
            type=str2bool,
            default=False,
            help="When enabled, utterances (cuts) will be concatenated "
            "to minimize the amount of padding.",
        )
        group.add_argument(
            "--duration-factor",
            type=float,
            default=1.0,
            help="Determines the maximum duration of a concatenated cut "
            "relative to the duration of the longest cut in a batch.",
        )
        group.add_argument(
            "--gap",
            type=float,
            default=1.0,
            help="The amount of padding (in seconds) inserted between "
            "concatenated cuts. This padding is filled with noise when "
            "noise augmentation is used.",
        )
        group.add_argument(
            "--shuffle",
            type=str2bool,
            default=True,
            help="When enabled (=default), the examples will be "
            "shuffled for each epoch.",
        )
        group.add_argument(
            "--drop-last",
            type=str2bool,
            default=True,
            help="Whether to drop last batch. Used by sampler.",
        )
        group.add_argument(
            "--return-cuts",
            type=str2bool,
            default=True,
            help="When enabled, each batch will have the "
            "field: batch['supervisions']['cut'] with the cuts that "
            "were used to construct it.",
        )

        group.add_argument(
            "--num-workers",
            type=int,
            default=2,
            help="The number of training dataloader workers that "
            "collect the batches.",
        )

        group.add_argument(
            "--enable-spec-aug",
            type=str2bool,
            default=True,
            help="When enabled, use SpecAugment for training dataset.",
        )

        group.add_argument(
            "--spec-aug-time-warp-factor",
            type=int,
            default=80,
            help="Used only when --enable-spec-aug is True. "
            "It specifies the factor for time warping in SpecAugment. "
            "Larger values mean more warping. "
            "A value less than 1 means to disable time warp.",
        )

        group.add_argument(
            "--enable-musan",
            type=str2bool,
            default=True,
            help="When enabled, select noise from MUSAN and mix it"
            "with training dataset. ",
        )

        group.add_argument(
            "--narrowband-codecs",
            type=str,
            default="mulaw",
            help="Comma separated codecs for lhotse's narrowband effect. One of "
            "them is chosen at random per utterance. Supported: mulaw (G.711 "
            "mu-law) and lpc10 (needs libspandsp).",
        )

        group.add_argument(
            "--narrowband-prob",
            type=float,
            default=1.0,
            help="Probability of applying the narrowband effect to a training "
            "utterance. 0 disables it; the audio is still 8 kHz.",
        )

        group.add_argument(
            "--eval-narrowband-codec",
            type=str,
            default="mulaw",
            help="Codec applied to all dev and test utterances, so that they "
            "sound like calls. Use an empty string for real telephone audio.",
        )

    def train_dataloaders(
        self,
        cuts_train: CutSet,
        sampler_state_dict: Optional[Dict[str, Any]] = None,
    ) -> DataLoader:
        """
        Args:
          cuts_train:
            CutSet for training.
          sampler_state_dict:
            The state dict for the training sampler.
        """
        transforms = []
        if self.args.enable_musan:
            logging.info("Enable MUSAN")
            logging.info("About to get Musan cuts")
            cuts_musan = load_manifest(self.args.manifest_dir / "musan_cuts.jsonl.gz")
            transforms.append(
                CutMix(cuts=cuts_musan, p=0.5, snr=(10, 20), preserve_id=True)
            )
        else:
            logging.info("Disable MUSAN")

        use_narrowband = self.args.on_the_fly_feats and self.args.narrowband_prob > 0
        if not self.args.on_the_fly_feats:
            # The codec was applied when the features were computed.
            logging.info("Using precomputed features")
        elif use_narrowband:
            codecs = self.args.narrowband_codecs.split(",")
            logging.info(
                f"Enable narrowband: {codecs} with p={self.args.narrowband_prob}"
            )
            transforms.insert(0, RandomNarrowband(codecs, self.args.narrowband_prob))
        else:
            logging.info("Disable narrowband")

        if self.args.concatenate_cuts:
            logging.info(
                f"Using cut concatenation with duration factor "
                f"{self.args.duration_factor} and gap {self.args.gap}."
            )
            # Cut concatenation should come before mixing noise in, so that the
            # noise fills the gaps between different utterances. It has to come
            # after narrowband, which does not support mixed cuts.
            transforms.insert(
                1 if use_narrowband else 0,
                CutConcatenate(
                    duration_factor=self.args.duration_factor, gap=self.args.gap
                ),
            )

        input_transforms = []
        if self.args.enable_spec_aug:
            logging.info("Enable SpecAugment")
            logging.info(f"Time warp factor: {self.args.spec_aug_time_warp_factor}")
            # Set the value of num_frame_masks according to Lhotse's version.
            # In different Lhotse's versions, the default of num_frame_masks is
            # different.
            num_frame_masks = 10
            num_frame_masks_parameter = inspect.signature(
                SpecAugment.__init__
            ).parameters["num_frame_masks"]
            if num_frame_masks_parameter.default == 1:
                num_frame_masks = 2
            logging.info(f"Num frame mask: {num_frame_masks}")
            input_transforms.append(
                SpecAugment(
                    time_warp_factor=self.args.spec_aug_time_warp_factor,
                    num_frame_masks=num_frame_masks,
                    features_mask_size=27,
                    num_feature_masks=2,
                    frames_mask_size=100,
                )
            )
        else:
            logging.info("Disable SpecAugment")

        logging.info("About to create train dataset")
        if self.args.on_the_fly_feats:
            input_strategy = OnTheFlyFeatures(get_fbank_extractor())
        else:
            input_strategy = PrecomputedFeatures()
        train = K2SpeechRecognitionDataset(
            input_strategy=input_strategy,
            cut_transforms=transforms,
            input_transforms=input_transforms,
            return_cuts=self.args.return_cuts,
        )

        if self.args.bucketing_sampler:
            logging.info("Using DynamicBucketingSampler.")
            train_sampler = DynamicBucketingSampler(
                cuts_train,
                max_duration=self.args.max_duration,
                shuffle=self.args.shuffle,
                num_buckets=self.args.num_buckets,
                buffer_size=self.args.num_buckets * 5000,
                drop_last=self.args.drop_last,
            )
        else:
            logging.info("Using SimpleCutSampler.")
            train_sampler = SimpleCutSampler(
                cuts_train,
                max_duration=self.args.max_duration,
                shuffle=self.args.shuffle,
            )
        logging.info("About to create train dataloader")

        if sampler_state_dict is not None:
            logging.info("Loading sampler state dict")
            train_sampler.load_state_dict(sampler_state_dict)

        # 'seed' is derived from the current random state, which will have
        # previously been set in the main process.
        seed = torch.randint(0, 100000, ()).item()
        worker_init_fn = _SeedWorkers(seed)

        train_dl = DataLoader(
            train,
            sampler=train_sampler,
            batch_size=None,
            num_workers=self.args.num_workers,
            persistent_workers=False,
            worker_init_fn=worker_init_fn,
        )

        return train_dl

    def valid_dataloaders(self, cuts_valid: CutSet) -> DataLoader:
        transforms = []
        if self.args.concatenate_cuts:
            transforms = [
                CutConcatenate(
                    duration_factor=self.args.duration_factor, gap=self.args.gap
                )
            ] + transforms

        logging.info("About to create dev dataset")
        validate = K2SpeechRecognitionDataset(
            cut_transforms=transforms,
            input_strategy=self._eval_input_strategy(),
            return_cuts=self.args.return_cuts,
        )
        valid_sampler = DynamicBucketingSampler(
            cuts_valid,
            max_duration=self.args.max_duration,
            shuffle=False,
        )
        logging.info("About to create dev dataloader")
        valid_dl = DataLoader(
            validate,
            sampler=valid_sampler,
            batch_size=None,
            num_workers=2,
            persistent_workers=False,
        )

        return valid_dl

    def test_dataloaders(self, cuts: CutSet) -> DataLoader:
        logging.debug("About to create test dataset")
        test = K2SpeechRecognitionDataset(
            input_strategy=self._eval_input_strategy(),
            return_cuts=self.args.return_cuts,
        )
        sampler = DynamicBucketingSampler(
            cuts,
            max_duration=self.args.max_duration,
            shuffle=False,
        )
        logging.debug("About to create test dataloader")
        test_dl = DataLoader(
            test,
            batch_size=None,
            sampler=sampler,
            num_workers=self.args.num_workers,
        )
        return test_dl

    def _load_cuts(self, part: str) -> CutSet:
        # The training manifest is plain JSONL with an index (.idx) next to it.
        # lhotse>=2.0 needs the index to save the sampler state in checkpoints.
        suffix = "jsonl" if part == "train" else "jsonl.gz"
        path = self.args.manifest_dir / f"reazonspeech_cuts_{part}.{suffix}"
        logging.info(f"About to get {part} cuts from {path}")
        return load_manifest_lazy(path)

    def _eval_input_strategy(self):
        if self.args.on_the_fly_feats:
            return OnTheFlyFeatures(get_fbank_extractor())
        return PrecomputedFeatures()

    def _apply_eval_narrowband(self, cuts: CutSet) -> CutSet:
        if not self.args.on_the_fly_feats:
            # The codec is already part of the stored cuts (stage 6).
            return cuts
        codec = self.args.eval_narrowband_codec
        return cuts.map(partial(apply_narrowband, codec=codec)) if codec else cuts

    @lru_cache()
    def train_cuts(self) -> CutSet:
        return self._load_cuts("train")

    @lru_cache()
    def valid_cuts(self) -> CutSet:
        return self._apply_eval_narrowband(self._load_cuts("dev"))

    @lru_cache()
    def test_cuts(self) -> CutSet:
        return self._apply_eval_narrowband(self._load_cuts("test"))

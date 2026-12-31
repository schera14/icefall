#!/usr/bin/env python3
# Copyright 2026  (ktelspeech recipe authors)
# Licensed under the Apache License, Version 2.0 (the "License")
"""
Create lhotse manifests for the Korean telephone corpora of AIHub.

  --dataset aihub_100  AIHub 100 상담 음성
  --dataset aihub_571  AIHub 571 저음질 전화망 음성인식

Both are organized as {Training,Validation}/.../D*/J*/S*/*.wav, where S* is a
session. The transcripts are next to the wav files or in a parallel label tree
(원천데이터 and 라벨링데이터, TS_* and TL_*).

  - Files that are not 8 kHz are dropped, not resampled.
  - Transcripts are cleaned by text_cleaner.py. Utterances that cannot be cleaned
    reliably are dropped.
  - Training is used for train. The sessions of Validation are split into dev and
    test within each (D*, J*), so no session is in both.
  - The written manifests are read again and checked. A summary is saved to
    {dataset}_prep_report.json and examples to {dataset}_{dropped,recovered}_samples.tsv.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import logging
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import soundfile as sf
from lhotse import (
    AudioSource,
    Recording,
    RecordingSet,
    SupervisionSegment,
    SupervisionSet,
)
from lhotse.qa import validate_recordings_and_supervisions
from text_cleaner import clean_transcript, read_text_with_fallback, verify_cleaned_text

SAMPLING_RATE = 8000
MIN_DURATION = 1.0
MAX_DURATION = 20.0
# Characters per second
MIN_CPS = 0.5
MAX_CPS = 12.0

PARTITIONS = ("train", "dev", "test")

# Number of examples in the TSV files, per reason or tag
MAX_SAMPLES_PER_KEY = 50
MAX_SAMPLES_PER_SESSION = 15
# These two tags are the normal notation of the corpora, so show only a few.
COMMON_TAGS = ("dual_transcription", "standard_noise_tag")
MAX_COMMON_SAMPLES_PER_SESSION = 5

SPLIT_DIRS = {
    "Training": (
        "Training",
        "training",
        "1.Training",
        "01.Training",
        "1.데이터/1.Training",
        "01.데이터/1.Training",
        "01.데이터/Training",
    ),
    "Validation": (
        "Validation",
        "validation",
        "2.Validation",
        "02.Validation",
        "1.데이터/2.Validation",
        "01.데이터/2.Validation",
        "01.데이터/Validation",
    ),
}

RAW_TO_LABEL_NAMES = (
    ("01.원천데이터", "02.라벨링데이터"),
    ("1.원천데이터", "2.라벨링데이터"),
    ("원천데이터", "라벨링데이터"),
    ("원천", "라벨링"),
)


# ---------------------------------------------------------------------------
# Sessions and the train/dev/test split
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SessionDir:
    """A directory with the wav files of one session."""

    path: Path
    label_dir: Optional[Path]  # set if the transcripts are in a separate tree
    split: str  # "Training" or "Validation"
    domain: str  # e.g. "D60"
    category: str  # e.g. "J91"
    name: str  # e.g. "S000001"
    parents: Tuple[str, ...]  # directories between the split and the session


@dataclass(frozen=True)
class Session:
    path: Path
    label_dir: Optional[Path]
    domain: str
    uid: str  # unique within the dataset
    partition: str  # "train", "dev" or "test"


def _is_code(name: str, letter: str) -> bool:
    return name[:1].upper() == letter and name[1:].isdigit()


def _find_label_dir(session_dir: Path, root: Path) -> Optional[Path]:
    """
    Return the directory with the transcripts of a session if they are in a tree
    parallel to the audio, e.g. 01.원천데이터/TS_01/D01/J01/S000001 and
    02.라벨링데이터/TL_01/D01/J01/S000001. Return None if they are next to the audio.
    """
    if any(f.lower().endswith((".txt", ".json")) for f in os.listdir(session_dir)):
        return None

    def to_label_name(name: str) -> str:
        for raw, label in RAW_TO_LABEL_NAMES:
            if raw in name:
                name = name.replace(raw, label)
                break
        for raw, label in (("TS_", "TL_"), ("VS_", "VL_")):
            if name.startswith(raw):
                name = label + name[len(raw) :]
        return name

    parts = list(session_dir.relative_to(root).parts)
    label_parts = [to_label_name(p) for p in parts]

    # All names changed first, then only one of them.
    candidates = [label_parts]
    for i, name in enumerate(label_parts):
        candidates.append(parts[:i] + [name] + parts[i + 1 :])
    for candidate in candidates:
        label_dir = root.joinpath(*candidate)
        if label_dir != session_dir and label_dir.is_dir():
            return label_dir

    # The names above D*/J*/S* do not match, e.g. TS_01 and TL_all. Look for the same
    # D*/J*/S* below a label directory, starting from the closest one.
    d_index = next((i for i, p in enumerate(parts) if _is_code(p, "D")), 0)
    tail = Path(*parts[d_index:])
    for depth in range(d_index - 1, -1, -1):
        for sibling in sorted(root.joinpath(*parts[:depth]).iterdir()):
            is_label = (
                "라벨" in sibling.name
                or sibling.name.startswith(("TL", "VL"))
                or "label" in sibling.name.lower()
            )
            if not is_label or not sibling.is_dir():
                continue
            children = [p for p in sorted(sibling.iterdir()) if p.is_dir()]
            for parent in [sibling] + children:
                if (parent / tail).is_dir() and parent / tail != session_dir:
                    return parent / tail
    return None


def _find_session_dirs(corpus_dir: Path) -> List[SessionDir]:
    sessions = []
    for split, names in SPLIT_DIRS.items():
        root = next((corpus_dir / n for n in names if (corpus_dir / n).is_dir()), None)
        if root is None:
            logging.warning(f"No {split} directory in {corpus_dir}")
            continue

        wav_dirs = sorted(
            Path(cur_dir)
            for cur_dir, _, files in os.walk(root, followlinks=True)
            if any(f.lower().endswith(".wav") for f in files)
        )
        for wav_dir in wav_dirs:
            parts = wav_dir.relative_to(root).parts
            codes = {"D": "D00", "J": "J00", "S": parts[-1] if parts else "S000000"}
            for part in parts:
                for letter in codes:
                    if _is_code(part, letter):
                        codes[letter] = part.upper()
            sessions.append(
                SessionDir(
                    path=wav_dir,
                    label_dir=_find_label_dir(wav_dir, root),
                    split=split,
                    domain=codes["D"],
                    category=codes["J"],
                    name=codes["S"],
                    parents=parts[:-1],
                )
            )

    if not sessions:
        raise FileNotFoundError(
            f"No wav files found in {corpus_dir}/Training or {corpus_dir}/Validation"
        )
    return sessions


class _SessionUids:
    """
    Session IDs, D01_J01_S000001 by default. If a corpus uses the same name twice, the
    split and, if needed, the parent directories are added to all or the affected IDs.
    """

    def __init__(self, sessions: Sequence[SessionDir]):
        self.has_collision = self._has_duplicates(map(self._base, sessions))
        self.tagged_counts = Counter(map(self._tagged, sessions))
        self.used: Counter = Counter()
        if self.has_collision:
            logging.warning("Some sessions have the same name. Using longer IDs.")

    @staticmethod
    def _has_duplicates(names: Iterator[str]) -> bool:
        return any(n > 1 for n in Counter(names).values())

    @staticmethod
    def _base(s: SessionDir) -> str:
        return f"{s.domain}_{s.category}_{s.name}"

    @staticmethod
    def _tag(s: SessionDir) -> str:
        return "TR" if s.split == "Training" else "VA"

    def _tagged(self, s: SessionDir) -> str:
        return f"{self._tag(s)}_{self._base(s)}"

    def get(self, s: SessionDir) -> str:
        uid = self._tagged(s) if self.has_collision else self._base(s)
        if self.has_collision and self.tagged_counts[uid] > 1:
            parents = [
                re.sub(r"[^A-Za-z0-9]+", "", p)
                for p in s.parents
                if p.upper() not in (s.domain, s.category, s.name)
            ]
            uid = "_".join([self._tag(s), *filter(None, parents), self._base(s)])
        self.used[uid] += 1
        if self.used[uid] > 1:
            uid = f"{uid}_dup{self.used[uid]}"
        return uid


def split_sessions(
    corpus_dir: Path, seed: int = 42, val_dev_ratio: float = 0.7
) -> List[Session]:
    """
    Find all sessions and assign them to train, dev and test.

    Args:
      corpus_dir:
        It contains Training and Validation.
      seed:
        Seed for the dev/test split.
      val_dev_ratio:
        Fraction of the Validation sessions that go to dev. The rest is test.
    """
    if not 0.0 < val_dev_ratio < 1.0:
        raise ValueError(f"val_dev_ratio must be between 0 and 1: {val_dev_ratio}")

    session_dirs = _find_session_dirs(corpus_dir)
    uids = _SessionUids(session_dirs)
    sessions = []

    def add(s: SessionDir, partition: str) -> None:
        sessions.append(Session(s.path, s.label_dir, s.domain, uids.get(s), partition))

    groups = defaultdict(list)
    for s in session_dirs:
        if s.split == "Training":
            add(s, "train")
        else:
            groups[f"{s.domain}_{s.category}"].append(s)

    rng = random.Random(seed)
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda s: str(s.path))
        rng.shuffle(group)
        # Both dev and test get at least one session. A single session goes to dev.
        num_dev = min(len(group) - 1, round(len(group) * val_dev_ratio))
        num_dev = max(1, num_dev)
        for i, s in enumerate(group):
            add(s, "dev" if i < num_dev else "test")
    return sessions


# ---------------------------------------------------------------------------
# Session JSON files: speakers, and transcripts if there is no .txt file
# ---------------------------------------------------------------------------
def _first(item: Dict[str, Any], *keys: str) -> str:
    """Return the first non-empty value of the given keys."""
    for key in keys:
        value = item.get(key)
        if value and str(value).strip():
            return str(value).strip()
    return ""


def _stem(path: str) -> str:
    return Path(path.replace("\\", "/")).stem


def _json_text(item: Dict[str, Any], mode: str) -> str:
    # The first three hold the dual transcription. The other two hold one side each.
    if mode == "phonetic":
        sides = ("TransLabelText", "OrgLabelText")
    else:
        sides = ("OrgLabelText", "TransLabelText")
    return _first(item, "text", "LabelText", "form", *sides)


def _parse_json(
    data: Dict[str, Any], stem: str, mode: str
) -> Iterator[Tuple[str, str, str]]:
    """Yield (wav stem, speaker, text) from a session or an utterance JSON file."""
    dataset = data.get("dataSet")
    for dialogs in (
        data.get("dialogs"),
        dataset.get("dialogs") if isinstance(dataset, dict) else None,
        data.get("utterance"),
        data.get("utterances"),
    ):
        if isinstance(dialogs, list):
            break
    else:
        dialogs = None

    if dialogs is not None:
        for item in dialogs:
            if not isinstance(item, dict):
                continue
            path = _first(
                item, "audioPath", "AudioPath", "fileName", "filepath", "file_name"
            )
            speaker = _first(
                item, "speaker", "Speaker", "speakerId", "speaker_id", "speakerNumber"
            )
            yield (
                _stem(path) if path else _first(item, "id"),
                speaker,
                _json_text(item, mode),
            )
        return

    def section(key: str) -> Optional[Dict[str, Any]]:
        return data[key] if isinstance(data.get(key), dict) else None

    speaker_info = section("speaker_info")
    speaker_info_ko = section("화자정보")
    if speaker_info is not None:
        speaker = _first(speaker_info, "speaker_id", "id")
    elif speaker_info_ko is not None:
        speaker = _first(speaker_info_ko, "speaker", "id", "speakerId")
    else:
        speaker = _first(data, "speaker")

    utterance = section("발화정보")
    transcription = section("transcription") or section("전사정보")
    if transcription is not None:
        text = _json_text(transcription, mode)
    elif utterance is not None:
        text = _first(utterance, "stt", "script")
    else:
        text = _json_text(data, mode)

    filename = _first(utterance, "fileNm") if utterance is not None else ""
    yield (_stem(filename) if filename else stem), speaker, text


def _read_session_jsons(
    dirs: Sequence[Path], mode: str
) -> Tuple[Dict[str, str], Dict[str, str], int]:
    """
    Return:
      A tuple with the speakers and the texts, both indexed by wav stem, and the
      number of JSON files that could not be read.
    """
    speakers: Dict[str, str] = {}
    texts: Dict[str, str] = {}
    num_corrupt = 0
    for d in dirs:
        for name in sorted(f for f in os.listdir(d) if f.lower().endswith(".json")):
            try:
                data = json.loads(read_text_with_fallback(d / name))
            except (OSError, ValueError):
                num_corrupt += 1
                continue
            if not isinstance(data, dict):
                continue
            for stem, speaker, text in _parse_json(data, Path(name).stem, mode):
                if stem and speaker:
                    speakers.setdefault(stem, speaker)
                if stem and text:
                    texts.setdefault(stem, text)
    return speakers, texts, num_corrupt


# ---------------------------------------------------------------------------
# Utterances
# ---------------------------------------------------------------------------
class Stats:
    """Counts and examples for the report. Sessions are merged into a total."""

    def __init__(self, max_samples: int):
        self.max_samples = max_samples
        self.num_wavs = 0
        self.num_corrupt_jsons = 0
        self.sampling_rates: Counter = Counter()
        self.drops: Counter = Counter()
        self.drop_seconds: Counter = Counter()
        self.recoveries: Counter = Counter()
        self.dropped_samples: Dict[str, List[Tuple[str, ...]]] = defaultdict(list)
        self.recovered_samples: Dict[str, List[Tuple[str, ...]]] = defaultdict(list)

    def drop(self, reason: str, utt_id: str, info: str, seconds: float = 0.0) -> None:
        self.drops[reason] += 1
        self.drop_seconds[reason] += seconds
        if sum(map(len, self.dropped_samples.values())) < self.max_samples:
            self.dropped_samples[reason].append((utt_id, info))

    def recover(self, tag: str, utt_id: str, raw: str, cleaned: str) -> None:
        self.recoveries[tag] += 1
        limit = self.max_samples
        if tag in COMMON_TAGS:
            limit = MAX_COMMON_SAMPLES_PER_SESSION
        if sum(map(len, self.recovered_samples.values())) < limit:
            self.recovered_samples[tag].append((utt_id, raw, cleaned))

    def merge(self, other: "Stats") -> None:
        self.num_wavs += other.num_wavs
        self.num_corrupt_jsons += other.num_corrupt_jsons
        self.sampling_rates.update(other.sampling_rates)
        self.drops.update(other.drops)
        self.drop_seconds.update(other.drop_seconds)
        self.recoveries.update(other.recoveries)
        for mine, theirs in (
            (self.dropped_samples, other.dropped_samples),
            (self.recovered_samples, other.recovered_samples),
        ):
            for key, samples in theirs.items():
                mine[key] = (mine[key] + samples)[: self.max_samples]


def _process_session(
    task: Tuple[Session, str, str]
) -> Tuple[Session, List[Dict[str, Any]], Stats]:
    """Return the session, its kept utterances and its statistics."""
    session, mode, id_prefix = task
    dirs = [session.path]
    if session.label_dir is not None:
        dirs.append(session.label_dir)

    speakers, json_texts, num_corrupt_jsons = _read_session_jsons(dirs, mode)
    wavs = sorted(p for p in session.path.iterdir() if p.name.lower().endswith(".wav"))

    stats = Stats(max_samples=MAX_SAMPLES_PER_SESSION)
    stats.num_wavs = len(wavs)
    stats.num_corrupt_jsons = num_corrupt_jsons

    session_id = f"{id_prefix}_{session.uid}"
    utterances = []
    for wav in wavs:
        utt_id = f"{session_id}_{wav.stem}"
        try:
            info = sf.info(str(wav))
        except sf.SoundFileError:
            info = None
        if info is None or info.frames <= 0:
            stats.drop("corrupt_wav", utt_id, str(wav))
            continue

        duration = info.frames / info.samplerate
        stats.sampling_rates[str(info.samplerate)] += 1
        if info.samplerate != SAMPLING_RATE:
            details = f"sr={info.samplerate}Hz ({wav.name})"
            stats.drop("non_8khz_sr", utt_id, details, duration)
            continue

        txt = next(
            (d / f"{wav.stem}.txt" for d in dirs if (d / f"{wav.stem}.txt").is_file()),
            None,
        )
        raw_text = read_text_with_fallback(txt) if txt else json_texts.get(wav.stem)
        if raw_text is None:
            stats.drop("missing_transcript", utt_id, str(wav), duration)
            continue

        result = clean_transcript(
            raw_text,
            mode=mode,
            duration=duration,
            min_duration=MIN_DURATION,
            max_duration=MAX_DURATION,
            min_cps=MIN_CPS,
            max_cps=MAX_CPS,
        )
        raw_line = " ".join(raw_text.split())
        if result.dropped:
            stats.drop(result.drop_reason, utt_id, raw_line, duration)
            continue
        for tag in result.recovered_tags:
            stats.recover(tag, utt_id, raw_line, result.text)

        speaker = re.sub(r"[^\w]", "", speakers.get(wav.stem, ""))
        utterances.append(
            {
                "id": utt_id,
                "path": str(wav.resolve()),
                "num_samples": info.frames,
                "duration": round(duration, 6),
                "num_channels": info.channels,
                "speaker": f"{session_id}_{speaker}" if speaker else session_id,
                "text": result.text,
            }
        )
    return session, utterances, stats


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------
def _manifest_paths(output_dir: Path, dataset: str, part: str) -> Tuple[Path, Path]:
    return (
        output_dir / f"{dataset}_recordings_{part}.jsonl.gz",
        output_dir / f"{dataset}_supervisions_{part}.jsonl.gz",
    )


def write_manifests(
    utterances: List[Dict[str, Any]], recordings_path: Path, supervisions_path: Path
) -> None:
    recordings = []
    supervisions = []
    for u in sorted(utterances, key=lambda u: u["id"]):
        channels = list(range(u["num_channels"]))
        recordings.append(
            Recording(
                id=u["id"],
                sources=[AudioSource(type="file", channels=channels, source=u["path"])],
                sampling_rate=SAMPLING_RATE,
                num_samples=u["num_samples"],
                duration=u["duration"],
            )
        )
        supervisions.append(
            SupervisionSegment(
                id=u["id"],
                recording_id=u["id"],
                start=0.0,
                duration=u["duration"],
                channel=0,
                text=u["text"],
                language="Korean",
                speaker=u["speaker"],
            )
        )
    recordings = RecordingSet.from_recordings(recordings)
    supervisions = SupervisionSet.from_segments(supervisions)
    if len(recordings) > 0:
        validate_recordings_and_supervisions(recordings, supervisions)
    recordings.to_file(recordings_path)
    supervisions.to_file(supervisions_path)


def _read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _session_of(utt_id: str) -> str:
    """Return the session of an utterance ID, {prefix}_{session uid}_{wav stem}."""
    m = re.match(r"[^_]+_((?:[^_]+_)*?S\d+(?:_dup\d+)?)_", utt_id)
    return m.group(1) if m else utt_id.split("_", 1)[1].rsplit("_", 1)[0]


def verify_manifests(output_dir: Path, dataset: str, mode: str) -> Dict[str, Any]:
    """
    Read the written manifests and check the texts, sampling rates, durations and
    characters per second, that recordings and supervisions match, that IDs are unique
    and that no session is in two partitions. Raise RuntimeError otherwise.
    """
    errors: List[str] = []
    seen_ids = set()
    num_utterances = {}
    sessions: Dict[str, set] = {}
    eps = 1e-4

    for part in PARTITIONS:
        recordings_path, supervisions_path = _manifest_paths(output_dir, dataset, part)
        ids = set()
        for r in _read_jsonl(recordings_path):
            if r["id"] in seen_ids:
                errors.append(f"{part}: duplicate ID {r['id']}")
            seen_ids.add(r["id"])
            ids.add(r["id"])
            if r["sampling_rate"] != SAMPLING_RATE:
                errors.append(f"{r['id']}: sampling rate {r['sampling_rate']}")
            if not MIN_DURATION - eps <= r["duration"] <= MAX_DURATION + eps:
                errors.append(f"{r['id']}: duration {r['duration']}")

        num_supervisions = 0
        sessions[part] = set()
        for s in _read_jsonl(supervisions_path):
            num_supervisions += 1
            if s["id"] != s["recording_id"] or s["id"] not in ids:
                errors.append(f"{part}: no recording for supervision {s['id']}")
                continue
            sessions[part].add(_session_of(s["id"]))

            is_valid, reason = verify_cleaned_text(s["text"], mode=mode)
            if not is_valid:
                errors.append(f"{s['id']}: {reason}: {s['text']!r}")
            cps = len(re.sub(r"[ .,?!]", "", s["text"])) / s["duration"]
            if not MIN_CPS - eps <= cps <= MAX_CPS + eps:
                errors.append(f"{s['id']}: {cps:.2f} characters per second")

        if num_supervisions != len(ids):
            errors.append(
                f"{part}: {len(ids)} recordings but {num_supervisions} supervisions"
            )
        num_utterances[part] = num_supervisions

    for i, a in enumerate(PARTITIONS):
        for b in PARTITIONS[i + 1 :]:
            overlap = sorted(sessions[a] & sessions[b])
            if overlap:
                errors.append(
                    f"{a} and {b} share {len(overlap)} sessions: {overlap[:5]}"
                )

    if errors:
        raise RuntimeError(
            f"{len(errors)} problems in the manifests:\n  " + "\n  ".join(errors[:20])
        )
    return {
        "passed": True,
        "checked_utterances_by_partition": num_utterances,
        "unique_sessions_by_partition": {p: len(s) for p, s in sessions.items()},
    }


def _write_samples(
    path: Path, header: Sequence[str], samples: Dict[str, List[Tuple[str, ...]]]
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for key in sorted(samples):
            for sample in samples[key]:
                f.write("\t".join((key, *sample)) + "\n")


def prepare(
    dataset: str,
    corpus_dir: Path,
    output_dir: Path,
    transcript_mode: str = "orthographic",
    num_jobs: int = 15,
    seed: int = 42,
    val_dev_ratio: float = 0.7,
) -> Dict[str, Any]:
    """Write the manifests, the report and the TSV files. Return the report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Looking for sessions in {corpus_dir}")
    sessions = split_sessions(corpus_dir, seed=seed, val_dev_ratio=val_dev_ratio)
    num_sessions = Counter(s.partition for s in sessions)
    logging.info(f"Number of sessions: {dict(num_sessions)}")

    id_prefix = dataset.replace("_", "")
    tasks = [(s, transcript_mode, id_prefix) for s in sessions]
    utterances: Dict[str, List[Dict[str, Any]]] = {p: [] for p in PARTITIONS}
    domains: Dict[str, Counter] = defaultdict(Counter)
    total = Stats(max_samples=MAX_SAMPLES_PER_KEY)

    num_workers = max(1, min(num_jobs, len(tasks), os.cpu_count() or 1))
    chunksize = max(1, min(64, len(tasks) // (num_workers * 4) + 1))
    with concurrent.futures.ProcessPoolExecutor(num_workers) as ex:
        results = ex.map(_process_session, tasks, chunksize=chunksize)
        for i, (session, kept, stats) in enumerate(results, 1):
            utterances[session.partition].extend(kept)
            if kept:
                domains[session.domain]["utterances"] += len(kept)
                domains[session.domain]["seconds"] += sum(u["duration"] for u in kept)
            total.merge(stats)
            if i % 1000 == 0 or i == len(tasks):
                logging.info(f"Processed {i}/{len(tasks)} sessions")

    partitions = {}
    for part in PARTITIONS:
        write_manifests(utterances[part], *_manifest_paths(output_dir, dataset, part))
        seconds = sum(u["duration"] for u in utterances[part])
        partitions[part] = {
            "sessions": num_sessions[part],
            "utterances": len(utterances[part]),
            "hours": round(seconds / 3600, 3),
        }
        logging.info(f"{part}: {partitions[part]}")

    verification = verify_manifests(output_dir, dataset, transcript_mode)
    logging.info("The written manifests passed all checks")

    _write_samples(
        output_dir / f"{dataset}_dropped_samples.tsv",
        ("drop_reason", "utt_id", "raw_transcript_or_info"),
        total.dropped_samples,
    )
    _write_samples(
        output_dir / f"{dataset}_recovered_samples.tsv",
        ("recovery_tag", "utt_id", "raw_transcript", "cleaned_transcript"),
        total.recovered_samples,
    )

    report = {
        "dataset": dataset,
        "corpus_dir": str(corpus_dir.resolve()),
        "transcript_mode": transcript_mode,
        "val_dev_ratio": val_dev_ratio,
        "seed": seed,
        "sessions_with_separate_label_dir": sum(
            s.label_dir is not None for s in sessions
        ),
        "total_wavs": total.num_wavs,
        "total_kept_utterances": sum(p["utterances"] for p in partitions.values()),
        "total_kept_hours": round(sum(p["hours"] for p in partitions.values()), 3),
        "total_dropped_utterances": sum(total.drops.values()),
        "total_dropped_hours": round(sum(total.drop_seconds.values()) / 3600, 3),
        "corrupt_json_files": total.num_corrupt_jsons,
        "sampling_rates": dict(total.sampling_rates.most_common()),
        "partitions": partitions,
        "domains": {
            d: {
                "utterances": c["utterances"],
                "hours": round(c["seconds"] / 3600, 3),
            }
            for d, c in sorted(domains.items())
        },
        "drop_reasons": {
            reason: {
                "count": count,
                "hours": round(total.drop_seconds[reason] / 3600, 3),
            }
            for reason, count in total.drops.most_common()
        },
        "recovery_tags": dict(total.recoveries.most_common()),
        "verification": verification,
    }
    report_path = output_dir / f"{dataset}_prep_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logging.info(f"Saved {report_path}")
    return report


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=["aihub_100", "aihub_571"])
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="The extracted corpus, with Training and Validation.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/manifests"), help="For manifests"
    )
    parser.add_argument(
        "--transcript-mode",
        default="orthographic",
        choices=["orthographic", "phonetic"],
        help="""Which side of (100%%)/(백 프로) to keep.
        orthographic: 100프로, phonetic: 백 프로""",
    )
    parser.add_argument("--num-jobs", type=int, default=15)
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for the dev/test split"
    )
    parser.add_argument(
        "--val-dev-ratio",
        type=float,
        default=0.7,
        help="Fraction of the Validation sessions used for dev. The rest is test.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    logging.info(vars(args))
    prepare(**vars(args))


if __name__ == "__main__":
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"

    logging.basicConfig(format=formatter, level=logging.INFO)

    main()

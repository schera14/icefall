#!/usr/bin/env python3
# Copyright 2026  (ktelspeech recipe authors)
# Licensed under the Apache License, Version 2.0 (the "License")
"""
Tests for prepare_ktelspeech.py on small corpora with silent audio.

Usage: python3 ./local/test_prepare_ktelspeech.py
"""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from lhotse import load_manifest
from prepare_ktelspeech import prepare


def add_utterance(
    session: Path,
    name: str,
    text: Optional[str],
    sampling_rate: int = 8000,
    label_dir: Optional[Path] = None,
) -> None:
    label_dir = label_dir or session
    session.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    sf.write(session / f"{name}.wav", np.zeros(3 * sampling_rate), sampling_rate)
    if text is not None:
        (label_dir / f"{name}.txt").write_text(text, encoding="utf-8")


class TestPrepareKtelspeech(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.corpus = Path(tmp.name) / "corpus"
        self.output = Path(tmp.name) / "manifests"

        for i in range(10):
            session = self.corpus / f"Validation/D01/J01/S{i + 100:06d}"
            add_utterance(session, "0001", "네 (1번)/(일 번) 눌러 주세요")

    def prepare(self, dataset="aihub_100", mode="orthographic"):
        return prepare(dataset, self.corpus, self.output, mode, num_jobs=2)

    def supervisions(self, part, dataset="aihub_100"):
        path = self.output / f"{dataset}_supervisions_{part}.jsonl.gz"
        return {s.id: s for s in load_manifest(path)}

    def test_text_and_drops(self):
        session = self.corpus / "Training/D01/J01/S000001"
        add_utterance(session, "0001", "n/ (ARS)/(에이알에스) 연결해 드릴까요? /o")
        add_utterance(session, "0002", "십육 킬로헤르츠", sampling_rate=16000)
        add_utterance(session, "0003", "u/ 네 안녕하세요")
        add_utterance(session, "0004", None)
        add_utterance(session, "0005", None)
        (session / "0006.wav").write_bytes(b"not a wav file")
        dialogs = [
            {"speaker": "1", "audioPath": "D01/J01/S000001/0001.wav"},
            {
                "speaker": "2",
                "audioPath": "D01/J01/S000001/0005.wav",
                "OrgLabelText": "네 100% 맞습니다",
                "TransLabelText": "네 백 프로 맞습니다",
            },
        ]
        (session / "S000001.json").write_text(
            json.dumps({"dataSet": {"dialogs": dialogs}}, ensure_ascii=False),
            encoding="utf-8",
        )

        for mode, texts in (
            ("orthographic", ["ARS 연결해 드릴까요?", "네 100퍼센트 맞습니다"]),
            ("phonetic", ["에이알에스 연결해 드릴까요?", "네 백 프로 맞습니다"]),
        ):
            report = self.prepare(mode=mode)
            train = self.supervisions("train")
            prefix = "aihub100_D01_J01_S000001"
            self.assertEqual(list(train), [f"{prefix}_0001", f"{prefix}_0005"])
            self.assertEqual([s.text for s in train.values()], texts)
            self.assertEqual(train[f"{prefix}_0005"].speaker, f"{prefix}_2")
            self.assertEqual(
                {k: v["count"] for k, v in report["drop_reasons"].items()},
                {
                    "non_8khz_sr": 1,
                    "unintelligible_u": 1,
                    "missing_transcript": 1,
                    "corrupt_wav": 1,
                },
            )

    def test_dev_test_split(self):
        add_utterance(self.corpus / "Training/D01/J01/S000001", "0001", "네 안녕하세요")
        self.prepare()
        dev, test = self.supervisions("dev"), self.supervisions("test")
        self.assertEqual((len(dev), len(test)), (7, 3))
        self.assertFalse(set(dev) & set(test))

        self.prepare()
        self.assertEqual(set(self.supervisions("dev")), set(dev))

    def test_separate_label_tree_and_repeated_session(self):
        train = self.corpus / "Training"
        add_utterance(train / "D01/J01/S000001", "0001", "네 안녕하세요")
        add_utterance(
            train / "01.원천데이터/TS_sub/D01/J01/S000001",
            "S000001_0001",
            "o/ (A/S)/(에이에스) 센터입니다",
            label_dir=train / "02.라벨링데이터/TL_sub/D01/J01/S000001",
        )
        report = self.prepare(dataset="aihub_571")
        self.assertEqual(report["sessions_with_separate_label_dir"], 1)
        self.assertEqual(report["partitions"]["train"]["sessions"], 2)
        texts = {s.text for s in self.supervisions("train", "aihub_571").values()}
        self.assertEqual(texts, {"네 안녕하세요", "AS 센터입니다"})


if __name__ == "__main__":
    unittest.main()

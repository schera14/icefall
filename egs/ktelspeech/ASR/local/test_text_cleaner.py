#!/usr/bin/env python3
# Copyright 2026  (ktelspeech recipe authors)
# Licensed under the Apache License, Version 2.0 (the "License")
"""
Unit tests for text_cleaner.py. All sentences are made up.

Usage: python3 ./local/test_text_cleaner.py
"""

import re
import unittest

from text_cleaner import (
    FINAL_ORTHOGRAPHIC_RE,
    FINAL_PHONETIC_RE,
    clean_transcript,
    verify_cleaned_text,
)


class TestTextCleaner(unittest.TestCase):
    def assertCleaned(
        self, raw: str, expected: str, mode: str = "phonetic", keep_punct: bool = False
    ):
        res = clean_transcript(raw, mode=mode)
        self.assertFalse(
            res.dropped,
            f"Expected '{raw}' ({mode}) -> '{expected}', but was DROPPED ({res.drop_reason})",
        )
        # Word content is compared without . , ? ! unless keep_punct (see test_sentence_punctuation_kept)
        got = res.text if keep_punct else re.sub(r"[.,?!]", "", res.text)
        self.assertEqual(got, expected, f"Mismatch for '{raw}' ({mode})")
        ok, reason = verify_cleaned_text(res.text, mode=mode)
        self.assertTrue(
            ok, f"Final regex verification failed on '{res.text}': {reason}"
        )

    def assertDropped(
        self, raw: str, expected_reason: str, mode: str = "phonetic", duration=None
    ):
        res = clean_transcript(raw, mode=mode, duration=duration)
        self.assertTrue(
            res.dropped,
            f"Expected '{raw}' ({mode}) to DROP ({expected_reason}), but kept as '{res.text}'",
        )
        self.assertEqual(res.drop_reason, expected_reason)

    # Standard & Mixed-Bracket Dual Transcriptions
    def test_dual_transcription_brackets_and_spaces(self):
        cases = [
            ("안녕하세요 (hi)/(하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 [hi]/(하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi)/[하이] 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 [hi]/[하이] 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 [hi)/(하이] 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi) / (하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi)//(하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi)(하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi) (하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("((hi))/(하이) 반갑습니다", "하이 반갑습니다", "hi 반갑습니다"),
            ("（hi）／（하이） 반갑습니다", "하이 반갑습니다", "hi 반갑습니다"),
        ]
        for raw, exp_phon, exp_orth in cases:
            self.assertCleaned(raw, exp_phon, mode="phonetic")
            self.assertCleaned(raw, exp_orth, mode="orthographic")

    # Missing Single or Outer Brackets Around Slash
    def test_missing_brackets_dual_transcription(self):
        cases = [
            ("hi) / (하이) 고객님", "하이 고객님", "hi 고객님"),
            ("안녕하세요 hi) / (하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("지금 콜 센터) / (콜 센타) 입니다", "지금 콜 센타 입니다", "지금 콜 센터 입니다"),
            ("안녕하세요 (hi / (하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi) / 하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi) / (하이", "안녕하세요 하이", "안녕하세요 hi"),
            ("안녕하세요 (hi) / (하이 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi/하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 [hi/하이] 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 hi/(하이) 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 (hi)/하이 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
            ("안녕하세요 hi/하이 고객님", "안녕하세요 하이 고객님", "안녕하세요 hi 고객님"),
        ]
        for raw, exp_phon, exp_orth in cases:
            self.assertCleaned(raw, exp_phon, mode="phonetic")
            self.assertCleaned(raw, exp_orth, mode="orthographic")

    # Internal Slashes Inside Dual Transcription ((A/S)/(에이에스), (1/2)/(이분의 일))
    def test_internal_slash_dual_transcription(self):
        self.assertCleaned("(A/S)/(에이에스) 접수 도와드리겠습니다", "에이에스 접수 도와드리겠습니다", "phonetic")
        self.assertCleaned("(A/S)/(에이에스) 접수 도와드리겠습니다", "AS 접수 도와드리겠습니다", "orthographic")
        self.assertCleaned("[A/S] 접수 도와드리겠습니다", "에이에스 접수 도와드리겠습니다", "phonetic")
        self.assertCleaned("[A/S] 접수 도와드리겠습니다", "AS 접수 도와드리겠습니다", "orthographic")
        self.assertCleaned("(1/2)/(이분의 일)로 줄었습니다", "이분의 일로 줄었습니다", "phonetic")
        self.assertCleaned("(ARS)/(에이알에스)로 연결합니다", "에이알에스로 연결합니다", "phonetic")
        self.assertCleaned("(ARS)/(에이알에스)로 연결합니다", "ARS로 연결합니다", "orthographic")
        self.assertCleaned("[ARS]로 연결합니다", "에이알에스로 연결합니다", "phonetic")
        self.assertCleaned("[ARS]로 연결합니다", "ARS로 연결합니다", "orthographic")

    # Reversed Dual Transcriptions & Numeric/Percent Normalization
    def test_reversed_dual_and_numbers(self):
        self.assertCleaned("(에이알에스)/(ARS) 안내입니다", "에이알에스 안내입니다", "phonetic")
        self.assertCleaned("(에이알에스)/(ARS) 안내입니다", "ARS 안내입니다", "orthographic")
        self.assertCleaned("(백 프로)/(100%) 환불됩니다", "백 프로 환불됩니다", "phonetic")
        self.assertCleaned("(백 프로)/(100%) 환불됩니다", "100프로 환불됩니다", "orthographic")
        self.assertCleaned("(3.5%)/(삼 점 오 퍼센트) 금리", "삼 점 오 퍼센트 금리", "phonetic")
        self.assertCleaned("(3.5%)/(삼 점 오 퍼센트) 금리", "3점5퍼센트 금리", "orthographic")
        self.assertCleaned("(1,000원)/(천 원) 결제", "천 원 결제", "phonetic")
        self.assertCleaned("(1,000원)/(천 원) 결제", "1000원 결제", "orthographic")

    # Conservative Policy on Unpaired Standalone [hi] vs Known Call-Center Acronyms
    def test_unpaired_english_conservative_drop_vs_acronyms(self):
        # Unpaired general English word [hi] -> Drop in phonetic, Keep as hi in orthographic
        self.assertDropped(
            "안녕하세요 [hi] 고객님", "unpaired_english_in_phonetic", mode="phonetic"
        )
        self.assertDropped(
            "안녕하세요 hello 고객님", "unpaired_english_in_phonetic", mode="phonetic"
        )
        self.assertCleaned("안녕하세요 [hi] 고객님", "안녕하세요 hi 고객님", mode="orthographic")

        # Known fixed call-center acronyms -> Recover in both modes
        self.assertCleaned("안녕하세요 [ARS] 안내입니다", "안녕하세요 에이알에스 안내입니다", mode="phonetic")
        self.assertCleaned("안녕하세요 [ARS] 안내입니다", "안녕하세요 ARS 안내입니다", mode="orthographic")
        self.assertCleaned("고객님은 VIP 등급입니다", "고객님은 브이아이피 등급입니다", mode="phonetic")
        self.assertCleaned("혈액형이 O형 이신가요", "혈액형이 오형 이신가요", mode="phonetic")
        self.assertCleaned("혈액형이 O형 이신가요", "혈액형이 O형 이신가요", mode="orthographic")

    # ETRI Noise Markers (o/, /o, / o, o /, o/네, slash-omitted o/b/l/n) & Stray Slashes
    def test_noise_markers_and_stray_slashes(self):
        cases = [
            "o/ 네 안녕하세요 b/ 반갑습니다 l/ 감사합니다 n/",
            "/o 네 안녕하세요 /b 반갑습니다 /l 감사합니다 /n",
            "/ o 네 안녕하세요 b / 반갑습니다 / l 감사합니다 n /",
            "o/네 안녕하세요 b/반갑습니다 감사합니다/n",
            "o 네 안녕하세요 b 반갑습니다 l 감사합니다 n",
            "(o/) 네 안녕하세요 [b/] 반갑습니다 (/n) 감사합니다 [l]",
            "[잡음] 네 안녕하세요 (웃음) 반갑습니다 [숨소리] 감사합니다 (기침)",
            "/ 네 / 안녕하세요 // 반갑습니다 / 감사합니다 /",
            "네 어/ 안녕하세요 반갑습니다 감사합니다",
        ]
        expected = "네 안녕하세요 반갑습니다 감사합니다"
        for raw in cases[:-1]:
            self.assertCleaned(raw, expected, mode="phonetic")
            self.assertCleaned(raw, expected, mode="orthographic")
        self.assertCleaned(cases[-1], "네 어 안녕하세요 반갑습니다 감사합니다", mode="phonetic")

        # Utterance containing ONLY slash or noise -> empty_after_clean Drop
        self.assertDropped("/", "empty_after_clean", mode="phonetic")
        self.assertDropped("o/ b/ [잡음] /", "empty_after_clean", mode="phonetic")

        # Verify (u)/(유) and (o)/(오) are NOT mistaken for u/ or o/ noise!
        self.assertCleaned("(u)/(유) 플러스 고객님", "유 플러스 고객님", mode="phonetic")
        self.assertCleaned("(u)/(유) 플러스 고객님", "u 플러스 고객님", mode="orthographic")
        self.assertCleaned("(o)/(오) 번 누르세요", "오 번 누르세요", mode="phonetic")

    # Unintelligible Speech (u/, /u, / u, standalone lowercase u) -> Immediate Drop
    def test_unintelligible_u_drops(self):
        for raw in [
            "u/ 네 안녕하세요",
            "네 /u 안녕하세요",
            "네 / u 안녕하세요",
            "네 u / 안녕하세요",
            "u/네 안녕하세요",
            "네 안녕하세요 u 고객님",
            "네 [u] 안녕하세요",
            "네 [청취불능] 안녕하세요",
            "네 (??) 안녕하세요",
        ]:
            self.assertDropped(raw, "unintelligible_u", mode="phonetic")
            self.assertDropped(raw, "unintelligible_u", mode="orthographic")

    # Half-Deleted Unbalanced Brackets, PII Masking, Jamo, Duration & CPS Drops
    def test_conservative_drops(self):
        # Unbalanced brackets
        for raw in [
            "네 ( 고객님 안녕하세요",
            "안녕하세요 ) 고객님",
            "안녕하세요 [ 고객님",
            "네 <이름 고객님",
            "안녕하세요 상담원) 입니다",
        ]:
            self.assertDropped(raw, "unbalanced_bracket", mode="phonetic")
            self.assertDropped(raw, "unbalanced_bracket", mode="orthographic")

        # Half-deleted English bracket "안녕하세요 hi) 고객님" -> drops in both modes!
        res_p = clean_transcript("안녕하세요 hi) 고객님", mode="phonetic")
        self.assertTrue(res_p.dropped)
        res_o = clean_transcript("안녕하세요 hi) 고객님", mode="orthographic")
        self.assertTrue(res_o.dropped)
        self.assertEqual(res_o.drop_reason, "unbalanced_bracket")

        # PII masking
        for raw in [
            "안녕하세요 <이름> 고객님",
            "[전화번호] 확인 부탁드립니다",
            "성함이 홍** 맞으신가요",
            "성함이 김*수 맞으신가요",
            "여기는 OOO 카드입니다",
            "비밀번호는 **** 입니다",
        ]:
            self.assertDropped(raw, "pii_masked", mode="phonetic")

        # Standalone compatibility Jamo
        self.assertDropped("네ㅋㅋ 알겠습니다", "standalone_jamo", mode="phonetic")
        self.assertDropped("아ㅏ 그렇군요", "standalone_jamo", mode="orthographic")

        # Duration & CPS bounds
        self.assertDropped("네 안녕하세요", "duration_out_of_range", duration=0.5)
        self.assertDropped("네 안녕하세요", "duration_out_of_range", duration=25.0)
        self.assertDropped("네", "cps_outlier", duration=5.0)  # 0.2 CPS < 0.5
        self.assertDropped("가" * 30, "cps_outlier", duration=1.5)  # 20.0 CPS > 12.0

    # Final Regex Gate Direct Assertion
    def test_final_regex_gate(self):
        self.assertTrue(FINAL_PHONETIC_RE.fullmatch("안녕하세요 고객님"))
        self.assertFalse(FINAL_PHONETIC_RE.fullmatch("안녕하세요 hi 고객님"))
        self.assertFalse(FINAL_PHONETIC_RE.fullmatch("안녕하세요  고객님"))
        self.assertTrue(FINAL_ORTHOGRAPHIC_RE.fullmatch("안녕하세요 VIP 100프로 고객님"))
        self.assertTrue(FINAL_ORTHOGRAPHIC_RE.fullmatch("안녕하세요 Wifi 100프로 고객님"))
        ok, reason = verify_cleaned_text("네 o/ 알겠습니다", mode="orthographic")
        self.assertFalse(ok)
        self.assertEqual(reason, "forbidden_residual_pattern")

    # The case of the original transcript is kept in orthographic mode.
    def test_case_is_kept(self):
        cases = [
            ("(cash/캐시)로 (Cash)/(캐시) (CASH)/(캐시)", "cash로 Cash CASH"),
            ("(pc/피씨)는 [Wi-Fi] 되나요", "pc는 WiFi 되나요"),
            ("(a/s)/(에이에스) A/S [a/s] 접수", "as AS as 접수"),
            ("@(abc.com)/(에이비씨 점 컴)이요", "abc. com이요"),
            ("네 mac/pc/Tv 돼요", "네 mac pc Tv 돼요"),
            # o, b, l, n and u are kept if they are spoken and removed if they are noise.
            ("o/ (o)/(오) 번 n/ (n)/(엔) 번 b 네", "o 번 n 번 네"),
            ("(u)/(유) 플러스, (l.b)/(엘 비)", "u 플러스, l. b"),
        ]
        for raw, expected in cases:
            res = clean_transcript(raw, mode="orthographic")
            self.assertEqual((res.text, res.drop_reason), (expected, None), raw)
        # Lowercase typos of noise markers are found as before.
        self.assertDropped("네 dj 가격은요", "noise_residue", mode="orthographic")

    def test_noise_before_dual_transcription(self):
        cases = [
            (
                "n/ (20)/(이십) (메가)/(메가가) (되면)/(되믄) 괜찮을 거 같아요?",
                "이십 메가가 되믄 괜찮을 거 같아요",
                "20 메가 되면 괜찮을 거 같아요",
            ),
            (
                "n/ (80년)/(팔십 년) (3월)/ (삼 월) (2일)/(이 일)이요.",
                "팔십 년 삼 월 이 일이요",
                "80년 3월 2일이요",
            ),
            (
                "(10GB)/(십 기가) 쓰면 b/ (2번)/(두 번) 써 보고 b/ 바꿀게요.",
                "십 기가 쓰면 두 번 써 보고 바꿀게요",
                "10GB 쓰면 2번 써 보고 바꿀게요",
            ),
            ("o/ (저희)/(지*) 가게가 맞나요?", "지 가게가 맞나요", "저희 가게가 맞나요"),
            ("o/ 오/ 가격이 많이 싸네요.", "오 가격이 많이 싸네요", "오 가격이 많이 싸네요"),
            ("n/ 엔 카드 해지 후 (7일)/(칠 일)", "엔 카드 해지 후 칠 일", "엔 카드 해지 후 7일"),
            ("n/ (N)/(엔) 카드 (N)/(엔) 쿠폰", "엔 카드 엔 쿠폰", "N 카드 N 쿠폰"),
            ("O/(오) 번 누르세요", "오 번 누르세요", "O 번 누르세요"),
        ]
        for raw, exp_phon, exp_orth in cases:
            self.assertCleaned(raw, exp_phon, mode="phonetic")
            self.assertCleaned(raw, exp_orth, mode="orthographic")

    # p/ I/ dk/ h/ ul/ 0/ are typos of noise markers, not duals without brackets.
    def test_noise_typo_slash_keeps_spoken_word(self):
        cases = [
            ("p/ 다른 전화기도 다 되세요.", "다른 전화기도 다 되세요"),
            ("i/ 누가 그랬어요.", "누가 그랬어요"),
            ("h/ 배송은 안 됩니다.", "배송은 안 됩니다"),
            ("ul/ 늦어서 죄송합니다.", "늦어서 죄송합니다"),
            ("dk/ 그럼 다음 주부터는", "그럼 다음 주부터는"),
            ("네 br/ 그래요", "네 그래요"),
            ("네 0/ 알겠습니다", "네 알겠습니다"),
            ("아I/ 네 알겠습니다", "아 네 알겠습니다"),
            ("감사합니다I/", "감사합니다"),
            ("제 I/ 아이디하고 I/ 주소", "제 아이디하고 주소"),
            ("똑같은 건가요 I/?", "똑같은 건가요"),
            ("n/ 9/ 제가 다시 전화드릴게요", "제가 다시 전화드릴게요"),
            ("0o/ 주문 신청을 해서", "주문 신청을 해서"),
            ("0/신청하셨던 주소가 있잖아요", "신청하셨던 주소가 있잖아요"),
            ("oo/그럼 이제 주문 취소는", "그럼 이제 주문 취소는"),
            ("p/어 지금 밖에 나와 있어서", "어 지금 밖에 나와 있어서"),
            ("o/ 고객님 다시 I/연락드려서 죄송한데요", "고객님 다시 연락드려서 죄송한데요"),
        ]
        for raw, expected in cases:
            self.assertCleaned(raw, expected, mode="phonetic")
            self.assertCleaned(raw, expected, mode="orthographic")

        cases = [
            ("상자 (1)/(하나)를 I/ 다 열고", "상자 하나를 다 열고", "상자 1를 다 열고"),
            ("가격이 (3000원)/(삼천 원) 되나요I/.", "가격이 삼천 원 되나요", "가격이 3000원 되나요"),
            ("o/ 버전 (3)/(쓰리)/ 은 (5월)/(오 월)", "버전 쓰리 은 오 월", "버전 3 은 5월"),
        ]
        for raw, exp_phon, exp_orth in cases:
            self.assertCleaned(raw, exp_phon, mode="phonetic")
            self.assertCleaned(raw, exp_orth, mode="orthographic")

        # These are duals: the next word is the reading, or a known acronym.
        self.assertCleaned("네 I/ 아이 패드", "네 I 패드", mode="orthographic")
        self.assertCleaned("TV/티비 켜세요", "TV 켜세요", mode="orthographic")

    def test_noise_residue_dropped(self):
        for raw in [
            "(0)/(공) 아 기다려 주세요 네",
            "I/아이고, 네. 정말 고맙습니다.",
            "(P)/(피) 관련 상품이 있나요",
            "그러면 이 DJ 가격을 얼마로 해야 되나요",
            "네 DJ, 가격은 얼마예요?",
        ]:
            self.assertDropped(raw, "noise_residue", mode="orthographic")
        self.assertCleaned("(0)/(영) 점 7이 맞아요", "0 점 7이 맞아요", mode="orthographic")
        self.assertCleaned("노란색 M 이에요", "노란색 M 이에요", mode="orthographic")

    def test_malformed_bracket_drops(self):
        cases = [
            ("고객님 (( )) 감사합니다", "empty_bracket"),
            ("고객님 () 감사합니다", "empty_bracket"),
            ("고객님 (()) 감사합니다", "empty_bracket"),
            ("(됩니다)/(됩니다요0. 어 가격은", "zero_for_bracket_typo"),
            ("(3개)/(세 개0 넘게 샀다든지", "zero_for_bracket_typo"),
            # A noise word that is really spoken
            ("(A)/(에이) 상품이 있고 (B)/(삐) 상품이 있어요", "noise_tag_in_dual"),
            ("여기 (CLICK)/(클릭)하고 들어가면", "noise_tag_in_dual"),
            ("여기를 (click)/(클릭) 하면 돼요", "noise_tag_in_dual"),
            ("(클릭)/(click) 하면 돼요", "noise_tag_in_dual"),
            # Which halves belong together is ambiguous
            ("(가)/(가 반)/(1)/(일)/(나)/(나 반)로 했어요.", "malformed_dual_chain"),
        ]
        for raw, reason in cases:
            self.assertDropped(raw, reason, mode="phonetic")
            self.assertDropped(raw, reason, mode="orthographic")

        for raw, expected in [
            ("문자로 (LINK)/(링크) 보내 드릴게요", "문자로 LINK 보내 드릴게요"),
            ("(삐) 네 (웃음) 안녕하세요", "네 안녕하세요"),
            ("(100)/(백) 원 010 번호", "100 원 010 번호"),
            ("(3월)/(삼 월)/(2일)/(이 일)까지 가능", "3월 2일까지 가능"),
        ]:
            self.assertCleaned(raw, expected, mode="orthographic")

    def test_sentence_punctuation_kept(self):
        cases = [
            ("네, 그래요? 아 그러면.", "네, 그래요? 아 그러면."),
            ("p/ 다른 전화기도 되세요.", "다른 전화기도 되세요."),
            ("아니 진짜?! 그래요...", "아니 진짜? 그래요."),
            ("네 ,그래요 . 아", "네, 그래요. 아"),
            ("o/ . 네", "네"),
            # ~ and … become a period. : ; · - _ are removed.
            ("반갑습니다~ 네…", "반갑습니다. 네."),
            ("네~~ 그래요… 아;", "네. 그래요. 아"),
        ]
        for raw, expected in cases:
            for mode in ("phonetic", "orthographic"):
                self.assertCleaned(raw, expected, mode=mode, keep_punct=True)

    # x hides syllables that the transcriber could not hear.
    def test_uncertain_x_mask_dropped(self):
        for raw in [
            "가게에 있는 물건들을 ((xxx께서)) 필요하신",
            "네, 내용 ((수업x)) 모두 같으세요.",
            "확인하고 전화드려도 (xx할까요)?",
            "보통 (xxx해서) 가끔 늦어지는",
            "지금 나오는 xx 말씀하시는 건가요",
            "xx가게 관련된 내용이신지",
            "지금 xX1234 확인했는데요",
        ]:
            self.assertDropped(raw, "unintelligible_masked", mode="phonetic")
            self.assertDropped(raw, "unintelligible_masked", mode="orthographic")
        # A real letter x
        self.assertCleaned("(x축)/(엑스축) 입니다", "x축 입니다", mode="orthographic")
        self.assertCleaned("그럼 X 상자로 할게요", "그럼 X 상자로 할게요", mode="orthographic")
        self.assertCleaned("((xbox))로 할게요", "xbox로 할게요", mode="orthographic")

    # @ marks a pseudonym in AIHub 100. It is spoken, so only the mark is removed.
    def test_pseudonym_prefix(self):
        cases = [
            (
                "안녕하세요. 상담원 @홍길동입니다.",
                "안녕하세요 상담원 홍길동입니다",
                "안녕하세요 상담원 홍길동입니다",
            ),
            (
                "n/ @홍길동(구요)/(고요). 생일은 @(80년)/(팔십 년) @(3월)/(삼 월)이에요.",
                "홍길동고요 생일은 팔십 년 삼 월이에요",
                "홍길동구요 생일은 80년 3월이에요",
            ),
            (
                "@한국시 @(12-3번지)/(십이 다시 삼 번지) @(4호)/(사 호)+ (5호)/(오 호)요.",
                "한국시 십이 다시 삼 번지 사 호 오 호요",
                "한국시 12 3번지 4호 5호요",
            ),
            ("네, 홍길+ 홍길동이고요. b/ @(010)/(공일공)", "네 홍길 홍길동이고요 공일공", "네 홍길 홍길동이고요 010"),
        ]
        for raw, exp_phon, exp_orth in cases:
            self.assertCleaned(raw, exp_phon, mode="phonetic")
            self.assertCleaned(raw, exp_orth, mode="orthographic")
            self.assertIn("deid_at_prefix", clean_transcript(raw).recovered_tags)


if __name__ == "__main__":
    unittest.main()

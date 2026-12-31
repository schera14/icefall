# Introduction



**ReazonSpeech** is an open-source dataset that contains a diverse set of natural Japanese speech, collected from terrestrial television streams. It contains more than 35,000 hours of audio.



The dataset is available on Hugging Face. For more details, please visit:

- Dataset: https://huggingface.co/datasets/reazon-research/reazonspeech
- Paper: https://research.reazon.jp/_static/reazonspeech_nlp2023.pdf



[./RESULTS.md](./RESULTS.md) contains the latest results.

# Transducers



There are various folders containing the name `transducer` in this folder. The following table lists the differences among them.

|                                          | Encoder              | Decoder            | Comment                                           |
| ---------------------------------------- | -------------------- | ------------------ | ------------------------------------------------- |
| `zipformer`                              | Upgraded Zipformer   | Embedding + Conv1d | The latest recipe                                 |

The decoder in `transducer_stateless` is modified from the paper [Rnn-Transducer with Stateless Prediction Network](https://ieeexplore.ieee.org/document/9054419/). We place an additional Conv1d layer right after the input embedding layer.


# 콜센터용 일본어 8 kHz 스트리밍 음성인식 사용법

ReazonSpeech(16 kHz)를 전화 음성(8 kHz)처럼 바꿔서 스트리밍 Zipformer-M(Transducer + CTC)을 학습하는 레시피입니다.
이 문서의 명령은 모두 `egs/reazonspeech/ASR` 폴더에서 실행합니다.

| 항목 | 내용 |
| --- | --- |
| 데이터 | ReazonSpeech, 기본 large(5000시간) |
| 음성 | 16 kHz를 8 kHz로 낮추고 전화 코덱(G.711 mu-law)을 거친 소리로 학습 |
| 특징 | 기본은 학습 중 실시간 계산(on-the-fly). 원하면 fbank를 미리 추출해 둘 수도 있음 |
| 모델 | 스트리밍 Zipformer-M, Transducer와 CTC를 함께 학습 |
| 토큰 | 글자 단위(`data/lang_char`)와 BPE 5000(`data/lang_bpe_5000`) 중 선택 |
| 출력 | 문장부호 `。` `、` `.` `,` `?` `!` `・` `…` 포함 |

> **학습 설정은 large(5000시간), GPU 1장, max-duration 800 기준으로 맞춰져 있습니다.**
> 다른 데이터 크기나 GPU 수로 바꾸면 학습 값도 함께 고쳐야 합니다. 3장의 "데이터 크기를 바꿀 때"를 보세요.

## 1. 설치

1. [icefall 설치 문서](https://k2-fsa.github.io/icefall/installation/index.html)대로 PyTorch, k2, icefall을 설치합니다.
2. 데이터 다운로드에 필요한 `datasets`를 설치합니다. 4부터는 ReazonSpeech의 다운로드 스크립트를 지원하지 않으므로 4 미만이어야 합니다.

```bash
pip install "datasets<4" soundfile
```

3. 코드를 받고 icefall을 파이썬 경로에 넣습니다.

```bash
git clone https://github.com/schera14/icefall.git
export PYTHONPATH=$PWD/icefall:$PYTHONPATH
cd icefall/egs/reazonspeech/ASR
```

4. [ReazonSpeech 데이터셋 페이지](https://huggingface.co/datasets/reazon-research/reazonspeech)에서 약관에 동의하고 로그인합니다.

```bash
huggingface-cli login
```

## 2. 데이터 준비

```bash
./prepare_8k.sh
```

다운로드부터 토큰 생성까지 한 번에 합니다. 끝난 단계는 다시 실행해도 건너뛰므로, 중간에 멈췄으면 같은 명령을 다시 실행하면 됩니다.

| 단계 | 하는 일 | 결과 |
| --- | --- | --- |
| 0 | ReazonSpeech와 MUSAN 다운로드 | `download/` |
| 1 | lhotse로 ReazonSpeech 목록 만들기 | `data/manifests/` |
| 2 | lhotse로 MUSAN 목록 만들기 | `data/manifests/` |
| 3 | 자막 정리, 8 kHz 변환 설정, 학습 목록 섞기 | `data/manifests_8k/` |
| 4 | MUSAN도 8 kHz로 설정 | `data/manifests_8k/` |
| 5 | 토큰 만들기 | `data/lang_char`, `data/lang_bpe_5000` |
| 6 | (선택) fbank 미리 추출. `--compute-fbank true`일 때만 | `data/fbank_8k/` |

자주 쓰는 옵션입니다.

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--subset` | `large` | `tiny`(8.5시간), `small`(100시간), `medium`(1000시간), `large`(5000시간), `all`(35000시간) |
| `--token-types` | `"char bpe"` | 하나만 만들려면 `char` 또는 `bpe` |
| `--vocab-size` | `5000` | BPE 토큰 수 |
| `--dl-dir` | `./download` | 다운로드 위치. 이미 받은 데이터가 있으면 그 폴더를 지정 |
| `--nj` | `15` | 병렬 작업 수 |
| `--stage`, `--stop-stage` | `0`, `6` | 특정 단계만 실행. 예: `--stage 5 --stop-stage 5` |
| `--compute-fbank` | `false` | `true`면 6단계에서 fbank를 미리 추출 |
| `--fbank-codec` | `mulaw` | 6단계에서 음성에 씌울 코덱. `""`이면 코덱 없음 |

- **데이터 크기를 바꿀 때:** 기존 `data/` 폴더의 이름을 바꾸거나 지운 뒤 실행합니다. 그대로 두면 스크립트가 멈추고 알려 줍니다.
- **처음 써 볼 때:** `./prepare_8k.sh --subset tiny`로 전체 과정을 빠르게 확인할 수 있습니다.
- **3단계 로그 확인:** 자막에 남은 문장부호와 기호의 개수가 나옵니다. `？`와 `?`처럼 폭만 다른 기호가 섞여 있는지 여기서 봅니다.
- **`shuf` 메모리:** 3단계에서 학습 목록 전체를 메모리에 올려 섞습니다. `all`은 메모리가 넉넉한지 확인하세요.

## 3. 학습

```bash
export CUDA_VISIBLE_DEVICES="0"

lang=data/lang_char          # BPE는 data/lang_bpe_5000
exp=zipformer_8k/exp-char    # BPE는 zipformer_8k/exp-bpe-5000

./zipformer_8k/train.py \
  --world-size 1 \
  --num-epochs 40 \
  --use-bf16 1 \
  --exp-dir $exp \
  --lang $lang \
  --max-duration 800 \
  --num-workers 4
```

`$lang`과 `$exp`는 항상 짝을 맞춥니다. 글자 단위와 BPE는 모델을 따로 학습하고, 둘 다 글자 단위 오류율(CER)로 평가하므로 결과를 바로 비교할 수 있습니다.

### 기본 학습 값

따로 주지 않으면 아래 값으로 학습합니다. large 기준입니다.

| 항목 | 값 | 바꾸는 곳 |
| --- | --- | --- |
| base-lr | 0.025 | `--base-lr` |
| lr-epochs | 1.5 | `--lr-epochs` |
| 중간 저장 | 10000 배치마다 | `--save-every-n` |
| 검증 | epoch마다 0번째, 12000번째 배치 | `zipformer_8k/train.py`의 `get_params()`에서 `valid_interval` |
| max-duration | 800초 | `--max-duration` |
| GPU 수 | 1 | `--world-size` |
| 발화 길이 | 1~30초 | `zipformer_8k/train.py`의 `remove_short_and_long_utt` |
| MUSAN 잡음 | 50% 확률, SNR 10~20 dB | `--enable-musan` |
| 전화 코덱 | 모든 학습 발화에 mu-law | `--narrowband-codecs`, `--narrowband-prob` |
| 특징 계산 | 실시간(on-the-fly) | `--on-the-fly-feats` |

large를 GPU 1장, max-duration 800으로 돌리면 epoch당 약 2만 3천 배치입니다. 중간 저장과 검증이 epoch마다 두 번쯤 일어납니다. epoch이 끝날 때마다 `epoch-N.pt`도 따로 저장됩니다.

### 데이터 크기를 바꿀 때

위 값은 large를 기준으로 정했습니다. `--subset`을 바꾸면 epoch당 배치 수가 크게 달라지므로 아래 값을 다시 정해야 합니다.
배치 수는 GPU 1장, max-duration 800일 때 대략의 값입니다.

| 데이터 | epoch당 배치 수 | 12000마다 검증하면 | 10000마다 저장하면 |
| --- | --- | --- | --- |
| tiny (8.5시간) | 약 40 | epoch 시작 때 한 번 | 약 250 epoch마다 |
| small (100시간) | 약 450 | epoch 시작 때 한 번 | 약 22 epoch마다 |
| medium (1000시간) | 약 4,500 | epoch 시작 때 한 번 | 약 2 epoch마다 |
| large (5000시간) | 약 22,500 | epoch당 두 번 | epoch당 두 번쯤 |
| all (35000시간) | 약 158,000 | epoch당 14번 | epoch당 16번쯤 |

| 다시 볼 값 | 고치는 곳 | 기준 |
| --- | --- | --- |
| 검증 주기 | `zipformer_8k/train.py`의 `valid_interval` | epoch당 배치 수를 보고 원하는 횟수가 되도록 |
| 중간 저장 주기 | `--save-every-n` | 위와 같음. `--average-period`(200)보다 작으면 안 됨 |
| 학습률이 줄어드는 속도 | `--lr-epochs` | 데이터가 작을수록 크게. 참고로 LibriSpeech(960시간)는 3.5, WenetSpeech(1만 시간)는 1.5 |
| epoch 수 | `--num-epochs` | 데이터가 작을수록 많이, 클수록 적게 |
| base-lr | `--base-lr` | 학습 초반 loss를 보고 조정 |
| BPE 토큰 수 | `prepare_8k.sh --vocab-size` | tiny, small처럼 작은 데이터에는 5000이 클 수 있음. 글자 단위를 쓰거나 줄이기 |

GPU 수나 `--max-duration`을 바꿔도 epoch당 배치 수가 달라집니다. 예를 들어 GPU 4장이면 위 배치 수의 4분의 1입니다.
데이터를 다시 준비하는 방법은 2장을 보세요.

### 상황별 조정

- **bf16을 지원하지 않는 GPU일 때:** `--use-bf16 1` 대신 `--use-fp16 1`을 씁니다. bf16은 A100, RTX 30 시리즈 같은 Ampere 세대 이후 GPU에서만 됩니다. 지원하지 않으면 학습 시작 때 `Your GPU does not support bf16!`로 멈춥니다.
- **GPU 메모리가 부족할 때:** `--max-duration`을 줄입니다.
- **GPU 사용률이 낮을 때:** `--num-workers`를 늘립니다. 특징을 실시간으로 계산하므로 CPU가 부족하면 GPU가 기다립니다.
- **GPU를 여러 장 쓸 때:** `CUDA_VISIBLE_DEVICES="0,1,2,3"`, `--world-size 4`처럼 맞춥니다. epoch당 배치 수가 GPU 수만큼 줄어듭니다.

### fbank를 미리 추출해서 학습하기

기본은 학습 중에 fbank를 계산합니다. CPU가 부족해서 GPU 사용률이 낮으면 fbank를 미리 추출해서 쓸 수 있습니다.

```bash
./prepare_8k.sh --stage 6 --compute-fbank true    # data/fbank_8k

./zipformer_8k/train.py ... --on-the-fly-feats 0
```

- **코덱이 고정됩니다:** 추출할 때 한 번 씌우므로 매 epoch 같은 소리로 학습합니다. `--narrowband-codecs`, `--narrowband-prob`, `--eval-narrowband-codec`은 쓰이지 않습니다.
- **잡음은 fbank 위에서 섞습니다:** 학습 중에 MUSAN fbank를 더합니다. lhotse가 log fbank를 에너지로 되돌려 더하는 방식이라, 소리를 더한 뒤 fbank를 계산하는 것의 근사입니다. MUSAN에는 실시간 계산 때처럼 코덱을 씌우지 않습니다.
- **평가도 같은 옵션:** `decode.py`, `ctc_decode.py`, `streaming_decode.py`에도 `--on-the-fly-feats 0`을 주면 미리 추출한 dev, test를 씁니다.
- **디스크:** 합성 데이터 시험에서 1시간에 약 34 MB였습니다. large(5000시간)면 약 170 GB입니다.
- **추출 시간:** CPU 코어 수에 비례합니다. `--nj`로 작업 수를 늘리면 빨라집니다.

### 이어서 학습하기

```bash
# epoch-10.pt 다음부터
./zipformer_8k/train.py ... --start-epoch 11

# epoch 중간의 checkpoint-30000.pt부터
./zipformer_8k/train.py ... --start-batch 30000
```

`...`에는 처음 학습할 때와 같은 옵션을 넣습니다.

## 4. 평가

학습할 때와 같은 `$lang`과 `$exp`를 씁니다. `--epoch`은 마지막 epoch, `--avg`는 평균할 epoch 수입니다.

```bash
# Transducer, 실제 스트리밍과 같은 방식
./zipformer_8k/streaming_decode.py --epoch 40 --avg 16 \
  --exp-dir $exp --lang $lang \
  --chunk-size 32 --left-context-frames 256 \
  --decoding-method greedy_search

# Transducer, 빠른 배치 평가
./zipformer_8k/decode.py --epoch 40 --avg 16 \
  --exp-dir $exp --lang $lang \
  --chunk-size 32 --left-context-frames 256 --max-duration 600 \
  --decoding-method modified_beam_search

# CTC
./zipformer_8k/ctc_decode.py --epoch 40 --avg 16 \
  --exp-dir $exp --lang $lang \
  --chunk-size 32 --left-context-frames 256 --max-duration 600 \
  --decoding-method ctc-greedy-search
```

- **결과 위치:** `$exp/<디코딩 방법>/` 아래에 인식 결과(`recogs-*.txt`)와 오류율이 저장됩니다. 로그에는 `WER`로 표시되지만 실제로는 CER입니다.
- **문장부호를 뺀 CER:** 위 CER은 문장부호가 틀린 것도 오류로 셉니다. 글자만 보려면 이렇게 계산합니다.

```bash
./local/score_without_punctuation.py $exp/modified_beam_search/recogs-*.txt
```

- **실제 전화 녹음으로 평가할 때:** dev와 test에도 기본으로 mu-law 코덱을 씌웁니다. 이미 전화 음성인 데이터에는 `--eval-narrowband-codec ""`로 끕니다.

## 5. ONNX로 내보내기

```bash
# Transducer + CTC
./zipformer_8k/export-onnx-streaming.py --epoch 40 --avg 16 \
  --exp-dir $exp --tokens $lang/tokens.txt \
  --causal 1 --chunk-size 32 --left-context-frames 256 --use-ctc 1

# CTC만
./zipformer_8k/export-onnx-streaming-ctc.py --epoch 40 --avg 16 \
  --exp-dir $exp --tokens $lang/tokens.txt \
  --causal 1 --chunk-size 32 --left-context-frames 256 --use-ctc 1
```

sherpa-onnx에서는 반드시 `sample_rate=8000`, `feature_dim=80`으로 설정합니다. 16000으로 두면 특징이 학습 때와 달라져 인식이 크게 나빠집니다.

## 6. 자주 바꾸는 설정

| 바꾸고 싶은 것 | 고치는 곳 | 다시 실행할 단계 |
| --- | --- | --- |
| 자막 정리 규칙(남길 문장부호 등) | `local/normalize_text.py` | `data/manifests_8k/.reazonspeech.done`을 지우고 3단계부터 |
| BPE 토큰 수 | `--vocab-size` | `--stage 5`, 그리고 학습 |
| 검증 주기 | `zipformer_8k/train.py`의 `valid_interval` | 학습만 |
| 전화 코덱 확률 | `--narrowband-prob` | 학습만 |
| 미리 추출한 fbank의 코덱 | `--fbank-codec` | `data/fbank_8k`를 지우고 `--stage 6 --compute-fbank true` |

BPE 토큰 수가 학습 자막의 글자 종류보다 적으면 드문 글자가 `<unk>`가 되고 5단계 로그에 경고가 나옵니다. 그때는 `--vocab-size`를 더 크게 잡습니다.

## 7. 원본 icefall 업데이트 따라가기

```bash
git remote add upstream https://github.com/k2-fsa/icefall.git   # 처음 한 번만
git pull --rebase upstream master
git push -f
```

GitHub 포크 페이지의 **Sync fork** 버튼은 이 레시피 커밋을 덮어쓸 수 있으니 쓰지 않습니다.

## 참고: 처리 방식

### 오디오

    FLAC 16 kHz -> 8 kHz -> 전화 코덱(mu-law) -> MUSAN 잡음 -> 80차원 fbank(20~3600 Hz) -> SpecAugment

- 기본 설정에서는 모두 학습 중 데이터로더에서 처리합니다. MUSAN도 16 kHz이므로 같은 방식으로 8 kHz로 낮춰서 섞습니다.
- fbank를 미리 추출하면 코덱과 fbank 계산까지는 6단계에서 한 번만 하고, MUSAN은 학습 중에 fbank 위에서 섞습니다.
- 전화 코덱은 lhotse의 `narrowband(codec="mulaw")`입니다. 300~3400 Hz 대역 제한은 하지 않습니다.
- lhotse의 코덱 기능은 잡음이 섞인 음성에 쓸 수 없어서 MUSAN보다 먼저 적용합니다.

### 자막

- 남기는 문장부호: `。` `、` `.` `,` `?` `!` `・` `…`
- 지우는 것: 따옴표 `「」『』`와 공백
- 전각과 반각: lhotse와 똑같이 영문자와 숫자만 반각으로 바꿉니다. 문장부호와 가타카나는 자막의 폭을 그대로 둡니다.
- 말줄임표: `...` `‥` `……`를 `…` 하나로 바꿉니다.
- 숫자: lhotse처럼 한자로 바꿉니다. 예: `1,000円`은 `千円`
- lhotse 다운로드는 문장부호를 지우기 때문에, `local/download_reazonspeech.py`가 원본 자막을 따로 보관합니다.

### 값의 출처

| 항목 | 값 | 출처 |
| --- | --- | --- |
| 글자 단위 토큰 | `data/lang_char` | 기존 ReazonSpeech 레시피 |
| BPE 토큰 수 | 5000 | icefall의 KsponSpeech 레시피 |
| 발화 길이 | 1~30초 | 기존 ReazonSpeech 레시피 |
| epoch | 40 | 기존 ReazonSpeech의 RESULTS.md |
| 모델, chunk, left context, ctc-loss-scale | Zipformer-M, 16,32,64,-1 / 64,128,256,-1, 0.2 | LibriSpeech 기본값 |
| MUSAN | 켬 | LibriSpeech 기본값 (기존 ReazonSpeech는 끔) |

### 파일

| 파일 | 역할 |
| --- | --- |
| `prepare_8k.sh` | 데이터 준비 전체 |
| `local/download_reazonspeech.py` | 원본 자막을 보관하며 다운로드 |
| `local/normalize_text.py` | 자막 정리 규칙 |
| `local/prepare_cuts_8k.py` | 자막 정리와 8 kHz 변환 설정 |
| `local/compute_fbank_8k.py` | (선택) fbank 미리 추출 |
| `local/train_bpe_model.py` | BPE 토큰 학습 |
| `local/score_without_punctuation.py` | 문장부호를 뺀 CER 계산 |
| `zipformer_8k/asr_datamodule.py` | 실시간 특징 계산, 전화 코덱, MUSAN, SpecAugment |
| `zipformer_8k/train.py` | 학습 |
| `zipformer_8k/{decode,streaming_decode,ctc_decode}.py` | 평가 |

나머지 모델 코드는 LibriSpeech 레시피를 가리키는 바로가기(symlink)입니다.
학습 목록은 압축하지 않은 `.jsonl`과 색인(`.idx`)으로 저장합니다. lhotse 2.0부터는 이 색인이 있어야 학습 중 체크포인트를 저장할 수 있습니다.

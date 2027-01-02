# 한국어 8 kHz 전화 음성 스트리밍 음성인식

AIHub의 전화 상담 음성(8 kHz)으로 스트리밍 Zipformer를 학습하는 레시피입니다. LibriSpeech의 `zipformer` 레시피에서 시작했고, 바꾼 파일만 이 폴더에 있습니다. 나머지는 LibriSpeech 레시피를 가리키는 심볼릭 링크입니다.
이 문서의 명령은 모두 `egs/ktelspeech/ASR` 폴더에서 실행합니다.

| 항목 | 내용 |
| --- | --- |
| 데이터 | [AIHub](https://aihub.or.kr) 상담 음성(데이터셋 100), 저음질 전화망 음성인식 데이터(데이터셋 571). 합쳐서 또는 따로 학습 |
| 특징 | 8 kHz, 80차원 fbank. 미리 추출해서 사용 |
| 모델 | 스트리밍(causal) Zipformer-M, Transducer와 CTC를 함께 학습 |
| 토큰 | BPE 5000 |
| 출력 | 철자 전사, 문장부호 `.` `,` `?` `!` 포함 |

## 결과

Zipformer-M, `--loss-type transducer-ctc`, chunk 32, left context 256, AIHub 100 test 5,943문장입니다.
CER은 띄어쓰기를 지우고 글자 단위로 계산한 값입니다. WER은 띄어쓰기가 다르면 오류로 셉니다. 둘 다 문장부호를 포함합니다.

| 모델 | 디코딩 | WER | CER |
| --- | --- | --- | --- |
| `--epoch 8 --avg 3` | `ctc-greedy-search` | 22.65 | **7.19** |
| | `ctc-prefix-beam-search` | 22.64 | 7.20 |
| | `modified_beam_search`, beam 4 | 27.38 | 11.45 |
| | `greedy_search` | 29.67 | 13.66 |
| `--epoch 3 --avg 1` | `ctc-greedy-search` | 23.89 | 7.91 |
| | `modified_beam_search`, beam 4 | 24.20 | 8.55 |
| | `greedy_search` | 25.23 | 9.47 |

- AIHub 100만으로 학습했고, 15 epoch 중 8 epoch까지의 결과입니다. 571을 합쳐 학습한 성능은 아직 재 보지 않았습니다.
- CTC는 계속 좋아졌지만 Transducer는 epoch 3보다 epoch 8이 나쁩니다. 지금은 CTC로 디코딩하는 것이 가장 정확합니다.
- 이 학습의 전사는 영문을 모두 대문자로 바꾼 것입니다. 지금은 원본 대소문자를 그대로 두므로, 이 모델로 새로 만든 dev/test를 평가하면 소문자가 오류로 잡힙니다.
- 이 학습은 epoch 5까지 섞지 않은 학습 목록을 썼고, epoch 6부터 섞은 목록을 썼습니다. 지금의 `prepare.sh`는 처음부터 섞으므로 결과가 다를 수 있습니다.

## 1. 설치

1. [icefall 설치 문서](https://k2-fsa.github.io/icefall/installation/index.html)대로 PyTorch, k2, lhotse, icefall을 설치합니다.
2. 추가로 필요한 패키지를 설치합니다. `indexed_gzip`은 학습 목록의 색인에, `kaldifeat`은 `streaming_decode.py`에 필요합니다.

```bash
pip install soundfile indexed_gzip kaldifeat
```

3. 코드를 받고 icefall을 파이썬 경로에 넣습니다.

```bash
git clone https://github.com/schera14/icefall.git
export PYTHONPATH=$PWD/icefall:$PYTHONPATH
cd icefall/egs/ktelspeech/ASR
```

## 2. 데이터 준비

AIHub 데이터는 승인을 받아 직접 내려받고 압축을 풉니다. 그다음 압축을 푼 폴더를 연결합니다. AIHub 100은 `Training`과 `Validation`이 들어 있는 폴더입니다.

```bash
mkdir -p download
ln -s /path/to/AIHub100 download/aihub_100
ln -s /path/to/AIHub571 download/aihub_571

./prepare.sh
```

끝난 단계는 다시 실행해도 건너뜁니다.

| 단계 | 하는 일 | 결과 |
| --- | --- | --- |
| 1 | 전사 정리, 학습/dev/test 나누기, 목록 만들기 | `data/manifests/` |
| 2 | fbank 추출. 학습 데이터는 속도 0.9배, 1.1배를 더함 | `data/fbank/` |
| 3 | 학습 목록을 합쳐서 또는 따로 섞고 색인 만들기 | `data/fbank/combined_cuts_train.jsonl.gz` |
| 4 | BPE 토큰 만들기 | `data/lang_bpe_5000/` |
| 5 | (선택) MUSAN 잡음의 8 kHz fbank. `--prepare-musan true`일 때만 | `data/fbank/musan_cuts.jsonl.gz` |

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--datasets` | `"aihub_100 aihub_571"` | 준비할 데이터. 하나만 줄 수도 있음. BPE는 여기 적은 데이터를 모두 씀 |
| `--combine` | `true` | 3단계에서 학습 목록을 합칠지. 아래 설명 참고 |
| `--transcript-mode` | `orthographic` | `(100%)/(백 프로)`에서 `orthographic`은 `100프로`, `phonetic`은 `백 프로`를 남김 |
| `--vocab-size` | `5000` | BPE 토큰 수. 바꾸면 `train.sh --bpe-model`도 바꿔야 함 |
| `--dl-dir` | `./download` | 데이터 위치 |
| `--nj` | `15` | 병렬 작업 수 |
| `--stage`, `--stop-stage` | `1`, `5` | 특정 단계만 실행 |

- **전사 방식을 바꿀 때:** `data/`의 이름을 바꾸거나 지운 뒤 실행합니다. 그대로 두면 스크립트가 멈추고 알려 줍니다.
- **전사 정리 규칙이 바뀌었을 때:** 이미 끝난 단계는 건너뛰므로 `data/`의 이름을 바꾸거나 지우고 처음부터 준비합니다. BPE와 모델도 다시 학습해야 합니다.
- **1단계 결과 확인:** `data/manifests/aihub_100_prep_report.json`에 이유별로 버린 발화 수가, `aihub_100_dropped_samples.tsv`와 `aihub_100_recovered_samples.tsv`에 예시가 저장됩니다. 실제 전사가 들어 있으니 외부에 올리지 않습니다.
- **디스크:** AIHub 100의 fbank에 약 250 GB가 필요합니다. 571은 별도로 더 필요합니다.
- **BPE를 다시 만들 때:** `data/lang_bpe_5000`이 있으면 4단계를 건너뜁니다. `--datasets`를 바꿨다면 이 폴더의 이름을 바꾸거나 지운 뒤 실행합니다.

### 데이터 합치기

| `prepare.sh` | 3단계가 만드는 것 | `train.sh` |
| --- | --- | --- |
| `--combine true`(기본값) | 두 데이터를 합쳐 한 번에 섞은 `combined_cuts_train.jsonl.gz`와 합친 `combined_cuts_dev.jsonl.gz` | `--train-data combined`(기본값) |
| `--combine false` | 데이터셋마다 따로 섞은 `aihub_100_cuts_train.jsonl.gz`, `aihub_571_cuts_train.jsonl.gz` | `--train-data aihub_100` 또는 `aihub_571` |

1, 2단계의 결과는 같으므로 나중에 바꾸려면 3단계만 다시 실행합니다.

```bash
./prepare.sh --stage 3 --stop-stage 3 --combine false
```

### 데이터 나누기

AIHub의 `Training`은 모두 학습에 씁니다. `Validation`은 분야별로 세션 단위 7:3으로 나눠 dev와 test로 씁니다. 같은 세션이 두 곳에 들어가지 않습니다.

AIHub 100의 양입니다. 571의 양은 `data/manifests/aihub_571_prep_report.json`에서 확인합니다.

| | 발화 | 시간 |
| --- | --- | --- |
| train | 1,532,114 | 2,813.9 |
| train, 속도 변환 포함 | 4,596,342 | 8,498.6 |
| dev | 14,050 | 21.7 |
| test | 5,943 | 9.3 |

전체 1,598,800개 중 1,552,107개를 씁니다.

### 전사 정리

`local/text_cleaner.py`가 규칙을 모두 담고 있습니다.

- **이중 전사:** `(100%)/(백 프로)`에서 한쪽만 남깁니다. `(100%/백 프로)`, `100%)/(백 프로)`처럼 괄호나 `/`가 빠진 것도 고칩니다.
- **영문 대소문자:** `orthographic`에서는 원본 표기를 그대로 둡니다. AIHub 전사는 같은 단어를 `pc`와 `PC`처럼 섞어 쓰기도 하며, 채점할 때 둘은 다른 글자로 셉니다.
- **잡음 표시:** `o/` `b/` `l/` `n/`과 그 오타, `(웃음)` 같은 표시를 지웁니다.
- **버리는 발화:** 알아들을 수 없는 말(`u/`), 가려진 개인정보(`김*수`), 짝이 맞지 않는 괄호처럼 확실하게 고칠 수 없는 것은 발화 전체를 버립니다.
- **길이:** 1~20초, 초당 0.5~12글자인 발화만 씁니다. 8 kHz가 아닌 파일은 버립니다.

## 3. 학습

```bash
./train.sh
```

`--train-data aihub_100`이면 위 결과를 낸 설정입니다. 이때 GPU 1장으로 메모리를 최대 25.5 GB 썼고, epoch당 약 4만 2천 배치에 3시간 44분 걸렸습니다.

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--train-data` | `combined` | `combined`(두 데이터), `aihub_100`, `aihub_571`. 학습 중 검증도 같은 데이터의 dev로 함 |
| `--model-size` | `M` | `M`(6,600만 파라미터) 또는 `L`(1억 4,800만) |
| `--loss-type` | `transducer-ctc` | `transducer-ctc`, `transducer-cr-ctc`, `cr-ctc` |
| `--cuda-visible-devices` | `0` | GPU 여러 장이면 `0,1` |
| `--max-duration` | 모델과 loss에 따라 다름 | GPU 한 장의 배치 크기(초). M과 `transducer-ctc`는 800. 메모리가 부족하면 줄임 |
| `--base-lr` | `0.025` | L은 0.045와 0.035에서 발산함 |
| `--lr-epochs` | 데이터에 따라 다름 | learning rate가 줄기 시작하는 시점. `combined` 0.5, `aihub_571` 0.75, `aihub_100` 1.5 |
| `--num-epochs` | 데이터에 따라 다름 | `combined` 5, `aihub_571` 7, `aihub_100` 15 |
| `--start-epoch`, `--start-batch` | `1`, `0` | 이어서 학습. `--start-epoch 6`은 `epoch-5.pt`부터, `--start-batch 8000`은 `checkpoint-8000.pt`부터 |
| `--use-bf16`, `--use-fp16` | `true`, `false` | bf16을 지원하지 않는 GPU는 `--use-bf16 false --use-fp16 true` |
| `--use-musan` | `false` | MUSAN 잡음 섞기. `prepare.sh --prepare-musan true`가 먼저 필요 |
| `--exp-dir` | `zipformer/exp_<크기>_<loss>_<데이터>` | 저장 위치 |

### MUSAN 잡음 섞기

기본은 꺼져 있습니다. 데이터를 이미 준비했다면 5단계만 따로 실행한 뒤 켭니다.

```bash
./prepare.sh --stage 5 --prepare-musan true
./train.sh --use-musan true --exp-dir zipformer/exp_M_transducer-ctc_combined_musan
```

- `download/musan`이 없으면 내려받습니다. 이미 받아 둔 것이 있으면 `ln -s /path/to/musan download/musan`으로 연결합니다.
- MUSAN(16 kHz)을 8 kHz로 낮추고 5~10초로 잘라 fbank를 추출합니다. 학습할 때 발화의 50%에 SNR 10~20 dB로 섞습니다. ReazonSpeech 8k에서 fbank를 미리 추출하는 방식과 같습니다.
- 16 kHz로 추출한 MUSAN fbank를 넣으면 학습이 시작되지 않고 오류가 납니다.
- 위 결과는 MUSAN 없이 학습한 것입니다. MUSAN을 켠 성능은 아직 재 보지 않았습니다.

M과 `transducer-ctc` 말고 다른 조합은 끝까지 학습해 보지 않았습니다.

### 데이터 양과 epoch

속도 변환을 포함한 학습 시간은 `combined`가 26,115시간으로 `aihub_100`(8,499시간)의 약 3.1배입니다. epoch당 배치도 그만큼 늘어나므로, 학습한 음성 시간이 비슷해지도록 `--lr-epochs`와 `--num-epochs`를 줄였습니다. `aihub_100`의 값만 실제 학습에 써 본 값이고, 나머지는 시작값입니다.

LibriSpeech와 다른 학습 값의 기본값은 `zipformer/train.py`에 있습니다.

| 항목 | LibriSpeech | 여기 |
| --- | --- | --- |
| `--base-lr` | 0.045 | 0.025 |
| `--lr-epochs` | 3.5 | 1.5(`train.sh`는 데이터에 따라 바꿈) |
| `--save-every-n` | 4000 | 8000 |
| `valid_interval` | 3000 | 10000 |
| 발화 길이 | 1~20초 | 0.9~22.3초(속도를 바꾼 발화까지 포함) |

## 4. 평가

모델 옵션(`--causal 1 --use-ctc 1`)은 학습 때와 같아야 합니다. L 모델이면 `train.sh`의 `model_args`도 넣습니다.

```bash
exp=zipformer/exp_M_transducer-ctc_combined
args="--epoch 5 --avg 1 --exp-dir $exp --causal 1 --use-ctc 1 --chunk-size 32 --left-context-frames 256"

# CTC
./zipformer/ctc_decode.py $args --max-duration 600 --decoding-method ctc-greedy-search

# Transducer
./zipformer/decode.py $args --max-duration 600 --decoding-method modified_beam_search

# Transducer, 실제 스트리밍처럼 chunk 단위로 입력
./zipformer/streaming_decode.py $args --decoding-method greedy_search
```

- 두 데이터의 dev와 test를 각각 평가합니다. 일부만 하려면 `--test-sets aihub_100_test`처럼 넣습니다. 데이터를 하나만 준비했다면 꼭 넣어야 합니다.
- 결과는 `$exp/<디코딩 방법>/`에 저장됩니다. `wer-summary-*.txt`에 WER과 CER이 있고, `recogs-*.txt`에 문장별 정답과 인식 결과가 있습니다.

## 5. ONNX로 내보내기

`$args`는 위와 같습니다.

```bash
# Transducer
./zipformer/export-onnx-streaming.py $args --tokens data/lang_bpe_5000/tokens.txt

# CTC
./zipformer/export-onnx-streaming-ctc.py $args --tokens data/lang_bpe_5000/tokens.txt
```

sherpa-onnx에서는 `sample_rate=8000`, `feature_dim=80`으로 설정합니다. 16000으로 두면 특징이 학습 때와 달라집니다.

## 파일

LibriSpeech에서 바꾸거나 새로 만든 파일입니다.

| 파일 | 역할 |
| --- | --- |
| `prepare.sh`, `train.sh` | 데이터 준비, 학습 |
| `local/prepare_ktelspeech.py` | 학습/dev/test를 나누고 목록 만들기 |
| `local/text_cleaner.py` | 전사 정리 규칙 |
| `local/compute_fbank_ktelspeech.py` | 8 kHz fbank 추출 |
| `local/compute_fbank_musan.py` | MUSAN을 8 kHz로 낮춰 fbank 추출 |
| `local/test_*.py` | 테스트. `python3 ./local/test_text_cleaner.py`처럼 실행 |
| `zipformer/asr_datamodule.py` | 학습/dev/test 목록 읽기, MUSAN이 8 kHz인지 확인 |
| `zipformer/train.py` | 학습 값과 데이터 |
| `zipformer/{decode,ctc_decode,streaming_decode}.py` | dev/test 평가, CER 계산 |

`zipformer/`의 다른 파일과 `local/train_bpe_model.py`, `local/validate_manifest.py`는 LibriSpeech로 가는 심볼릭 링크입니다.

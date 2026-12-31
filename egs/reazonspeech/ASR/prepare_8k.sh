#!/usr/bin/env bash

# Data preparation for ./zipformer_8k: 8 kHz (telephone) audio, features computed
# on-the-fly. No 8 kHz audio and no fbank is stored on disk.

# fix segmentation fault reported in https://github.com/k2-fsa/icefall/issues/674
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

set -eou pipefail

nj=15
stage=0
stop_stage=6

# tiny (8.5h), small (100h), medium (1000h), large (5000h), all (35000h)
subset=large

# Both token types are prepared by default. Choose one with --lang in training.
# char: data/lang_char, what the original ReazonSpeech recipe uses. The vocab size
#       is the number of distinct characters in the training text.
# bpe:  data/lang_bpe_$vocab_size, a sentencepiece model.
token_types="char bpe"
vocab_size=5000

# Stage 6 (optional): store fbank on disk for training with --on-the-fly-feats 0.
# The default is to compute features on-the-fly, which needs no extra disk space.
# fbank_codec is applied once to train, dev and test; "" disables it.
compute_fbank=false
fbank_codec=mulaw

# We assume dl_dir (download dir) contains the following
# directories and files. If not, they will be downloaded
# by this script automatically.
#
#  - $dl_dir/ReazonSpeech
#      FLAC files (16 kHz). The dataset is gated: accept its terms at
#      https://huggingface.co/datasets/reazon-research/reazonspeech and run
#      `huggingface-cli login` first.
#
#  - $dl_dir/ReazonSpeech_raw_text/$subset/dataset.json
#      The original transcriptions with punctuation, which lhotse's downloader drops.
#
#  - $dl_dir/musan
#      music, noise and speech from http://www.openslr.org/17/

dl_dir=$PWD/download

. shared/parse_options.sh || exit 1

corpus_dir=$dl_dir/ReazonSpeech_raw_text/$subset
manifest_dir=data/manifests       # 16 kHz, written by lhotse
manifest_8k_dir=data/manifests_8k # 8 kHz, used for training

mkdir -p $manifest_dir $manifest_8k_dir

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

log "dl_dir: $dl_dir"

# Finished stages are skipped, so do not mix subsets in one data directory.
if [ -f data/subset ] && [ "$(cat data/subset)" != "$subset" ]; then
  log "data/ was prepared from the subset '$(cat data/subset)', not '$subset'."
  log "Please rename or remove data/ and run this script again."
  exit 1
fi
echo $subset > data/subset

if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
  log "Stage 0: Download data"
  if [ ! -f $corpus_dir/dataset.json ]; then
    # The dataset uses a loading script, which datasets>=4 no longer supports.
    python3 -c "import datasets; assert int(datasets.__version__.split('.')[0]) < 4, 'Please run: pip install \"datasets<4\"'"
    ./local/download_reazonspeech.py --subset $subset --num-jobs $nj $dl_dir
  fi
  if [ ! -d $dl_dir/musan ]; then
    lhotse download musan $dl_dir
  fi
fi

if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
  log "Stage 1: Prepare ReazonSpeech manifest with lhotse"
  if [ ! -e $manifest_dir/.reazonspeech.done ]; then
    lhotse prepare reazonspeech -j $nj $corpus_dir $manifest_dir
    touch $manifest_dir/.reazonspeech.done
  fi
fi

if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
  log "Stage 2: Prepare musan manifest with lhotse"
  if [ ! -e $manifest_dir/.musan_prep.done ]; then
    lhotse prepare musan $dl_dir/musan $manifest_dir
    touch $manifest_dir/.musan_prep.done
  fi
fi

if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
  log "Stage 3: Create 8 kHz cuts for ReazonSpeech"
  if [ ! -e $manifest_8k_dir/.reazonspeech.done ]; then
    ./local/prepare_cuts_8k.py --dataset reazonspeech \
      --src-dir $manifest_dir --output-dir $manifest_8k_dir

    # The cuts are sorted by broadcast, so shuffle them once. The sampler only
    # shuffles within its buffer.
    train=$manifest_8k_dir/reazonspeech_cuts_train.jsonl
    shuf $train > $train.tmp
    mv $train.tmp $train
    lhotse index jsonl $train
    touch $manifest_8k_dir/.reazonspeech.done
  fi
fi

if [ $stage -le 4 ] && [ $stop_stage -ge 4 ]; then
  log "Stage 4: Create 8 kHz cuts for musan"
  if [ ! -e $manifest_8k_dir/.musan.done ]; then
    ./local/prepare_cuts_8k.py --dataset musan \
      --src-dir $manifest_dir --output-dir $manifest_8k_dir
    touch $manifest_8k_dir/.musan.done
  fi
fi

if [ $stage -le 5 ] && [ $stop_stage -ge 5 ]; then
  train=$manifest_8k_dir/reazonspeech_cuts_train.jsonl
  for token_type in $token_types; do
    if [ $token_type == char ]; then
      lang_dir=data/lang_char
      log "Stage 5: Prepare $lang_dir"
      if [ ! -f $lang_dir/tokens.txt ]; then
        python3 ./local/prepare_lang_char.py --lang-dir $lang_dir $train
      fi
    elif [ $token_type == bpe ]; then
      lang_dir=data/lang_bpe_$vocab_size
      log "Stage 5: Prepare $lang_dir"
      mkdir -p $lang_dir
      if [ ! -f $lang_dir/bpe.model ]; then
        python3 -c "
import sys
from lhotse import load_manifest_lazy
for c in load_manifest_lazy(sys.argv[1]):
    print(c.supervisions[0].text)
" $train > $lang_dir/transcript.txt
        ./local/train_bpe_model.py \
          --lang-dir $lang_dir \
          --vocab-size $vocab_size \
          --transcript $lang_dir/transcript.txt
      fi
    else
      log "Unknown token type: $token_type"
      exit 1
    fi
    log "Number of tokens in $lang_dir: $(python3 -c "import sys; print(sum(1 for _ in open(sys.argv[1], encoding='utf-8')))" $lang_dir/tokens.txt)"
  done
fi

if [ $stage -le 6 ] && [ $stop_stage -ge 6 ] && [ $compute_fbank == true ]; then
  log "Stage 6: Compute fbank (data/fbank_8k)"
  fbank_dir=data/fbank_8k
  if [ ! -e $fbank_dir/.done ]; then
    ./local/compute_fbank_8k.py --src-dir $manifest_8k_dir --output-dir $fbank_dir \
      --codec "$fbank_codec" --num-workers $nj
    # Indexed like the 8 kHz training manifest, for the sampler checkpoints.
    lhotse index jsonl $fbank_dir/reazonspeech_cuts_train.jsonl
    touch $fbank_dir/.done
  fi
fi

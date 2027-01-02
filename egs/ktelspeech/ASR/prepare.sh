#!/usr/bin/env bash

# Data preparation for 8 kHz Korean telephone speech of AIHub.

# fix segmentation fault reported in https://github.com/k2-fsa/icefall/issues/674
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

set -eou pipefail

nj=15
stage=1
stop_stage=5

# Corpora to prepare: aihub_100, aihub_571 or both. The BPE model is trained
# on all of them.
datasets="aihub_100 aihub_571"

# Stage 3: true combines $datasets into one shuffled list for ./train.sh --train-data combined.
# false shuffles each of them separately for --train-data aihub_100 or aihub_571.
combine=true

# Which side of the dual transcription (100%)/(백 프로) to keep.
# orthographic: 100프로, phonetic: 백 프로
transcript_mode=orthographic

vocab_size=5000

# Stage 5 (optional): 8 kHz fbank of MUSAN for ./train.sh --use-musan true
prepare_musan=false

# We assume dl_dir (download dir) contains the following directories.
# AIHub needs an account and an approval, so please download and extract it by yourself.
#
#  - $dl_dir/aihub_100
#      https://aihub.or.kr, 상담 음성 (dataset 100). It contains Training and Validation.
#
#  - $dl_dir/aihub_571
#      https://aihub.or.kr, 저음질 전화망 음성인식 데이터 (dataset 571)
#
#  - $dl_dir/musan
#      http://www.openslr.org/17/. Stage 5 downloads it if it does not exist.
#
# You can create symlinks if they are somewhere else.
dl_dir=$PWD/download

. shared/parse_options.sh || exit 1

manifest_dir=data/manifests
fbank_dir=data/fbank
lang_dir=data/lang_bpe_$vocab_size

mkdir -p $manifest_dir $fbank_dir

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

log "dl_dir: $dl_dir"

# Finished stages are skipped, so do not mix transcript modes in one data directory.
if [ -f data/transcript_mode ] && [ "$(cat data/transcript_mode)" != "$transcript_mode" ]; then
  log "data/ was prepared with '$(cat data/transcript_mode)' transcripts, not '$transcript_mode'."
  log "Please rename or remove data/ and run this script again."
  exit 1
fi
echo $transcript_mode > data/transcript_mode

if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
  log "Stage 1: Prepare manifests"
  for dataset in $datasets; do
    if [ ! -e $manifest_dir/.$dataset.done ]; then
      ./local/prepare_ktelspeech.py \
        --dataset $dataset \
        --corpus-dir $dl_dir/$dataset \
        --output-dir $manifest_dir \
        --transcript-mode $transcript_mode \
        --num-jobs $nj
      touch $manifest_dir/.$dataset.done
    fi
  done
fi

if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
  log "Stage 2: Compute fbank"
  for dataset in $datasets; do
    if [ ! -e $fbank_dir/.$dataset.done ]; then
      ./local/compute_fbank_ktelspeech.py \
        --dataset $dataset \
        --manifest-dir $manifest_dir \
        --output-dir $fbank_dir \
        --num-jobs $nj
      for part in dev test train; do
        python3 ./local/validate_manifest.py $fbank_dir/${dataset}_cuts_$part.jsonl.gz
      done
      touch $fbank_dir/.$dataset.done
    fi
  done
fi

# Write all cuts of the given files to $1 in random order.
# To save memory, each line goes to a random part, and then the parts are shuffled one by one.
shuffle_cuts() {
  local output=$1
  shift
  local parts=$output.parts
  rm -rf $parts
  mkdir $parts
  gunzip -c "$@" | awk -v dir=$parts '
    BEGIN { srand() }
    { print | ("gzip -1 > " dir "/" int(rand() * 16) ".gz") }'
  local part
  for part in $parts/*.gz; do
    gunzip -c $part | shuf
  done | gzip > $output.tmp
  rm -r $parts
  rm -f $output.idx $output.gzidx
  mv $output.tmp $output
  # The index is needed to save the state of the sampler in checkpoints.
  lhotse index jsonl $output
}

if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
  # The cuts are sorted by topic and speed, and the sampler shuffles only within its
  # buffer. Without this step the loss goes up and down at the same places of each epoch.
  if [ $combine == true ]; then
    log "Stage 3: Combine the datasets and shuffle the training cuts: $datasets"
    # The marker holds the names of the combined datasets.
    combined=$fbank_dir/.combined.shuf.done
    if [ ! -e $combined ] || [ "$(cat $combined)" != "$datasets" ]; then
      train_cuts=()
      dev_cuts=()
      for dataset in $datasets; do
        train_cuts+=($fbank_dir/${dataset}_cuts_train.jsonl.gz)
        dev_cuts+=($fbank_dir/${dataset}_cuts_dev.jsonl.gz)
      done
      shuffle_cuts $fbank_dir/combined_cuts_train.jsonl.gz "${train_cuts[@]}"
      gunzip -c "${dev_cuts[@]}" | gzip > $fbank_dir/combined_cuts_dev.jsonl.gz
      echo "$datasets" > $combined
    fi
  else
    log "Stage 3: Shuffle the training cuts of each dataset: $datasets"
    for dataset in $datasets; do
      if [ ! -e $fbank_dir/.$dataset.shuf.done ]; then
        train=$fbank_dir/${dataset}_cuts_train.jsonl.gz
        shuffle_cuts $train $train
        touch $fbank_dir/.$dataset.shuf.done
      fi
    done
  fi
fi

if [ $stage -le 4 ] && [ $stop_stage -ge 4 ]; then
  log "Stage 4: Prepare BPE based lang"
  mkdir -p $lang_dir
  if [ ! -f $lang_dir/transcript_words.txt ]; then
    for dataset in $datasets; do
      gunzip -c $manifest_dir/${dataset}_supervisions_train.jsonl.gz
    done | python3 -c "
import json, sys
for line in sys.stdin:
    print(json.loads(line)['text'])
" > $lang_dir/transcript_words.txt.tmp
    mv $lang_dir/transcript_words.txt.tmp $lang_dir/transcript_words.txt
  fi

  if [ ! -f $lang_dir/bpe.model ]; then
    ./local/train_bpe_model.py \
      --lang-dir $lang_dir \
      --vocab-size $vocab_size \
      --transcript $lang_dir/transcript_words.txt
  fi
fi

if [ $stage -le 5 ] && [ $stop_stage -ge 5 ] && [ $prepare_musan == true ]; then
  log "Stage 5: Prepare 8 kHz fbank for musan"
  if [ ! -e $fbank_dir/.musan.done ]; then
    if [ ! -d $dl_dir/musan ]; then
      lhotse download musan $dl_dir
    fi
    if [ ! -e $manifest_dir/.musan.done ]; then
      lhotse prepare musan $dl_dir/musan $manifest_dir
      touch $manifest_dir/.musan.done
    fi
    # It reads data/manifests and writes data/fbank.
    ./local/compute_fbank_musan.py
    touch $fbank_dir/.musan.done
  fi
fi

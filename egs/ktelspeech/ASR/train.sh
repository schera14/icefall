#!/usr/bin/env bash

# Train a causal (streaming) Zipformer on the 8 kHz cuts from ./prepare.sh.
#
# The defaults are the settings of the model in README.md: Zipformer-M with
# transducer and CTC losses, one GPU (at most 25.5 GB of memory).

# fix segmentation fault reported in https://github.com/k2-fsa/icefall/issues/674
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

set -eou pipefail

model_size=M              # M (66M parameters) or L (148M)
loss_type=transducer-ctc  # transducer-ctc, transducer-cr-ctc or cr-ctc
cuda_visible_devices=0    # e.g. 0,1 for two GPUs
exp_dir=                  # default: zipformer/exp_${model_size}_${loss_type}_${train_data}

train_data=combined       # combined (AIHub 100 and 571), aihub_100 or aihub_571

manifest_dir=data/fbank
bpe_model=data/lang_bpe_5000/bpe.model

num_epochs=               # the default depends on train_data
start_epoch=1
start_batch=0
base_lr=0.025
lr_epochs=                # the default depends on train_data
max_duration=             # seconds per GPU. The default depends on the model and the loss
use_bf16=true
use_fp16=false
num_workers=8
master_port=12354

# Needs ./prepare.sh --prepare-musan true
use_musan=false

. shared/parse_options.sh || exit 1

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

# M is the default of train.py.
model_args=()
if [ $model_size == L ]; then
  model_args=(
    --num-encoder-layers 2,2,4,5,4,2
    --feedforward-dim 512,768,1536,2048,1536,768
    --encoder-dim 192,256,512,768,512,256
    --encoder-unmasked-dim 192,192,256,320,256,192
  )
elif [ $model_size != M ]; then
  log "--model-size must be M or L: $model_size"
  exit 1
fi

# CR-CTC applies SpecAugment in model.py, so it is disabled in the dataloader.
case $loss_type in
  transducer-ctc) loss_args=(--use-transducer 1 --use-ctc 1) ;;
  transducer-cr-ctc) loss_args=(--use-transducer 1 --use-ctc 1 --use-cr-ctc 1 --enable-spec-aug 0) ;;
  cr-ctc) loss_args=(--use-transducer 0 --use-ctc 1 --use-cr-ctc 1 --enable-spec-aug 0) ;;
  *)
    log "--loss-type must be transducer-ctc, transducer-cr-ctc or cr-ctc: $loss_type"
    exit 1
    ;;
esac

# Only the value of M with transducer-ctc has been used in a long training. The others
# are starting values for 32 GB. Reduce them if you run out of memory.
if [ -z "$max_duration" ]; then
  case $model_size-$loss_type in
    M-transducer-ctc) max_duration=800 ;;
    M-transducer-cr-ctc) max_duration=375 ;;
    M-cr-ctc) max_duration=700 ;;
    L-transducer-ctc) max_duration=450 ;;
    L-transducer-cr-ctc) max_duration=225 ;;
    L-cr-ctc) max_duration=550 ;;
  esac
fi

# An epoch of combined is 3 times as long as that of aihub_100 (26115 and 8499 hours with
# speed perturbation), and aihub_571 is twice as long (17617 hours). These values keep the
# amount of audio close to that of aihub_100, whose values have been used in a long training.
case $train_data in
  aihub_100) default_lr_epochs=1.5; default_num_epochs=15 ;;
  aihub_571) default_lr_epochs=0.75; default_num_epochs=7 ;;
  combined) default_lr_epochs=0.5; default_num_epochs=5 ;;
  *)
    log "--train-data must be combined, aihub_100 or aihub_571: $train_data"
    exit 1
    ;;
esac
lr_epochs=${lr_epochs:-$default_lr_epochs}
num_epochs=${num_epochs:-$default_num_epochs}

if [ -z "$exp_dir" ]; then
  exp_dir=zipformer/exp_${model_size}_${loss_type}_${train_data}
fi

if [ ! -f $manifest_dir/.$train_data.shuf.done ]; then
  log "The shuffled training cuts of $train_data do not exist. Please run:"
  log "  ./prepare.sh --combine true   for --train-data combined"
  log "  ./prepare.sh --combine false  for --train-data aihub_100 or aihub_571"
  exit 1
fi

musan_manifest=$manifest_dir/musan_cuts.jsonl.gz
case $use_musan in
  true | True | 1)
    if [ ! -f $musan_manifest ]; then
      log "$musan_manifest does not exist. Please run:"
      log "  ./prepare.sh --stage 5 --prepare-musan true"
      exit 1
    fi
    ;;
esac

export CUDA_VISIBLE_DEVICES=$cuda_visible_devices
world_size=$(echo $cuda_visible_devices | tr ',' '\n' | wc -l)

log "Zipformer-$model_size, $loss_type, $train_data, $world_size GPU(s), max_duration $max_duration, lr_epochs $lr_epochs, num_epochs $num_epochs, $exp_dir"

./zipformer/train.py \
  --world-size $world_size \
  --master-port $master_port \
  --num-epochs $num_epochs \
  --start-epoch $start_epoch \
  --start-batch $start_batch \
  --exp-dir $exp_dir \
  --causal 1 \
  --bpe-model $bpe_model \
  --manifest-dir $manifest_dir \
  --train-data $train_data \
  --enable-musan $use_musan \
  --musan-manifest $musan_manifest \
  --max-duration $max_duration \
  --base-lr $base_lr \
  --lr-epochs $lr_epochs \
  --use-bf16 $use_bf16 \
  --use-fp16 $use_fp16 \
  --num-workers $num_workers \
  "${loss_args[@]}" \
  ${model_args[@]+"${model_args[@]}"}

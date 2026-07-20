#!/bin/bash

# DP-RoZO: DP-AggZO with RoZO (Riemannian ZO on the LoRA manifold) directions.
# Example:
# CUDA_VISIBLE_DEVICES=0 DPZERO_PRIVACY_EPS=6 DP_SAMPLE_RATE=0.0625 STEP=1000 SEED=42 NUM_DIRECTION=64 RANDOM_DIRECTION_SEED=100 LR=1e-4 DPZERO_THRESHOLD=15 TASK="RTE" bash examples/dprozo.sh

TASK=${TASK:-SST-2}
K=${K:-512}
SEED=${SEED:-42}
BS=${BS:-64}
LR=${LR:-1e-4}
EPS=${EPS:-1e-3}
WD=${WD:-0}
STEP=${STEP:-1000}
EVAL_STEP=${EVAL_STEP:-100}
MODEL=${MODEL:-roberta-large}

DPZERO_THRESHOLD=${DPZERO_THRESHOLD:-200.0}
DPZERO_PRIVACY_EPS=${DPZERO_PRIVACY_EPS:-6.0} # -1 means non-DP
DPZERO_PRIVACY_DELTA=${DPZERO_PRIVACY_DELTA:-1e-5}
DP_SAMPLE_RATE=${DP_SAMPLE_RATE:-0.0416}
NUM_DIRECTION=${NUM_DIRECTION:-64}
RANDOM_DIRECTION_SEED=${RANDOM_DIRECTION_SEED:--1}
SAMPLER_SEED=${SAMPLER_SEED:--1}

# LoRA / RoZO knobs
LORA_R=${LORA_R:-8}
LORA_ALPHA=${LORA_ALPHA:-16}
ROZO_RETRACT_INTERVAL=${ROZO_RETRACT_INTERVAL:-50}
ROZO_MOMENTUM=${ROZO_MOMENTUM:-0.0}   # 0 = RoZO, e.g. 0.9 = RoZO-M
ROZO_INIT_STD=${ROZO_INIT_STD:-0.02}

GR_TAG=seed$SEED-lr$LR-eps$EPS-wd$WD-step$STEP-evalstep$EVAL_STEP-r$LORA_R-ri$ROZO_RETRACT_INTERVAL-mom$ROZO_MOMENTUM
EXTRA_TAG=${EXTRA_TAG:-rozo-}
TAG=${TAG:-k${K}-${MODEL}-dprozo-${TASK}-${EXTRA_TAG}}
echo "Grid search tag: $GR_TAG"
echo "Tag: $TAG"

TYPE=prompt GRID_TAG=$GR_TAG TAG=$TAG STEPS=$STEP TASK=$TASK SEED=$SEED MODEL=$MODEL K=$K \
    bash examples/run_fewshot_aggzo.sh \
    --per_device_train_batch_size $BS \
    --learning_rate $LR \
    --eval_steps $EVAL_STEP \
    --weight_decay $WD \
    --zero_order_eps $EPS \
    --zero_order_optim \
    --lr_scheduler_type "constant" \
    --optimizer "sgd" \
    --efficient_zero_order \
    --dpzero \
    --dpzero_clip_threshold $DPZERO_THRESHOLD \
    --dp_epsilon $DPZERO_PRIVACY_EPS \
    --dp_delta $DPZERO_PRIVACY_DELTA \
    --dp_sample_rate $DP_SAMPLE_RATE \
    --n $NUM_DIRECTION \
    --random_direction_seed $RANDOM_DIRECTION_SEED \
    --sampler_seed $SAMPLER_SEED \
    --apply_lora \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --rozo \
    --rozo_retract_interval $ROZO_RETRACT_INTERVAL \
    --rozo_momentum $ROZO_MOMENTUM \
    --rozo_init_std $ROZO_INIT_STD \
    $@

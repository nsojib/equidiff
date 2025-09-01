#!/bin/bash

THIS_COMPUTER_ID="vast136"


TASK_NAME="mug_cleanup_d1"
CONFIG_NAME="train_diffusion_unet"
DATASET_PATH="/home/carl_ma/ns/gib_mug_abs_s4_60.hdf5"

SEEDS=(42 43 44)

SUFFIX="s2i"
for SEED in "${SEEDS[@]}"; do
    RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
    python train.py --config-name=$CONFIG_NAME \
        task_name=$TASK_NAME \
        dataset_path=$DATASET_PATH \
        training.seed=$SEED \
        training.num_epochs=401 \
        hydra.run.dir="$RUN_DIR" \
        n_demo=60
done


# python train.py --config-name="train_bc_rnn" \
#     task_name="mug_cleanup_d1" \
#     dataset_path="/root/gib_mug_abs_s4_60_s2ie.hdf5" \
#     training.seed=42 \
#     training.num_epochs=401 \
#     n_demo=60


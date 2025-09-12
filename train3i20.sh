#!/bin/bash

THIS_COMPUTER_ID="77"

#------------------------square------------------------#

# TASK_NAME="square_d2"
# CONFIG_NAME="train_diffusion_unet"
# DATASET_PATH="/home/carl_ma/ns/gib_square_abs_s4_70.hdf5" 
# SEEDS=(42 43 44)

#------------------------coffee------------------------#

# TASK_NAME="coffee_d2"
# CONFIG_NAME="train_diffusion_unet"
# DATASET_PATH="/home/carl_ma/ns/gib_coffee_abs_s4_70.hdf5"

# # SEEDS=(42 43 44)
# SEEDS=(43 44)


#---------------------end coffee---------------------#

#-------------------mug------------------------------
TASK_NAME="mug_cleanup_d1"
CONFIG_NAME="train_diffusion_unet"
# DATASET_PATH="/home/carl_ma/ns/gib_mug_abs_s4_60.hdf5"
DATASET_PATH="/home/carl_ma/ns/gib_mug_abs_s4_60_mi.hdf5"

SEEDS=(42 43 44)

# SUFFIX="gib_rm20_i20"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/segs_index_rm20_gib_gib_mug_s4_60_param_h200_M42.json" \
#         n_demo=60 \
#         training.rollout_every=20 \
#         training.sample_every=20 \
#         training.checkpoint_every=20
# done

SUFFIX="gib_good_i20"
for SEED in "${SEEDS[@]}"; do
    RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
    python train.py --config-name=$CONFIG_NAME \
        task_name=$TASK_NAME \
        dataset_path=$DATASET_PATH \
        training.seed=$SEED \
        training.num_epochs=401 \
        hydra.run.dir="$RUN_DIR" \
        dataset_filter_key="good"  \
        training.rollout_every=20 \
        training.sample_every=20 \
        training.checkpoint_every=20
done


#----------------------kitchen-----------------------#
# 

# TASK_NAME="kitchen_d1"
# CONFIG_NAME="train_diffusion_unet"
# DATASET_PATH="/home/carl_ma/ns/gib_kitchen_abs_s4_50_mi.hdf5"

# SEEDS=(42 43 44) 


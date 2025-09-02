#!/bin/bash

THIS_COMPUTER_ID="77"

#------------------------square------------------------#

# TASK_NAME="square_d2"
# CONFIG_NAME="train_diffusion_unet"
# DATASET_PATH="/home/carl_ma/ns/gib_square_abs_s4_70.hdf5" 
# SEEDS=(42 43 44)

# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         dataset_filter_key="good"  \
#         training.seed=$SEED \
#         training.num_epochs=400 \
#         hydra.run.dir="$RUN_DIR"
# done

# SUFFIX="bed_rm58"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/masked_0_segs_index_rm_58.json" \
#         n_demo=70
# done


# SUFFIX="deminf_rm40"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/deminf_segs_index_rm_40.json" \
#         n_demo=70
# done

# SUFFIX="gib_rm40"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/segs_index_rm40_gib_gib_square_abs_s4_70.json" \
#         n_demo=70
# done

# SUFFIX="gib_rm30_1037"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/segs_index_rm30_gib_gib_square_abs_s4_70_param_h200_1037.json" \
#         n_demo=70
# done


# SUFFIX="bed_rm60"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/square_bed_segs_index_rm_60.json" \
#         n_demo=70
# done

# SUFFIX="lof_rm40"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/lof_square_segs_indices_rm40_gib_square_abs_s4_70.json" \
#         n_demo=70
# done


#------------------------coffee------------------------#

TASK_NAME="coffee_d2"
CONFIG_NAME="train_diffusion_unet"
DATASET_PATH="/home/carl_ma/ns/gib_coffee_abs_s4_70.hdf5"

# SEEDS=(42 43 44)
SEEDS=(43 44)

# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=400 \
#         hydra.run.dir="$RUN_DIR" \
#         n_demo=70
# done

# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         dataset_filter_key="good"  \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" 
# done



# SUFFIX="deminf_rm40"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/equidiff/mimicgen_image_inference/coffee_s4/ksg/seed-1/deminf_segs_index_rm_40.json" \
#         n_demo=70
# done


# SUFFIX="gib_rm20"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/segs_index_rm20_gib_gib_coffee_s4_70.json" \
#         n_demo=70
# done

# SUFFIX="deminf_rm60"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/coffee_deminf_segs_index_rm_60.json" \
#         n_demo=70
# done

# moved to vast126
# moved back to 77 for seed 43,44
SUFFIX="lof_rm30"
for SEED in "${SEEDS[@]}"; do
    RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
    python train.py --config-name=$CONFIG_NAME \
        task_name=$TASK_NAME \
        dataset_path=$DATASET_PATH \
        training.seed=$SEED \
        training.num_epochs=401 \
        hydra.run.dir="$RUN_DIR" \
        segments_toremove_file="/home/carl_ma/ns/lof_coffee_segs_indices_rm30_gib_coffee_s4_70.json" \
        n_demo=70
done


#---------------------end coffee---------------------#

#-------------------mug------------------------------
# TASK_NAME="mug_cleanup_d1"
# CONFIG_NAME="train_diffusion_unet"
# DATASET_PATH="/home/carl_ma/ns/gib_mug_abs_s4_60.hdf5"

# SEEDS=(42 43 44)

# SUFFIX="gib_rm40"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/segs_index_rm40_gib_gib_mug_s4_60.json" \
#         n_demo=60
# done

# SUFFIX="deminf_rm60"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/mug_deminf_segs_index_rm_60.json" \
#         n_demo=60
# done

# SUFFIX="lof_rm60"
# for SEED in "${SEEDS[@]}"; do
#     RUN_DIR="data/outputs/${TASK_NAME}_${SUFFIX}_${THIS_COMPUTER_ID}/SEED_${SEED}_$(date +%Y.%m.%d)_$(date +%H.%M.%S)"
#     python train.py --config-name=$CONFIG_NAME \
#         task_name=$TASK_NAME \
#         dataset_path=$DATASET_PATH \
#         training.seed=$SEED \
#         training.num_epochs=401 \
#         hydra.run.dir="$RUN_DIR" \
#         segments_toremove_file="/home/carl_ma/ns/lof_mug_segs_indices_rm60_gib_mug_s4_60.json" \
#         n_demo=60
# done



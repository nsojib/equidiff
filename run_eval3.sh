#!/bin/bash


# TASK="coffee_p1_again"
# CHECKPOINT_PATH="/home/carl_lab/equidiff/data/outputs/2025.03.06/14.28.45_diff_c_coffee_d2/checkpoints/epoch=0280-test_mean_score=0.780.ckpt"

TASK="kitchen_rm5"
# CHECKPOINT_PATH="/home/carl_lab/equidiff/data/outputs/2025.03.22/15.31.38_diff_c_kitchen_d1/checkpoints/epoch=0180-test_mean_score=0.900.ckpt"
CHECKPOINT_PATH="/home/carl_lab/equidiff/data/outputs/2025.03.23/02.54.49_diff_c_kitchen_d1/checkpoints/epoch=0200-test_mean_score=0.840.ckpt"


BASE_OUTPUT_DIR="data/{$TASK}_eval_output"
SEEDS=(42 100 1000)

# Loop through each seed and run the command
for SEED in "${SEEDS[@]}"; do
    OUTPUT_DIR="${BASE_OUTPUT_DIR}_seed${SEED}"  # Append seed to output dir
    echo "Running evaluation with seed ${SEED}, output will be saved to ${OUTPUT_DIR}"
    
    python eval.py \
        --checkpoint "$CHECKPOINT_PATH" \
        -o "$OUTPUT_DIR" \
        --seed "$SEED"
done

echo "All evaluations completed."


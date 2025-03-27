#!/bin/bash
# Usage: ./run_experiments.sh [additional python flags like --exp1, --exp2, ...]

# Set default parameter values
MODEL_DEFAULT="pythia_12b"
LAYER_ID_DEFAULT=1
SAVE_DIR_DEFAULT="./results"

# List of revisions to iterate over (or replace with a list of models if preferred)
REVISIONS=(step0 step1 step2 step4 step8 step16 step32 step64 step128 step256 step512 step1000 step2000 step4000 step6000 step8000 step10000 step12000 step14000 step16000 step20000 step24000 step28000 step32000 step36000 step40000 step50000 step60000 step70000 step80000 step90000 step100000 step110000 step120000 step130000 step140000 step143000)

# Capture any extra command-line arguments for experiments
EXTRA_ARGS="$@"

for revision in "${REVISIONS[@]}"; do
    echo "Launching experiment for model: $MODEL_DEFAULT:$revision"
    # The --savedir argument is modified to include the revision so that results are saved separately.
    python main_llm.py \
        --model "$MODEL_DEFAULT" \
        --revision "$revision" \
        $EXTRA_ARGS \
        --layer_id "$LAYER_ID_DEFAULT" \
        --savedir "${SAVE_DIR_DEFAULT}/${MODEL_DEFAULT}"

    # remove hf cache:
    rm -rf ~/.cache/huggingface/hub
done

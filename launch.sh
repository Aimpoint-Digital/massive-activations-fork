#!/bin/bash
# Usage: ./run_experiments.sh [additional python flags like --exp1, --exp2, ...]

# Set default parameter values
MODEL_DEFAULT="pythia_70m"
LAYER_ID_DEFAULT=1
SAVE_DIR_DEFAULT="./results"

# List of revisions to iterate over (or replace with a list of models if preferred)
# ckpt_000 ckpt_009 ckpt_018
REVISIONS=(ckpt_027 ckpt_036 ckpt_045 ckpt_054 ckpt_063 ckpt_072 ckpt_081 \
        ckpt_090 ckpt_099 ckpt_108 ckpt_117 ckpt_126 ckpt_135 ckpt_144 ckpt_153 ckpt_162 ckpt_171 \
        ckpt_180 ckpt_189 ckpt_198 ckpt_207 ckpt_216 ckpt_225 ckpt_234 ckpt_243 ckpt_252 ckpt_261 \
        ckpt_270 ckpt_279 ckpt_288 ckpt_297 ckpt_306 ckpt_315 ckpt_324 ckpt_333 ckpt_342 ckpt_351 main)

REVISIONS=(step0 step1 step2 step4 step8 step16 step32 step64 step128 step256 step512 step1000 step2000 step4000 step6000 step8000 step10000 step12000 step14000 step16000 step18000 step20000 step22000 step24000 step26000 step28000 step30000 step32000 step34000 step36000 step38000 step40000 step42000 step44000 step46000 step48000 step50000 step52000 step54000 step56000 step58000 step60000 step62000 step64000 step66000 step68000 step70000 step80000 step90000 step100000 step110000 step120000 step130000 step140000 step143000)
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

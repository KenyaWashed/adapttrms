#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

DOMAIN=$1
MODEL=$2
ADD_BOS=$3
MODEL_PARALLEL=$4
N_GPU=$5
MODEL_TYPE=${6:-huggingface}
VOCAB_SIZE=${7:-50000}
shift 6
EXTRA_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == vocab_size=* ]]; then
        VOCAB_SIZE="${arg#vocab_size=}"
    else
        EXTRA_ARGS+=("$arg")
    fi
 done
OUTPUT_DIR='/tmp/output/' # for saving the prediction files
RES_DIR='/tmp/res/' # for saving the evaluation scores of each task
CACHE_DIR='/tmp/cache' # for caching hf models and datasets

if [ ${DOMAIN} == 'biomedicine' ]; then
    TASK='MQP+PubMedQA+RCT+USMLE+ChemProt'
elif [ ${DOMAIN} == 'finance' ]; then
    TASK='NER+FPB+FiQA_SA+Headline+ConvFinQA'
elif [ ${DOMAIN} == 'law' ]; then
    TASK='CaseHOLD+SCOTUS+UNFAIR_ToS'
else
    TASK=${DOMAIN}
fi

echo "Domain-specific tasks: ${TASK}"
echo "MODEL: ${MODEL}"
echo "MODEL_TYPE: ${MODEL_TYPE}"
echo "ADD_BOS: ${ADD_BOS}"
echo "MODEL_PARALLEL: ${MODEL_PARALLEL}"
echo "N_GPU: ${N_GPU}"

if [ ${MODEL_TYPE} == 'custom' ]; then
    echo "Custom model detected; using the requested GPU configuration for distributed execution."
fi

# For model-parallel mode, use a single process that shards the model across the visible GPUs.
if [ "${MODEL_PARALLEL}" == 'True' ] || [ "${MODEL_PARALLEL}" == 'true' ]; then
    if [ ${N_GPU} == '8' ]; then
        CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7' accelerate launch --num_processes 1 \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    elif [ ${N_GPU} == '4' ]; then
        CUDA_VISIBLE_DEVICES='0,1,2,3' accelerate launch --num_processes 1 \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    elif [ ${N_GPU} == '2' ]; then
        CUDA_VISIBLE_DEVICES='0,1' accelerate launch --num_processes 1 \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    elif [ ${N_GPU} == '1' ]; then
        CUDA_VISIBLE_DEVICES='0' accelerate launch --num_processes 1 \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    fi
else
    if [ ${N_GPU} == '8' ]; then
        CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7' accelerate launch --num_processes ${N_GPU} --multi_gpu \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    elif [ ${N_GPU} == '4' ]; then
        CUDA_VISIBLE_DEVICES='0,1,2,3' accelerate launch --num_processes ${N_GPU} --multi_gpu \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    elif [ ${N_GPU} == '2' ]; then
        CUDA_VISIBLE_DEVICES='0,1' accelerate launch --num_processes ${N_GPU} --multi_gpu \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    elif [ ${N_GPU} == '1' ]; then
        CUDA_VISIBLE_DEVICES='0' accelerate launch --num_processes 1 \
            inference.py task_name=${TASK} model_name=${MODEL} model_type=${MODEL_TYPE} add_bos_token=${ADD_BOS} vocab_size=${VOCAB_SIZE} ${EXTRA_ARGS[@]} \
            output_dir=${OUTPUT_DIR} res_dir=${RES_DIR} cache_dir=${CACHE_DIR} model_parallel=${MODEL_PARALLEL} \
            hydra.run.dir=/tmp
    fi
fi

# Post-inference: print saved prediction/eval files and optionally query HF dataset API
echo
echo "Post-inference: checking output and res dirs..."

if compgen -G "${OUTPUT_DIR}*" > /dev/null; then
    for f in "${OUTPUT_DIR}"*; do
        echo "saved pred to:  $f"
        sed -n '1,200p' "$f" || true
    done
else
    echo "No files in ${OUTPUT_DIR}"
fi

if compgen -G "${RES_DIR}*" > /dev/null; then
    for f in "${RES_DIR}"*; do
        echo "saved eval res to:  $f"
        sed -n '1,200p' "$f" || true
    done
else
    echo "No files in ${RES_DIR}"
fi

# Optional: perform an HTTP GET to a HuggingFace dataset URL if provided via HF_DATASET_URL
# Example usage:
#   HF_DATASET_URL="https://huggingface.co/api/datasets/AdaptLLM/finance-tasks/tree/48d43d2ae814fc7ee8947698e4754c7f1468ad0b/NER?recursive=false&expand=false" \
#   ./scripts/inference.sh finance <model> <add_bos> <model_parallel> <n_gpu>
if [ -n "${HF_DATASET_URL:-}" ]; then
    echo
    echo "HTTP Request: GET ${HF_DATASET_URL}"
    echo "Response:"
    curl -s -i "${HF_DATASET_URL}" || true
fi
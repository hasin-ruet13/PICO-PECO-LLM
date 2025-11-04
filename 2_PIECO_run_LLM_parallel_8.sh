#!/bin/bash
# terminal > chmod +x 2_PIECO_run_LLM_parallel_8.sh
#          > nohup ./2_PIECO_run_LLM_parallel_8.sh
# Directory paths
INPUT_DIR="Datasets/"
OUTPUT_DIR="Outputs/PIECO/llama32-3b-it_prompt4/"
MODEL_ID="meta-llama/Llama-3.2-3B-Instruct"

# Make sure output directory exists
mkdir -p $OUTPUT_DIR

# Launch 8 parallel jobs on 8 GPUs
CUDA_VISIBLE_DEVICES=0 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_00.csv \
  --output $OUTPUT_DIR/out_split_00.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=1 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_01.csv \
  --output $OUTPUT_DIR/out_split_01.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=2 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_02.csv \
  --output $OUTPUT_DIR/out_split_02.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=3 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_03.csv \
  --output $OUTPUT_DIR/out_split_03.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=4 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_04.csv \
  --output $OUTPUT_DIR/out_split_04.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=5 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_05.csv \
  --output $OUTPUT_DIR/out_split_05.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=6 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_06.csv \
  --output $OUTPUT_DIR/out_split_06.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=7 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_07.csv \
  --output $OUTPUT_DIR/out_split_07.txt \
  --model_id $MODEL_ID &

wait
echo "✅ All parallel jobs with $MODEL_ID finished!"

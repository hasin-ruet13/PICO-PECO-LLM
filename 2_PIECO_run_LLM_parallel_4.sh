#!/bin/bash
# terminal > chmod +x 2_PIECO_run_LLM_parallel_4.sh
#          > nohup ./2_PIECO_run_LLM_parallel_4.sh


# Run Gemma-2-9B in 2 waves (4 processes at a time, each sees 2 GPUs)

INPUT_DIR="Datasets"
OUTPUT_DIR="Outputs/PIECO/gemma-2-9b-it"
MODEL_ID="google/gemma-2-9b-it"

mkdir -p $OUTPUT_DIR

echo "🚀 Starting wave 1 (splits 00–03)..."

CUDA_VISIBLE_DEVICES=0,1 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_00.csv \
  --output $OUTPUT_DIR/out_gpu00.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=2,3 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_01.csv \
  --output $OUTPUT_DIR/out_gpu01.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=4,5 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_02.csv \
  --output $OUTPUT_DIR/out_gpu02.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=6,7 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_03.csv \
  --output $OUTPUT_DIR/out_gpu03.txt \
  --model_id $MODEL_ID &

wait
echo "✅ Wave 1 finished!"

echo "🚀 Starting wave 2 (splits 04–07)..."

CUDA_VISIBLE_DEVICES=0,1 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_04.csv \
  --output $OUTPUT_DIR/out_gpu04.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=2,3 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_05.csv \
  --output $OUTPUT_DIR/out_gpu05.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=4,5 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_06.csv \
  --output $OUTPUT_DIR/out_gpu06.txt \
  --model_id $MODEL_ID &

CUDA_VISIBLE_DEVICES=6,7 python 1_PIECO.py \
  --input $INPUT_DIR/unique_pubmed_split_07.csv \
  --output $OUTPUT_DIR/out_gpu07.txt \
  --model_id $MODEL_ID &

wait
echo "✅ All waves finished for $MODEL_ID!"

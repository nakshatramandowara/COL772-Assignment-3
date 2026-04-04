#!/bin/bash
mkdir -p logs

COMMON="--batch_size 8 --accumulation_steps 2 --num_epochs 3"

echo "═══ Run 1: Baseline ═══"
accelerate launch train.py $COMMON \
    --run_name baseline \
    --output_path output/baseline \
    --lora_lr 2e-4 --embed_lr 1e-4 --cls_lr 1e-3 \
    --lora_layers 8 --lora_targets qv --head_type linear \
    2>&1 | tee logs/baseline.log

echo "═══ Run 2: Lower LR ═══"
accelerate launch train.py $COMMON \
    --run_name low_lr \
    --output_path output/low_lr \
    --lora_lr 5e-5 --embed_lr 5e-5 --cls_lr 5e-4 \
    --lora_layers 8 --lora_targets qv --head_type linear \
    2>&1 | tee logs/low_lr.log

echo "═══ Run 3: More LoRA layers ═══"
accelerate launch train.py $COMMON \
    --run_name lora16 \
    --output_path output/lora16 \
    --lora_lr 1e-4 --embed_lr 5e-5 --cls_lr 5e-4 \
    --lora_layers 16 --lora_targets qv --head_type linear \
    2>&1 | tee logs/lora16.log

echo "═══ Run 4: MLP head ═══"
accelerate launch train.py $COMMON \
    --run_name mlp_head \
    --output_path output/mlp_head \
    --lora_lr 1e-4 --embed_lr 5e-5 --cls_lr 5e-4 \
    --lora_layers 8 --lora_targets qv --head_type mlp \
    2>&1 | tee logs/mlp_head.log

echo "═══ Run 5: Wide LoRA + MLP ═══"
accelerate launch train.py $COMMON \
    --run_name wide_mlp \
    --output_path output/wide_mlp \
    --lora_lr 5e-5 --embed_lr 5e-5 --cls_lr 5e-4 \
    --lora_layers 8 --lora_targets qkvo --head_type mlp \
    2>&1 | tee logs/wide_mlp.log

echo ""
echo "═══════════════════════════"
echo "        SUMMARY"
echo "═══════════════════════════"
for f in logs/*.log; do
    name=$(basename "$f" .log)
    best=$(grep "Done — Best" "$f" | tail -1)
    echo "  $name: $best"
done
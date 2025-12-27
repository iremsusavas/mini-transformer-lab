#!/bin/bash
# Run all experiments and generate plots

echo "=== Mini Transformer Lab: Running All Experiments ==="
echo ""

# Create necessary directories
mkdir -p results
mkdir -p data

# Run training experiments
echo "1. Training baseline (Pre-LN + RMSNorm + GELU)..."
python train.py baseline

echo ""
echo "2. Training Post-LN variant..."
python train.py post_ln

echo ""
echo "3. Training LayerNorm variant..."
python train.py layernorm

echo ""
echo "4. Training SwiGLU variant..."
python train.py swiglu

echo ""
echo "=== Running Benchmarks ==="

# Run benchmarks for baseline
if [ -f "results/pre_rms_gelu_config.json" ] && [ -f "results/pre_rms_gelu_model.pt" ]; then
    echo "Benchmarking baseline..."
    python bench.py results/pre_rms_gelu_config.json results/pre_rms_gelu_model.pt 100
fi

echo ""
echo "=== Generating Plots ==="
python plots.py

echo ""
echo "=== Done! Check results/ directory for plots ==="


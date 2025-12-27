#!/bin/bash
# Run advanced experiments: LR sweep, clipping ablation, deep model, norm comparison

echo "=== Running Advanced Experiments ==="
echo ""

# Detect Python command
if command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
elif command -v python &> /dev/null; then
    PYTHON_CMD=python
else
    echo "Error: Python not found. Please install Python 3.7+"
    exit 1
fi

# Activate virtual environment if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Learning Rate Sweep
echo "1. Learning Rate Sweep..."
$PYTHON_CMD train.py lr_1e4
$PYTHON_CMD train.py lr_3e4
$PYTHON_CMD train.py lr_1e3

echo ""
echo "2. Clipping Threshold Ablation..."
$PYTHON_CMD train.py clip_0.5
$PYTHON_CMD train.py clip_1.0
$PYTHON_CMD train.py clip_2.0

echo ""
echo "3. Deep Model (10 layers)..."
$PYTHON_CMD train.py deep_pre_ln
$PYTHON_CMD train.py deep_post_ln

echo ""
echo "4. RMSNorm vs LayerNorm Comparison..."
$PYTHON_CMD train.py rmsnorm
$PYTHON_CMD train.py layernorm_comp

echo ""
echo "=== Generating All Plots ==="
$PYTHON_CMD plots.py

echo ""
echo "=== Done! ==="
echo "New plots generated:"
echo "  - plot5_lr_sweep.png"
echo "  - plot6_clip_ablation.png"
echo "  - plot7_norm_comparison.png"
echo "  - plot8_deep_model.png"


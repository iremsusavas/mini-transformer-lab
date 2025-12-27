# Mini Transformer Lab: 4 Changes, 4 Graphs

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A hands-on experiment demonstrating the real-world impact of different transformer architecture choices through systematic comparisons. This project implements a modular decoder-only transformer and measures the effects of architectural variations on training stability, convergence speed, and inference efficiency.

## 🎯 Key Features

- **Modular Architecture**: Easy-to-swap components (Pre-LN/Post-LN, LayerNorm/RMSNorm, GELU/SwiGLU)
- **Systematic Experiments**: Controlled comparisons with identical hyperparameters
- **Production-Ready Optimizations**: KV cache implementation with benchmarking
- **Comprehensive Metrics**: Training stability, gradient norms, inference speed, memory footprint
- **Reproducible**: Fixed seeds, detailed logging, saved configurations

## 🎯 What This Project Shows

This project implements a small decoder-only transformer (toy GPT) and measures the impact of 4 key architectural changes:

1. **Norm Placement**: Pre-LN vs Post-LN (stability difference)
2. **Norm Type**: LayerNorm vs RMSNorm (speed/stability trade-off)
3. **MLP Type**: GELU MLP vs SwiGLU (loss difference)
4. **KV Cache**: Cache ON vs OFF (tokens/sec difference)
5. **Bonus**: KV memory footprint measurement (advanced)

## 📊 Results & Visualizations

The project generates 8 comprehensive plots analyzing different aspects of transformer architecture:

### Core Graphs (4)
1. **Train + Validation Loss** - Pre-LN vs Post-LN comparison showing convergence differences
2. **Grad Norm (p50/p95) + Clipping** - Training stability visualization with gradient spike analysis
3. **Tokens/sec** - KV cache ON vs OFF performance demonstrating inference speedup
4. **Memory vs Context** - Persistent KV cache size + Peak memory during decoding

### Advanced Graphs (4 additional)
5. **LR Sweep** - Learning rate impact on convergence (1e-4, 3e-4, 1e-3)
6. **Clipping Ablation** - Gradient clipping threshold analysis (0.5, 1.0, 2.0)
7. **RMSNorm vs LayerNorm** - Direct normalization comparison with same architecture
8. **Deep Model** - Pre-LN vs Post-LN stability difference amplified with 10 layers

> **Note**: All plots are saved to `results/` directory after running experiments. See the "What Changed, What Happened, Why?" section below for detailed interpretation.

## 🏗️ Project Structure

```
.
├── model.py          # Modular transformer implementation
├── train.py          # Training script with experiment tracking
├── bench.py          # Inference benchmarking (KV cache on/off)
├── plots.py          # Generate the 4 comparison graphs
├── download_data.py  # Download datasets (WikiText-2, TinyStories)
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## 🚀 Quick Start

### One-Command Setup & Run

The easiest way to get started:

```bash
./run.sh
```

This will:
1. Create a Python virtual environment
2. Install all dependencies
3. **Download dataset automatically** (WikiText-2)
4. Train all 4 model variants
5. Run benchmarks
6. Generate all plots

### Manual Setup (Alternative)

If you prefer manual setup:

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset
python download_data.py wikitext  # or: tinystories, simple

# 4. Run experiments

# Core experiments (required for main plots)
python train.py baseline
python train.py post_ln
python train.py layernorm
python train.py swiglu

# Advanced experiments (optional, see EXPERIMENTS.md)
# Or run all at once:
./run_advanced_experiments.sh

# 5. Run benchmarks
python bench.py results/pre_rms_gelu_config.json results/pre_rms_gelu_model.pt 100

# 6. Generate plots
python plots.py
```

### Other Commands

```bash
# Train a specific experiment
./run.sh train baseline

# Generate plots only
./run.sh plots

# Run benchmark only
./run.sh bench results/pre_rms_gelu_config.json results/pre_rms_gelu_model.pt 100

# Download different dataset
python download_data.py wikitext    # WikiText-2 (recommended, ~4MB)
python download_data.py tinystories  # TinyStories (larger)
python download_data.py simple       # Simple text (very small)
```

## 📈 Experiment Details

### Model Configuration

All experiments use the same base configuration (optimized for speed):
- **Layers**: 4 (reduced for faster training)
- **d_model**: 128 (reduced for faster training)
- **n_heads**: 4
- **d_ff**: 512 (reduced for faster training)
- **Block size**: 64 (reduced for faster training)
- **Batch size**: 64
- **Learning rate**: 3e-4
- **Max steps**: 1,000 (reduced for faster experiments; increase for better results)

Only one component changes per experiment to isolate the effect.

### Experiments

#### Core Experiments

**Baseline**
- **Norm position**: Pre-LN
- **Norm type**: RMSNorm
- **MLP**: GELU
- **KV cache**: ON (for inference)

**Post-LN**
- Changes: Norm position → Post-LN
- **What to observe**: Training stability (gradient norms), convergence speed

**LayerNorm**
- Changes: RMSNorm → LayerNorm
- **What to observe**: Training dynamics, slight speed difference

**SwiGLU**
- Changes: GELU MLP → SwiGLU
- **What to observe**: Final loss, convergence behavior

#### Advanced Experiments

**Learning Rate Sweep** (`lr_1e4`, `lr_3e4`, `lr_1e3`)
- Tests: 1e-4, 3e-4, 1e-3 learning rates
- **What to observe**: Optimal LR, convergence speed

**Clipping Threshold Ablation** (`clip_0.5`, `clip_1.0`, `clip_2.0`)
- Tests: 0.5, 1.0, 2.0 gradient clipping thresholds
- **What to observe**: Clipping frequency vs final loss trade-off

**Deep Model** (`deep_pre_ln`, `deep_post_ln`)
- Tests: 10-layer model with Pre-LN vs Post-LN
- **What to observe**: Stability difference amplifies with depth

**RMSNorm vs LayerNorm** (`rmsnorm`, `layernorm_comp`)
- Direct comparison: Same setup, different norm types
- **What to observe**: Training dynamics, speed difference

## 🔬 What Changed, What Happened, Why?

### 1. Pre-LN vs Post-LN

**What changed**: Normalization layer position (before vs after attention/MLP)

**What happened**: 
- Pre-LN typically shows more stable gradients
- Post-LN may have gradient spikes early in training
- Pre-LN often converges faster

**Why**: Pre-LN normalizes inputs to each sub-layer, preventing activation explosion. Post-LN normalizes after residual connections, which can lead to gradient flow issues in deep networks.

### 2. RMSNorm vs LayerNorm

**What changed**: Normalization formula (RMS vs mean+var)

**What happened**:
- RMSNorm is slightly faster (no mean computation)
- Similar training dynamics
- RMSNorm is used in modern models (LLaMA, PaLM)

**Why**: RMSNorm removes the mean-centering step, reducing computation while maintaining similar normalization properties.

### 3. GELU vs SwiGLU

**What changed**: MLP activation function

**What happened**:
- SwiGLU often achieves lower final loss
- Slightly different convergence curve
- Used in state-of-the-art models (PaLM, LLaMA)

**Why**: SwiGLU uses a gated mechanism (gate × up) that allows the model to better control information flow, often leading to better performance.

### 4. KV Cache ON vs OFF

**What changed**: Whether to cache key-value pairs during generation

**What happened**:
- KV cache ON: Much faster generation (2-10x speedup)
- KV cache OFF: Recomputes all previous tokens each step
- Memory usage increases with context length (linear)

**Why**: During autoregressive generation, most of the computation is redundant. KV cache stores previous computations, avoiding recomputation of past tokens.

## 📝 Dataset

The project automatically downloads WikiText-2 (small, ~4MB) if no dataset is found. You can also use:

- **WikiText-2** (recommended): Small, fast, standard benchmark
- **TinyStories**: Larger, good for learning
- **Simple text**: Very small, for quick testing

To download manually:
```bash
python download_data.py wikitext
```

## ⚡ Training Speed

**Optimized for faster training:**
- Smaller model size (128 dim, 4 layers)
- Reduced sequence length (64 tokens)
- Larger batch size (64)
- Fewer steps (1000) - still shows clear differences
- Fused optimizer (if available)

**Time estimates:**
- **CPU**: ~30-60 minutes per experiment (1k steps)
- **GPU**: ~5-10 minutes per experiment
- **Quick mode**: ~5 minutes (300 steps, tiny model)

## 🎓 Learning Outcomes

After running these experiments, you'll understand:

1. **Why Pre-LN is standard** - Stability matters in deep networks
2. **Why RMSNorm is popular** - Speed without sacrificing quality
3. **Why SwiGLU is used in modern LLMs** - Better performance
4. **Why KV cache is essential** - 10x speedup in production

## 📊 Interpreting Results

### Loss Curves
- **Lower is better**: Indicates better model fit
- **Smooth curves**: Stable training
- **Convergence speed**: How quickly loss decreases

### Gradient Norms
- **Spikes**: Indicate training instability
- **Smooth decrease**: Healthy training
- **Comparison**: Pre-LN should show fewer spikes than Post-LN

### Tokens/sec
- **Higher is better**: Faster inference
- **KV cache impact**: Should see 2-10x speedup
- **Production critical**: Real-world systems need high throughput

### Memory vs Context
- **Linear growth**: Expected with KV cache
- **Memory efficiency**: Important for long contexts
- **Scaling**: Shows how memory requirements grow

## 🔧 Customization

### Modify Model Size

Edit the config in `train.py`:

```python
'd_model': 256,      # Increase model size
'n_layers': 6,       # More layers
'n_heads': 8,        # More attention heads
'max_steps': 5000,   # More training steps
```

### Add New Experiments

Add to the `configs` dictionary in `train.py`:

```python
'my_experiment': {
    'norm_pos': 'pre',
    'norm_type': 'rms',
    'mlp_type': 'gelu',
    # ... other params
}
```

## 📚 References

- **Pre-LN vs Post-LN**: "On Layer Normalization in the Transformer Architecture" (Xiong et al., 2020)
- **RMSNorm**: "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
- **SwiGLU**: "GLU Variants Improve Transformer" (Shazeer, 2020)
- **KV Cache**: Standard optimization in transformer inference

## 🤝 Contributing

Feel free to:
- Add more experiments
- Improve visualization
- Add more datasets
- Optimize code

## 📄 License

MIT License - feel free to use for learning and experimentation!

---

**Built for learning and experimentation** 🚀

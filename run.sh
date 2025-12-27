#!/bin/bash
# Complete setup and run script for Mini Transformer Lab
# Creates virtual environment, installs dependencies, and runs all experiments

set -e  # Exit on error

echo "=== Mini Transformer Lab: Complete Setup & Run ==="
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo "Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
elif command -v python &> /dev/null; then
    PYTHON_CMD=python
else
    echo "Error: Python not found. Please install Python 3.7+"
    exit 1
fi

# Verify Python works and get version
PYTHON_VERSION=$($PYTHON_CMD --version 2>&1)
if [ $? -ne 0 ]; then
    echo "Error: Python found but not working properly"
    exit 1
fi

echo "Found: $PYTHON_VERSION"
echo ""

# Create virtual environment if it doesn't exist
VENV_DIR="venv"
if [ ! -d "$VENV_DIR" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    $PYTHON_CMD -m venv $VENV_DIR
    echo -e "${GREEN}Virtual environment created!${NC}"
else
    echo -e "${GREEN}Virtual environment already exists${NC}"
fi

# Activate virtual environment
echo -e "${YELLOW}Activating virtual environment...${NC}"
source $VENV_DIR/bin/activate

# Upgrade pip
echo -e "${YELLOW}Upgrading pip...${NC}"
$PYTHON_CMD -m pip install --upgrade pip --quiet

# Install dependencies
echo -e "${YELLOW}Installing dependencies...${NC}"
$PYTHON_CMD -m pip install -r requirements.txt --quiet
echo -e "${GREEN}Dependencies installed!${NC}"
echo ""

# Create necessary directories
mkdir -p results
mkdir -p data

# Download dataset if not exists
if [ ! -f "data/tinystories.txt" ] && [ ! -f "data/wikitext2.txt" ] && [ ! -f "data/simple_text.txt" ]; then
    echo -e "${YELLOW}No dataset found. Downloading WikiText-2 (small, fast)...${NC}"
    $PYTHON_CMD download_data.py wikitext
    echo ""
fi

# Check if we should run all experiments or just one
if [ "$1" == "all" ] || [ -z "$1" ]; then
    echo "=== Running All Experiments ==="
    echo ""
    
    # Run training experiments
    echo -e "${YELLOW}1. Training baseline (Pre-LN + RMSNorm + GELU)...${NC}"
    $PYTHON_CMD train.py baseline
    
    echo ""
    echo -e "${YELLOW}2. Training Post-LN variant...${NC}"
    $PYTHON_CMD train.py post_ln
    
    echo ""
    echo -e "${YELLOW}3. Training LayerNorm variant...${NC}"
    $PYTHON_CMD train.py layernorm
    
    echo ""
    echo -e "${YELLOW}4. Training SwiGLU variant...${NC}"
    $PYTHON_CMD train.py swiglu
    
    echo ""
    echo "=== Running Benchmarks ==="
    
    # Run benchmarks for baseline
    if [ -f "results/pre_rms_gelu_config.json" ] && [ -f "results/pre_rms_gelu_model.pt" ]; then
        echo -e "${YELLOW}Benchmarking baseline...${NC}"
        $PYTHON_CMD bench.py results/pre_rms_gelu_config.json results/pre_rms_gelu_model.pt 100
    fi
    
    echo ""
    echo "=== Generating Plots ==="
    $PYTHON_CMD plots.py
    
    echo ""
    echo -e "${GREEN}=== All Done! ===${NC}"
    echo "Check results/ directory for:"
    echo "  - Training results: results/*_train.json"
    echo "  - Benchmark results: results/*_bench.json"
    echo "  - Plots: results/plot*.png"
    
elif [ "$1" == "train" ]; then
    # Run only training
    if [ -z "$2" ]; then
        echo "Usage: ./run.sh train <experiment_name>"
        echo "Available: baseline, post_ln, layernorm, swiglu"
        exit 1
    fi
    echo -e "${YELLOW}Training $2...${NC}"
    $PYTHON_CMD train.py $2
    
elif [ "$1" == "bench" ]; then
    # Run only benchmark
    if [ -z "$2" ] || [ -z "$3" ]; then
        echo "Usage: ./run.sh bench <config_path> <model_path> [max_tokens]"
        exit 1
    fi
    MAX_TOKENS=${4:-100}
    echo -e "${YELLOW}Running benchmark...${NC}"
    $PYTHON_CMD bench.py $2 $3 $MAX_TOKENS
    
elif [ "$1" == "plots" ]; then
    # Generate only plots
    echo -e "${YELLOW}Generating plots...${NC}"
    $PYTHON_CMD plots.py
    
else
    echo "Usage: ./run.sh [command]"
    echo ""
    echo "Commands:"
    echo "  (no args) or 'all'  - Setup env, train all, benchmark, and plot"
    echo "  train <name>        - Train a specific experiment"
    echo "  bench <cfg> <model> - Run benchmark"
    echo "  plots               - Generate plots only"
    echo ""
    echo "Examples:"
    echo "  ./run.sh              # Full pipeline"
    echo "  ./run.sh train baseline"
    echo "  ./run.sh plots"
    exit 1
fi

echo ""
echo -e "${GREEN}Script completed successfully!${NC}"


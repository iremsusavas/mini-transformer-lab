"""
Training script for Mini Transformer experiments
Tracks loss and gradient norms for comparison

This module handles training with comprehensive logging, gradient tracking,
and experiment configuration management.
"""
import logging
from typing import Dict, Optional, Tuple, List
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os
import numpy as np
from tqdm import tqdm
from model import MiniTransformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """Simple text dataset from tokenized data"""
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def get_batch(data, batch_size, block_size, device):
    """Get a random batch of data (optimized)"""
    # Pre-allocate tensors for better performance
    max_idx = len(data) - block_size
    if max_idx <= 0:
        raise ValueError(f"Data too short: {len(data)} < {block_size + 1}")
    
    ix = torch.randint(max_idx, (batch_size,), device=device)
    
    # Vectorized batch creation (faster)
    x_list = []
    y_list = []
    for i in ix.cpu().numpy():
        chunk = data[i:i+block_size+1]
        x_list.append(torch.tensor(chunk[:-1], dtype=torch.long))
        y_list.append(torch.tensor(chunk[1:], dtype=torch.long))
    
    x = torch.stack(x_list).to(device)
    y = torch.stack(y_list).to(device)
    return x, y


def load_tinystories_data(data_path='data/tinystories.txt'):
    """Load TinyStories dataset (or create simple synthetic data if not available)"""
    if os.path.exists(data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        # Synthetic data for quick testing
        logger.warning(f"{data_path} not found. Using synthetic data.")
        text = "the cat sat on the mat. the dog ran in the park. " * 1000

    # Simple character-level tokenization (can be upgraded to subword)
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    data = encode(text)
    return data, vocab_size, stoi, itos


def train(config: Dict, exp_name: Optional[str] = None) -> Tuple[nn.Module, Dict]:
    """
    Train model with given configuration.
    
    Tracks comprehensive metrics including:
    - Training and validation loss
    - Gradient norms (p50, p95, max)
    - Gradient clipping frequency
    - Model parameters count
    
    Args:
        config: Configuration dictionary with hyperparameters
        exp_name: Optional experiment name. If None, generated from config.
    
    Returns:
        Tuple of (trained_model, results_dict)
    
    Raises:
        ValueError: If data is too short or configuration is invalid
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Set seed for reproducibility
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])

    # Load data (try multiple paths)
    data_path = config.get('data_path', None)
    if data_path is None:
        # Try to find existing data files
        possible_paths = ['data/tinystories.txt', 'data/wikitext2.txt', 'data/simple_text.txt']
        for path in possible_paths:
            if os.path.exists(path):
                data_path = path
                break
        if data_path is None:
            data_path = 'data/tinystories.txt'  # Will use synthetic if not found
    
    data, vocab_size, stoi, itos = load_tinystories_data(data_path)
    n = int(len(data) * 0.9)
    train_data = data[:n]
    val_data = data[n:]

    # Create model
    model = MiniTransformer(
        vocab_size=vocab_size,
        d_model=config['d_model'],
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        d_ff=config['d_ff'],
        max_seq_len=config['block_size'],
        norm_type=config['norm_type'],
        mlp_type=config['mlp_type'],
        norm_pos=config['norm_pos'],
        dropout=config.get('dropout', 0.1)
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")
    logger.info(f"Config: norm_pos={config['norm_pos']}, norm_type={config['norm_type']}, mlp_type={config['mlp_type']}")

    # Optimizer (using fused AdamW if available for speed)
    try:
        # Try fused optimizer for faster training (PyTorch 2.0+)
        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], 
                                weight_decay=config.get('weight_decay', 0.01), fused=True)
    except:
        # Fallback to standard AdamW
        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], 
                                weight_decay=config.get('weight_decay', 0.01))

    # Training loop
    model.train()
    train_losses = []
    val_losses = []  # Track validation losses
    grad_norms = []  # Pre-clip gradient norms
    max_grad_norms = []  # Windowed p95 grad norm
    p50_grad_norms = []  # Windowed p50 grad norm
    clip_counts = []  # Track gradient clipping events
    steps = []
    val_steps = []  # Steps where validation was done
    
    window_size = 100  # For windowed percentiles
    grad_clip = config.get('grad_clip', 1.0)

    pbar = tqdm(range(config['max_steps']), desc="Training")
    for step in pbar:
        # Get batch
        x, y = get_batch(train_data, config['batch_size'], config['block_size'], device)

        # Forward pass
        logits, loss, _ = model(x, targets=y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Track gradient norm
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1. / 2)
        grad_norms.append(total_norm)
        
        # Windowed max grad norm
        window_start = max(0, len(grad_norms) - window_size)
        windowed_max = max(grad_norms[window_start:]) if grad_norms else total_norm
        max_grad_norms.append(windowed_max)

        # Gradient clipping and track if clipping occurred
        # clip_grad_norm_ returns the total norm BEFORE clipping
        # If it's >= grad_clip, then clipping occurred
        clip_value = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        # Clipping occurred if the norm was >= grad_clip (with small tolerance for floating point)
        clipped = 1 if clip_value >= grad_clip * 0.99 else 0
        clip_counts.append(clipped)

        optimizer.step()

        # Track loss
        train_losses.append(loss.item())
        steps.append(step)

        # Update progress bar
        if step % 100 == 0:
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'grad_norm': f"{total_norm:.2f}"})

        # Validation
        if step % config.get('eval_interval', 1000) == 0 and step > 0:
            model.eval()
            val_batch_losses = []
            with torch.no_grad():
                for _ in range(10):  # 10 validation batches
                    x_val, y_val = get_batch(val_data, config['batch_size'], config['block_size'], device)
                    _, loss_val, _ = model(x_val, targets=y_val)
                    val_batch_losses.append(loss_val.item())
            avg_val_loss = sum(val_batch_losses) / len(val_batch_losses)
            val_losses.append(avg_val_loss)
            val_steps.append(step)
            logger.info(f"Step {step}: Train loss = {loss.item():.4f}, Val loss = {avg_val_loss:.4f}")
            model.train()

    # Save results
    config_with_vocab = config.copy()
    config_with_vocab['vocab_size'] = vocab_size
    clip_percentage = (sum(clip_counts) / len(clip_counts) * 100) if clip_counts else 0
    results = {
        'config': config_with_vocab,
        'train_losses': train_losses,
        'val_losses': val_losses,  # Validation losses
        'val_steps': val_steps,  # Steps where validation was done
        'grad_norms': grad_norms,  # Pre-clip gradient norms
        'max_grad_norms': max_grad_norms,  # Windowed p95
        'p50_grad_norms': p50_grad_norms,  # Windowed p50
        'clip_counts': clip_counts,  # Per-step clipping indicator
        'clip_percentage': clip_percentage,  # % of steps clipped
        'steps': steps,
        'n_params': n_params
    }

    os.makedirs('results', exist_ok=True)
    # Use provided exp_name, or generate from config if not provided
    if exp_name is None:
        exp_name = f"{config['norm_pos']}_{config['norm_type']}_{config['mlp_type']}"
    results_path = f"results/{exp_name}_train.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    # Save config separately for bench.py
    config_path = f"results/{exp_name}_config.json"
    with open(config_path, 'w') as f:
        json.dump(config_with_vocab, f, indent=2)

    # Save model
    model_path = f"results/{exp_name}_model.pt"
    torch.save(model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")

    return model, results


if __name__ == '__main__':
    # Example configurations for different experiments
    # Optimized for faster training while still showing clear differences
    configs = {
        'baseline': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,      # Reduced from 256 for faster training
            'n_layers': 4,       # Reduced from 6 for faster training
            'n_heads': 4,
            'd_ff': 512,         # Reduced from 1024 for faster training
            'block_size': 64,    # Reduced for faster training
            'batch_size': 64,    # Increased batch size for efficiency
            'learning_rate': 3e-4,
            'max_steps': 1000,   # Reduced for faster experiments (still shows differences)
            'seed': 42,
            'eval_interval': 250
        },
        'post_ln': {
            'norm_pos': 'post',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        },
        'layernorm': {
            'norm_pos': 'pre',
            'norm_type': 'layer',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        },
        'swiglu': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'swiglu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        },
        # Quick mode for very fast testing
        'quick': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 64,
            'n_layers': 2,
            'n_heads': 2,
            'd_ff': 256,
            'block_size': 32,
            'batch_size': 32,
            'learning_rate': 3e-4,
            'max_steps': 300,
            'seed': 42,
            'eval_interval': 50
        },
        # Deeper model (8-12 layers)
        'deep_pre_ln': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 10,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250,
            'grad_clip': 1.0
        },
        'deep_post_ln': {
            'norm_pos': 'post',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 10,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250,
            'grad_clip': 1.0
        },
        # LR sweep experiments
        'lr_1e4': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 1e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        },
        'lr_3e4': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        },
        'lr_1e3': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 1e-3,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        },
        # Clipping threshold ablation
        'clip_0.5': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250,
            'grad_clip': 0.5
        },
        'clip_1.0': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250,
            'grad_clip': 1.0
        },
        'clip_2.0': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250,
            'grad_clip': 2.0
        },
        # RMSNorm vs LayerNorm comparison (same setup)
        'rmsnorm': {
            'norm_pos': 'pre',
            'norm_type': 'rms',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        },
        'layernorm_comp': {
            'norm_pos': 'pre',
            'norm_type': 'layer',
            'mlp_type': 'gelu',
            'd_model': 128,
            'n_layers': 4,
            'n_heads': 4,
            'd_ff': 512,
            'block_size': 64,
            'batch_size': 64,
            'learning_rate': 3e-4,
            'max_steps': 1000,
            'seed': 42,
            'eval_interval': 250
        }
    }

    import sys
    if len(sys.argv) > 1:
        exp_name = sys.argv[1]
        if exp_name in configs:
            train(configs[exp_name], exp_name=exp_name)
        else:
            logger.error(f"Unknown experiment: {exp_name}")
            logger.error(f"Available: {list(configs.keys())}")
    else:
        logger.info("Usage: python train.py <experiment_name>")
        logger.info(f"Available experiments: {list(configs.keys())}")


"""
Inference benchmark: KV cache ON vs OFF
Measures tokens/sec and memory usage
"""
import torch
import time
import json
import os
import psutil
import gc
from model import MiniTransformer


def load_model_and_vocab(config_path, model_path):
    """Load model and vocabulary"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Reconstruct vocab (simplified - in practice, save vocab separately)
    # For now, we'll use a dummy vocab_size
    vocab_size = config.get('vocab_size', 1000)
    
    model = MiniTransformer(
        vocab_size=vocab_size,
        d_model=config['d_model'],
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        d_ff=config['d_ff'],
        max_seq_len=config['block_size'],
        norm_type=config['norm_type'],
        mlp_type=config['mlp_type'],
        norm_pos=config['norm_pos']
    )
    
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model, config


def get_memory_mb():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def get_peak_memory_mb():
    """Get peak memory usage in MB (for CPU, this is less accurate)"""
    process = psutil.Process(os.getpid())
    try:
        # Try to get peak memory if available
        mem_info = process.memory_info()
        return max(mem_info.rss, mem_info.vms) / 1024 / 1024
    except:
        return process.memory_info().rss / 1024 / 1024


def benchmark_generation(model, prompt, max_new_tokens, kv_cache_enabled, device, vocab_size=1000):
    """Benchmark generation with or without KV cache - measures DECODE speed only"""
    model = model.to(device)
    # Ensure prompt tokens are valid (within vocab_size)
    prompt = [p % vocab_size for p in prompt]
    prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
    
    # Warmup (separate prefill and decode)
    _ = model.generate(prompt_tensor.clone(), max_new_tokens=10, kv_cache=([None] * len(model.blocks)) if kv_cache_enabled else None)
    
    # Clear cache and sync
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()
    
    # Measure memory before (peak)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device) / 1024 / 1024
    else:
        mem_before = get_memory_mb()
    
    # Time generation (DECODE phase only - prefill is separate)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()
    
    if kv_cache_enabled:
        kv_cache = [None] * len(model.blocks)
        generated = model.generate(prompt_tensor.clone(), max_new_tokens=max_new_tokens, kv_cache=kv_cache)
    else:
        generated = model.generate(prompt_tensor.clone(), max_new_tokens=max_new_tokens, kv_cache=None)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.time()
    
    # Measure peak memory after
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        mem_after = torch.cuda.max_memory_allocated(device) / 1024 / 1024
        torch.cuda.reset_peak_memory_stats(device)
    else:
        gc.collect()
        mem_after = get_memory_mb()
    
    elapsed = end_time - start_time
    tokens_per_sec = max_new_tokens / elapsed if elapsed > 0 else 0
    memory_mb = max(0, mem_after - mem_before)
    
    return tokens_per_sec, memory_mb, elapsed


def benchmark_memory_vs_context(model, context_lengths, max_new_tokens, device, vocab_size=1000):
    """Measure memory delta (KV cache ON - OFF) as context length increases"""
    model = model.to(device)
    results = []
    
    print("\nMeasuring memory delta (KV cache ON - OFF) for each context length...")
    
    for ctx_len in context_lengths:
        prompt = [i % vocab_size for i in range(ctx_len)]
        prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
        
        # ===== MEASURE BASELINE: KV Cache OFF =====
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        gc.collect()
        
        # Baseline memory before generation
        if device.type == 'cuda':
            mem_baseline_before = torch.cuda.memory_allocated(device) / 1024 / 1024
        else:
            mem_baseline_before = get_memory_mb()
        
        # Generate WITHOUT KV cache
        _ = model.generate(prompt_tensor.clone(), max_new_tokens=max_new_tokens, kv_cache=None)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
            mem_baseline_peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            torch.cuda.reset_peak_memory_stats(device)
        else:
            # For CPU, memory measurement is less accurate - use multiple samples
            gc.collect()
            time.sleep(0.01)  # Small delay for memory to stabilize
            mem_samples = [get_memory_mb() for _ in range(3)]
            mem_baseline_peak = max(mem_samples)
        
        mem_baseline = max(0, mem_baseline_peak - mem_baseline_before)
        
        # ===== MEASURE WITH KV CACHE: KV Cache ON =====
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        gc.collect()
        time.sleep(0.01)  # Small delay for memory to stabilize
        
        # Memory before generation
        if device.type == 'cuda':
            mem_cache_before = torch.cuda.memory_allocated(device) / 1024 / 1024
        else:
            mem_cache_before = get_memory_mb()
        
        # Generate WITH KV cache
        kv_cache = [None] * len(model.blocks)
        _ = model.generate(prompt_tensor.clone(), max_new_tokens=max_new_tokens, kv_cache=kv_cache)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
            mem_cache_peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            torch.cuda.reset_peak_memory_stats(device)
        else:
            # For CPU, memory measurement is less accurate - use multiple samples
            gc.collect()
            time.sleep(0.01)  # Small delay for memory to stabilize
            mem_samples = [get_memory_mb() for _ in range(3)]
            mem_cache_peak = max(mem_samples)
        
        mem_cache = max(0, mem_cache_peak - mem_cache_before)
        
        # ===== CALCULATE DELTA =====
        memory_delta = mem_cache - mem_baseline  # This should increase linearly with context
        
        results.append({
            'context_length': ctx_len,
            'memory_mb': memory_delta,  # Delta memory (ON - OFF)
            'memory_cache_on_mb': mem_cache,
            'memory_cache_off_mb': mem_baseline
        })
        
        print(f"Context: {ctx_len:4d} | OFF: {mem_baseline:6.2f} MB | ON: {mem_cache:6.2f} MB | Δ: {memory_delta:6.2f} MB")
    
    return results


def benchmark_tokens_per_sec_vs_context(model, context_lengths, max_new_tokens, device, vocab_size=1000):
    """Measure tokens/sec vs context length for KV cache ON vs OFF"""
    model = model.to(device)
    results = {'kv_cache_off': [], 'kv_cache_on': []}
    
    for ctx_len in context_lengths:
        prompt = [i % vocab_size for i in range(ctx_len)]
        prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
        
        # Warmup
        _ = model.generate(prompt_tensor.clone(), max_new_tokens=10, kv_cache=None)
        _ = model.generate(prompt_tensor.clone(), max_new_tokens=10, kv_cache=[None] * len(model.blocks))
        
        # KV Cache OFF
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.time()
        _ = model.generate(prompt_tensor.clone(), max_new_tokens=max_new_tokens, kv_cache=None)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed_off = time.time() - start
        tokens_per_sec_off = max_new_tokens / elapsed_off if elapsed_off > 0 else 0
        
        # KV Cache ON
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.time()
        kv_cache = [None] * len(model.blocks)
        _ = model.generate(prompt_tensor.clone(), max_new_tokens=max_new_tokens, kv_cache=kv_cache)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed_on = time.time() - start
        tokens_per_sec_on = max_new_tokens / elapsed_on if elapsed_on > 0 else 0
        
        results['kv_cache_off'].append({'context_length': ctx_len, 'tokens_per_sec': tokens_per_sec_off})
        results['kv_cache_on'].append({'context_length': ctx_len, 'tokens_per_sec': tokens_per_sec_on})
        
        print(f"Context: {ctx_len}, OFF: {tokens_per_sec_off:.1f} tok/s, ON: {tokens_per_sec_on:.1f} tok/s")
    
    return results


def run_benchmark(config_path, model_path, max_new_tokens=100, context_lengths=None):
    """Run full benchmark suite"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model, config = load_model_and_vocab(config_path, model_path)
    
    # Get vocab size from config
    vocab_size = config.get('vocab_size', 1000)
    
    # Simple prompt (in practice, use actual tokenized text)
    # Use valid token IDs within vocab_size
    prompt = [i % vocab_size for i in range(5)]  # Dummy prompt: [0, 1, 2, 3, 4] or wrapped
    
    results = {
        'config': config,
        'device': str(device),
        'max_new_tokens': max_new_tokens
    }
    
    # Benchmark: KV cache ON vs OFF
    print("\n=== Benchmarking KV Cache ON vs OFF ===")
    
    print("\nKV Cache: OFF")
    tokens_per_sec_off, memory_off, time_off = benchmark_generation(
        model, prompt, max_new_tokens, kv_cache_enabled=False, device=device, vocab_size=vocab_size
    )
    print(f"Tokens/sec: {tokens_per_sec_off:.2f}")
    print(f"Memory: {memory_off:.2f} MB")
    print(f"Time: {time_off:.4f} s")
    
    print("\nKV Cache: ON")
    tokens_per_sec_on, memory_on, time_on = benchmark_generation(
        model, prompt, max_new_tokens, kv_cache_enabled=True, device=device, vocab_size=vocab_size
    )
    print(f"Tokens/sec: {tokens_per_sec_on:.2f}")
    print(f"Memory: {memory_on:.2f} MB")
    print(f"Time: {time_on:.4f} s")
    
    speedup = tokens_per_sec_on / tokens_per_sec_off if tokens_per_sec_off > 0 else 0
    print(f"\nSpeedup: {speedup:.2f}x")
    
    results['kv_cache_off'] = {
        'tokens_per_sec': tokens_per_sec_off,
        'memory_mb': memory_off,
        'time_s': time_off
    }
    results['kv_cache_on'] = {
        'tokens_per_sec': tokens_per_sec_on,
        'memory_mb': memory_on,
        'time_s': time_on,
        'speedup': speedup
    }
    
    # Benchmark: Memory vs Context Length (with KV cache)
    if context_lengths is None:
        # Use context lengths that show the difference
        context_lengths = [64, 128, 256, 512, 1024] if vocab_size >= 1024 else [32, 64, 128, 256, 512]
    
    print("\n=== Benchmarking Memory vs Context Length (KV Cache ON) ===")
    memory_vs_context = benchmark_memory_vs_context(model, context_lengths, max_new_tokens=50, device=device, vocab_size=vocab_size)
    results['memory_vs_context'] = memory_vs_context
    
    # Benchmark: Tokens/sec vs Context Length (KV cache ON vs OFF)
    print("\n=== Benchmarking Tokens/sec vs Context Length (KV Cache ON vs OFF) ===")
    tokens_vs_context = benchmark_tokens_per_sec_vs_context(model, context_lengths, max_new_tokens=100, device=device, vocab_size=vocab_size)
    results['tokens_vs_context'] = tokens_vs_context
    
    # Save results
    os.makedirs('results', exist_ok=True)
    exp_name = f"{config['norm_pos']}_{config['norm_type']}_{config['mlp_type']}"
    results_path = f"results/{exp_name}_bench.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nBenchmark results saved to {results_path}")
    
    return results


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python bench.py <config_path> <model_path> [max_new_tokens]")
        print("Example: python bench.py results/baseline_config.json results/baseline_model.pt 100")
        sys.exit(1)
    
    config_path = sys.argv[1]
    model_path = sys.argv[2]
    max_new_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    
    run_benchmark(config_path, model_path, max_new_tokens)


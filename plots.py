"""
Generate comparison graphs for the transformer experiments
1. Train loss vs step (Pre-LN vs Post-LN)
2. Grad norm vs step (stability visualization) + clipping frequency
3. Tokens/sec (KV cache ON vs OFF)
3b. Tokens/sec vs Context Length (KV cache ON vs OFF) - THE KEY PROOF
4. Memory Delta vs Context Length (peak memory during decode)
"""
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from glob import glob


def load_results(exp_name):
    """Load training results for an experiment"""
    train_path = f"results/{exp_name}_train.json"
    bench_path = f"results/{exp_name}_bench.json"
    
    train_data = None
    bench_data = None
    
    if os.path.exists(train_path):
        with open(train_path, 'r') as f:
            train_data = json.load(f)
    
    if os.path.exists(bench_path):
        with open(bench_path, 'r') as f:
            bench_data = json.load(f)
    
    return train_data, bench_data


def plot_loss_comparison(experiments=['pre_rms_gelu', 'post_rms_gelu'], save_path='results/plot1_loss_comparison.png'):
    """Plot 1: Train + Validation loss vs step (Pre-LN vs Post-LN)"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for exp_name in experiments:
        train_data, _ = load_results(exp_name)
        if train_data is None:
            print(f"Warning: No data for {exp_name}")
            continue
        
        steps = train_data['steps']
        train_losses = train_data['train_losses']
        val_losses = train_data.get('val_losses', [])
        val_steps = train_data.get('val_steps', [])
        config = train_data['config']
        
        # Simple EMA smoothing for train loss
        alpha = 0.1
        smoothed_train = [train_losses[0]]
        for loss in train_losses[1:]:
            smoothed_train.append(alpha * loss + (1 - alpha) * smoothed_train[-1])
        
        # Label with consistent naming
        norm_pos = config['norm_pos'].title()
        label = f"{norm_pos}-LN"
        
        # Plot train loss (smoothed)
        ax1.plot(steps, smoothed_train, label=f'{label} (train, smoothed)', linewidth=2, alpha=0.8)
        ax1.plot(steps, train_losses, alpha=0.2, linewidth=0.5)  # Light background
        
        # Plot validation loss if available
        if val_losses and val_steps:
            ax2.plot(val_steps, val_losses, marker='o', label=f'{label} (val)', linewidth=2, markersize=4, alpha=0.8)
    
    ax1.set_xlabel('Training Step', fontsize=12)
    ax1.set_ylabel('Training Loss (EMA smoothed)', fontsize=12)
    ax1.set_title('Training Loss: Pre-LN vs Post-LN', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    if val_losses:
        ax2.set_xlabel('Training Step', fontsize=12)
        ax2.set_ylabel('Validation Loss', fontsize=12)
        ax2.set_title('Validation Loss: Pre-LN vs Post-LN', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'No validation data available', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=11)
        ax2.set_title('Validation Loss (not available)', fontsize=13)
    
    # Add metadata
    if experiments:
        train_data, _ = load_results(experiments[0])
        if train_data:
            config = train_data['config']
            metadata = (f"Model: {config['d_model']}d, {config['n_layers']}L, {config['n_heads']}H | "
                       f"LR: {config['learning_rate']:.0e} | Clip: {config.get('grad_clip', 1.0):.1f} | "
                       f"Batch: {config['batch_size']}")
            fig.suptitle(metadata, fontsize=9, style='italic', y=0.02)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_grad_norm(experiments=['pre_rms_gelu', 'post_rms_gelu'], save_path='results/plot2_grad_norm.png'):
    """Plot 2: Pre-clip grad norm (p50/p95) vs step + clipping frequency"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    colors = ['#3498db', '#e74c3c']
    
    for idx, exp_name in enumerate(experiments):
        train_data, _ = load_results(exp_name)
        if train_data is None:
            print(f"Warning: No data for {exp_name}")
            continue
        
        steps = train_data['steps']
        grad_norms = train_data['grad_norms']  # Pre-clip gradient norms
        
        # Handle old data format (no p50/p95) - calculate on the fly if missing
        p50_grad_norms = train_data.get('p50_grad_norms', None)
        p95_grad_norms = train_data.get('max_grad_norms', None)
        
        # If p50/p95 don't exist or are empty, calculate from grad_norms
        if p50_grad_norms is None or len(p50_grad_norms) == 0 or len(p50_grad_norms) != len(grad_norms):
            # Calculate windowed percentiles on the fly
            window_size = 100
            p50_grad_norms = []
            p95_grad_norms = []
            for i in range(len(grad_norms)):
                window_start = max(0, i - window_size + 1)
                window_grads = grad_norms[window_start:i+1]
                if len(window_grads) > 0:
                    p50_grad_norms.append(np.percentile(window_grads, 50))
                    p95_grad_norms.append(np.percentile(window_grads, 95))
                else:
                    p50_grad_norms.append(grad_norms[i])
                    p95_grad_norms.append(grad_norms[i])
        
        config = train_data['config']
        
        # Smooth with moving average
        window = 50
        if len(grad_norms) > window and len(p50_grad_norms) > 0:
            smoothed_p50 = np.convolve(p50_grad_norms, np.ones(window)/window, mode='valid')
            smoothed_p95 = np.convolve(p95_grad_norms, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:]
        else:
            smoothed_p50 = p50_grad_norms if len(p50_grad_norms) > 0 else grad_norms
            smoothed_p95 = p95_grad_norms if len(p95_grad_norms) > 0 else grad_norms
            smoothed_steps = steps
        
        # Consistent naming
        norm_pos = config['norm_pos'].title()
        label = f"{norm_pos}-LN"
        color = colors[idx % len(colors)]
        
        # Plot p50 with shaded band to p95
        ax1.plot(smoothed_steps, smoothed_p50, label=f'{label} (p50)', linewidth=2, alpha=0.9, color=color)
        ax1.fill_between(smoothed_steps, smoothed_p50, smoothed_p95, alpha=0.2, color=color, label=f'{label} (p50-p95 band)')
    
    ax1.set_ylabel('Pre-Clip Gradient Norm', fontsize=12)
    ax1.set_title('Gradient Norm Stability: Pre-LN vs Post-LN (Pre-clip norms)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Clipping percentage - proper bar chart
    clip_data = []
    bar_labels = []
    for exp_name in experiments:
        train_data, _ = load_results(exp_name)
        if train_data is None:
            continue
        
        # Calculate clip percentage from clip_counts if available
        clip_counts = train_data.get('clip_counts', [])
        if clip_counts:
            clip_percentage = (sum(clip_counts) / len(clip_counts) * 100) if clip_counts else 0
        else:
            clip_percentage = train_data.get('clip_percentage', 0)
        
        clip_data.append(clip_percentage)
        config = train_data['config']
        norm_pos = config['norm_pos'].title()
        bar_labels.append(f"{norm_pos}-LN")
    
    if clip_data:
        x_pos = np.arange(len(bar_labels))
        width = 0.6
        bars = ax2.bar(x_pos, clip_data, width, alpha=0.8, color=colors[:len(clip_data)])
        
        for bar, val in zip(bars, clip_data):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(bar_labels, fontsize=12)
        ax2.set_ylabel('% Steps Clipped', fontsize=12)
        ax2.set_xlabel('Architecture Variant', fontsize=12)
        
        # Interpretation note
        if len(clip_data) == 2:
            higher_clip = bar_labels[0] if clip_data[0] > clip_data[1] else bar_labels[1]
            ax2.set_title(f'Gradient Clipping Frequency (threshold: {train_data["config"].get("grad_clip", 1.0):.1f}) | {higher_clip} clips more often', 
                         fontsize=12, fontweight='bold')
        else:
            ax2.set_title('Gradient Clipping Frequency', fontsize=12)
        
        ax2.set_ylim(0, max(60, max(clip_data) * 1.2))
        ax2.grid(True, alpha=0.3, axis='y')
    else:
        ax2.text(0.5, 0.5, 'No clipping data available', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=11)
        ax2.set_title('Gradient Clipping Frequency', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_tokens_per_sec(experiments=['pre_rms_gelu'], save_path='results/plot3_tokens_per_sec.png'):
    """Plot 3: Tokens/sec (KV cache ON vs OFF) - simplified two-bar chart"""
    plt.figure(figsize=(8, 6))
    
    # Get data from first experiment with benchmark data
    bench_data = None
    for exp_name in experiments:
        _, bench_data = load_results(exp_name)
        if bench_data is not None:
            break
    
    if bench_data is None:
        print(f"Warning: No benchmark data found")
        plt.close()
        return
    
    off_speed = bench_data.get('kv_cache_off', {}).get('tokens_per_sec', 0)
    on_speed = bench_data.get('kv_cache_on', {}).get('tokens_per_sec', 0)
    
    if off_speed == 0 and on_speed == 0:
        print(f"Warning: No valid speed data")
        plt.close()
        return
    
    # Simple two-bar chart
    x_pos = np.arange(2)
    width = 0.6
    speeds = [off_speed, on_speed]
    labels = ['KV Cache\nOFF', 'KV Cache\nON']
    colors = ['#e74c3c', '#2ecc71']
    
    bars = plt.bar(x_pos, speeds, width, color=colors, alpha=0.8)
    
    # Add value labels
    for bar, speed in zip(bars, speeds):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{speed:.0f} tok/s', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Add speedup annotation
    if off_speed > 0:
        speedup = on_speed / off_speed
        if speedup > 1.01:
            plt.text(1, on_speed * 1.1, f'{speedup:.2f}x', ha='center', fontsize=12, 
                    fontweight='bold', color='green')
    
    plt.xticks(x_pos, labels, fontsize=12)
    plt.ylabel('Decode Tokens/Second', fontsize=12)
    plt.title('KV Cache Impact on Inference Speed', fontsize=14, fontweight='bold')
    
    # Add context info
    config = bench_data.get('config', {})
    context_note = f"Context: {config.get('block_size', '?')} tokens | Batch: 1"
    plt.figtext(0.5, 0.02, context_note, ha='center', fontsize=9, style='italic')
    
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def calculate_persistent_kv_cache_size(context_length, d_model, n_layers, n_heads, dtype_bytes=4):
    """Calculate theoretical persistent KV cache size in MB"""
    # KV cache stores: (K, V) for each layer
    # Each is: (batch, n_heads, seq_len, head_dim)
    # head_dim = d_model / n_heads
    head_dim = d_model // n_heads
    kv_size_per_token = 2 * n_layers * n_heads * head_dim * dtype_bytes  # 2 for K and V
    total_kv_size = context_length * kv_size_per_token / (1024 * 1024)  # Convert to MB
    return total_kv_size


def plot_memory_vs_context(experiments=['pre_rms_gelu'], save_path='results/plot4_memory_vs_context.png'):
    """Plot 4: Split into two - Persistent KV cache size + Peak memory during decode"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    has_data = False
    
    for exp_name in experiments:
        _, bench_data = load_results(exp_name)
        if bench_data is None:
            continue
        
        memory_data = bench_data.get('memory_vs_context', [])
        if not memory_data:
            continue
        
        config = bench_data.get('config', {})
        d_model = config.get('d_model', 128)
        n_layers = config.get('n_layers', 4)
        n_heads = config.get('n_heads', 4)
        
        context_lengths = [d['context_length'] for d in memory_data]
        memory_delta = [d['memory_mb'] for d in memory_data]
        memory_on = [d.get('memory_cache_on_mb', 0) for d in memory_data]
        memory_off = [d.get('memory_cache_off_mb', 0) for d in memory_data]
        
        # Filter valid data
        valid_indices = [i for i, m in enumerate(memory_delta) if not (np.isnan(m) or np.isinf(m))]
        if not valid_indices:
            continue
        
        ctx_valid = [context_lengths[i] for i in valid_indices]
        delta_valid = [memory_delta[i] for i in valid_indices]
        on_valid = [memory_on[i] for i in valid_indices] if memory_on else None
        off_valid = [memory_off[i] for i in valid_indices] if memory_off else None
        
        label = exp_name.replace('_', ' ').title()
        
        # Plot 1: Theoretical persistent KV cache size (should be linear and positive)
        kv_sizes = [calculate_persistent_kv_cache_size(ctx, d_model, n_layers, n_heads) for ctx in ctx_valid]
        ax1.plot(ctx_valid, kv_sizes, marker='o', linewidth=2.5, markersize=8, 
                label=f'{label} (theoretical)', alpha=0.8, color='#2ecc71')
        
        # Plot 2: Peak memory during decode (ON vs OFF)
        if on_valid and off_valid:
            ax2.plot(ctx_valid, off_valid, marker='o', linewidth=2, markersize=7, 
                    label=f'{label} - OFF (recompute)', alpha=0.8, color='#e74c3c', linestyle='--')
            ax2.plot(ctx_valid, on_valid, marker='s', linewidth=2, markersize=7, 
                    label=f'{label} - ON (cached)', alpha=0.8, color='#3498db')
        else:
            # Fallback: plot delta
            ax2.plot(ctx_valid, delta_valid, marker='o', linewidth=2, markersize=7, 
                    label=f'{label} (Δ = ON - OFF)', alpha=0.8, color='#9b59b6')
        
        has_data = True
    
    if not has_data:
        print(f"Warning: No data to plot for {save_path}")
        plt.close()
        return
    
    # Plot 1: Persistent KV cache size
    ax1.set_xlabel('Context Length (tokens)', fontsize=12)
    ax1.set_ylabel('Persistent KV Cache Size (MB)', fontsize=12)
    ax1.set_title('KV Cache: Persistent Memory (O(L) linear growth)', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)
    
    # Plot 2: Peak memory during decode
    ax2.set_xlabel('Context Length (tokens)', fontsize=12)
    ax2.set_ylabel('Peak Memory During Decode (MB)', fontsize=12)
    ax2.set_title('Peak Temporary Memory: Cache ON vs OFF', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    note_text = ('Left: Persistent KV cache size (theoretical, O(L)). Right: Peak temporary memory during decode step.'
                 'Negative Δ means cache reduces peak vs recompute.')
    fig.suptitle(note_text, fontsize=9, style='italic', y=0.02)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_tokens_vs_context(experiments=['pre_rms_gelu'], save_path='results/plot3b_tokens_vs_context.png'):
    """Plot 3b: Decode Tokens/sec vs Context Length (KV cache ON vs OFF) - THE KEY PROOF"""
    plt.figure(figsize=(12, 7))
    
    has_data = False
    for exp_name in experiments:
        _, bench_data = load_results(exp_name)
        if bench_data is None:
            continue
        
        tokens_data = bench_data.get('tokens_vs_context', {})
        if not tokens_data:
            continue
        
        off_data = tokens_data.get('kv_cache_off', [])
        on_data = tokens_data.get('kv_cache_on', [])
        
        if not off_data or not on_data:
            continue
        
        ctx_off = [d['context_length'] for d in off_data]
        tok_off = [d['tokens_per_sec'] for d in off_data]
        ctx_on = [d['context_length'] for d in on_data]
        tok_on = [d['tokens_per_sec'] for d in on_data]
        
        label = exp_name.replace('_', ' ').title()
        plt.plot(ctx_off, tok_off, marker='o', linewidth=2.5, markersize=10, 
                label=f'KV Cache OFF (recompute)', alpha=0.8, color='#e74c3c')
        plt.plot(ctx_on, tok_on, marker='s', linewidth=2.5, markersize=10, 
                label=f'KV Cache ON (cached)', alpha=0.8, color='#2ecc71')
        
        # Add speedup annotation at the end
        if len(ctx_off) > 0 and len(ctx_on) > 0:
            last_idx = len(ctx_off) - 1
            speedup = tok_on[last_idx] / tok_off[last_idx] if tok_off[last_idx] > 0 else 1.0
            if speedup > 1.05:  # Only annotate if significant
                plt.annotate(f'{speedup:.2f}x faster', 
                           xy=(ctx_on[last_idx], tok_on[last_idx]),
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                           fontsize=10, fontweight='bold')
        
        has_data = True
    
    if not has_data:
        print(f"Warning: No tokens vs context data for {save_path}")
        plt.close()
        return
    
    plt.xlabel('Context Length (tokens)', fontsize=13, fontweight='bold')
    plt.ylabel('Decode Tokens/Second', fontsize=13, fontweight='bold')
    plt.title('KV Cache Impact: Decode Speed vs Context Length', fontsize=15, fontweight='bold')
    plt.legend(fontsize=12, loc='best', framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Add note
    note_text = 'Cache ON avoids recomputing past tokens → speedup increases with context length'
    plt.figtext(0.5, 0.02, note_text, ha='center', fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_lr_sweep(experiments=['lr_1e4', 'lr_3e4', 'lr_1e3'], save_path='results/plot5_lr_sweep.png'):
    """Plot 5: Learning rate sweep comparison"""
    plt.figure(figsize=(12, 6))
    
    for exp_name in experiments:
        train_data, _ = load_results(exp_name)
        if train_data is None:
            continue
        
        steps = train_data['steps']
        losses = train_data['train_losses']
        val_losses = train_data.get('val_losses', [])
        val_steps = train_data.get('val_steps', [])
        config = train_data['config']
        
        lr = config['learning_rate']
        label = f"LR = {lr:.0e}"
        
        # EMA smoothing
        alpha = 0.1
        smoothed = [losses[0]]
        for loss in losses[1:]:
            smoothed.append(alpha * loss + (1 - alpha) * smoothed[-1])
        
        plt.plot(steps, smoothed, label=label, linewidth=2, alpha=0.8)
        
        if val_losses and val_steps:
            plt.plot(val_steps, val_losses, marker='o', markersize=3, alpha=0.6, linestyle='--')
    
    plt.xlabel('Training Step', fontsize=12)
    plt.ylabel('Training Loss (EMA smoothed)', fontsize=12)
    plt.title('Learning Rate Sweep: Impact on Convergence', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_clip_ablation(experiments=['clip_0.5', 'clip_1.0', 'clip_2.0'], save_path='results/plot6_clip_ablation.png'):
    """Plot 6: Clipping threshold ablation"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    clip_data = []
    loss_data = []
    labels = []
    
    for exp_name in experiments:
        train_data, _ = load_results(exp_name)
        if train_data is None:
            continue
        
        config = train_data['config']
        clip_threshold = config.get('grad_clip', 1.0)
        
        # Calculate clip percentage
        clip_counts = train_data.get('clip_counts', [])
        if clip_counts:
            clip_percentage = (sum(clip_counts) / len(clip_counts) * 100) if clip_counts else 0
        else:
            clip_percentage = train_data.get('clip_percentage', 0)
        
        # Final loss
        final_loss = train_data['train_losses'][-1] if train_data['train_losses'] else None
        
        clip_data.append(clip_percentage)
        loss_data.append(final_loss)
        labels.append(f"Clip={clip_threshold:.1f}")
    
    if clip_data:
        # Plot 1: Clipping frequency
        bars1 = ax1.bar(range(len(labels)), clip_data, alpha=0.7, color=['#e74c3c', '#f39c12', '#2ecc71'][:len(labels)])
        for bar, val in zip(bars1, clip_data):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax1.set_xticks(range(len(labels)))
        ax1.set_xticklabels(labels, fontsize=11)
        ax1.set_ylabel('% Steps Clipped', fontsize=12)
        ax1.set_title('Gradient Clipping Frequency vs Threshold', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.set_ylim(0, max(clip_data) * 1.2 if max(clip_data) > 0 else 10)
        
        # Plot 2: Final loss
        if loss_data and all(l is not None for l in loss_data):
            bars2 = ax2.bar(range(len(labels)), loss_data, alpha=0.7, color=['#e74c3c', '#f39c12', '#2ecc71'][:len(labels)])
            for bar, val in zip(bars2, loss_data):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
            ax2.set_xticks(range(len(labels)))
            ax2.set_xticklabels(labels, fontsize=11)
            ax2.set_ylabel('Final Training Loss', fontsize=12)
            ax2.set_title('Final Loss vs Clipping Threshold', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_norm_comparison(experiments=['rmsnorm', 'layernorm_comp'], save_path='results/plot7_norm_comparison.png'):
    """Plot 7: RMSNorm vs LayerNorm comparison"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for exp_name in experiments:
        train_data, _ = load_results(exp_name)
        if train_data is None:
            continue
        
        steps = train_data['steps']
        losses = train_data['train_losses']
        grad_norms = train_data['grad_norms']
        config = train_data['config']
        
        norm_type = config['norm_type'].title()
        label = f"{norm_type}"
        
        # EMA smoothing for loss
        alpha = 0.1
        smoothed_loss = [losses[0]]
        for loss in losses[1:]:
            smoothed_loss.append(alpha * loss + (1 - alpha) * smoothed_loss[-1])
        
        # Plot 1: Loss
        ax1.plot(steps, smoothed_loss, label=label, linewidth=2, alpha=0.8)
        
        # Plot 2: Gradient norm (smoothed)
        window = 50
        if len(grad_norms) > window:
            smoothed_grad = np.convolve(grad_norms, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:]
        else:
            smoothed_grad = grad_norms
            smoothed_steps = steps
        
        ax2.plot(smoothed_steps, smoothed_grad, label=label, linewidth=2, alpha=0.8)
    
    ax1.set_xlabel('Training Step', fontsize=12)
    ax1.set_ylabel('Training Loss (EMA smoothed)', fontsize=12)
    ax1.set_title('RMSNorm vs LayerNorm: Training Loss', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Training Step', fontsize=12)
    ax2.set_ylabel('Gradient Norm (smoothed)', fontsize=12)
    ax2.set_title('RMSNorm vs LayerNorm: Gradient Stability', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_deep_model(experiments=['deep_pre_ln', 'deep_post_ln'], save_path='results/plot8_deep_model.png'):
    """Plot 8: Deep model comparison (Pre-LN vs Post-LN with 10 layers)"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for exp_name in experiments:
        train_data, _ = load_results(exp_name)
        if train_data is None:
            continue
        
        steps = train_data['steps']
        losses = train_data['train_losses']
        grad_norms = train_data['grad_norms']
        config = train_data['config']
        
        norm_pos = config['norm_pos'].title()
        label = f"{norm_pos}-LN (10 layers)"
        
        # EMA smoothing
        alpha = 0.1
        smoothed_loss = [losses[0]]
        for loss in losses[1:]:
            smoothed_loss.append(alpha * loss + (1 - alpha) * smoothed_loss[-1])
        
        # Plot 1: Loss
        ax1.plot(steps, smoothed_loss, label=label, linewidth=2, alpha=0.8)
        
        # Plot 2: Gradient norm
        window = 50
        if len(grad_norms) > window:
            smoothed_grad = np.convolve(grad_norms, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:]
        else:
            smoothed_grad = grad_norms
            smoothed_steps = steps
        
        ax2.plot(smoothed_steps, smoothed_grad, label=label, linewidth=2, alpha=0.8)
    
    ax1.set_xlabel('Training Step', fontsize=12)
    ax1.set_ylabel('Training Loss (EMA smoothed)', fontsize=12)
    ax1.set_title('Deep Model (10 layers): Pre-LN vs Post-LN Loss', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Training Step', fontsize=12)
    ax2.set_ylabel('Gradient Norm (smoothed)', fontsize=12)
    ax2.set_title('Deep Model (10 layers): Gradient Stability', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def generate_all_plots():
    """Generate all plots including new experiments"""
    print("Generating all plots...")
    
    # Find available experiments
    train_files = glob("results/*_train.json")
    experiments = [f.replace("results/", "").replace("_train.json", "") for f in train_files]
    
    if not experiments:
        print("No experiment results found. Run training first.")
        return
    
    print(f"Found experiments: {experiments}")
    
    # Plot 1: Loss comparison (Pre-LN vs Post-LN)
    pre_ln_exp = [e for e in experiments if e.startswith('pre_') and not e.startswith('pre_rms_swiglu') and not e.startswith('pre_layer')]
    post_ln_exp = [e for e in experiments if e.startswith('post_')]
    if pre_ln_exp and post_ln_exp:
        plot_loss_comparison(experiments=[pre_ln_exp[0], post_ln_exp[0]])
    else:
        print("Warning: Need both pre-LN and post-LN experiments for loss comparison")
    
    # Plot 2: Grad norm
    if pre_ln_exp and post_ln_exp:
        plot_grad_norm(experiments=[pre_ln_exp[0], post_ln_exp[0]])
    
    # Plot 3: Tokens/sec (use experiments with benchmark data)
    bench_experiments = [e for e in experiments if os.path.exists(f"results/{e}_bench.json")]
    if bench_experiments:
        plot_tokens_per_sec(experiments=bench_experiments)
    else:
        print("Warning: No benchmark data found for plot3")
    
    # Plot 3b: Tokens/sec vs Context Length (KV cache ON vs OFF)
    bench_experiments = [e for e in experiments if os.path.exists(f"results/{e}_bench.json")]
    if bench_experiments:
        plot_tokens_vs_context(experiments=bench_experiments)
    else:
        print("Warning: No tokens vs context data found for plot3b")
    
    # Plot 4: Memory vs context
    bench_experiments = [e for e in experiments if os.path.exists(f"results/{e}_bench.json")]
    if bench_experiments:
        plot_memory_vs_context(experiments=bench_experiments)
    else:
        print("Warning: No benchmark data found for plot4")
    
    # Plot 5: LR sweep
    lr_exps = [e for e in experiments if e.startswith('lr_')]
    if len(lr_exps) >= 2:
        plot_lr_sweep(experiments=lr_exps[:3])
    else:
        print("Warning: Need at least 2 LR experiments for plot5")
    
    # Plot 6: Clipping ablation
    clip_exps = [e for e in experiments if e.startswith('clip_')]
    if len(clip_exps) >= 2:
        plot_clip_ablation(experiments=clip_exps[:3])
    else:
        print("Warning: Need at least 2 clip experiments for plot6")
    
    # Plot 7: RMSNorm vs LayerNorm
    norm_exps = [e for e in experiments if e in ['rmsnorm', 'layernorm_comp']]
    if len(norm_exps) == 2:
        plot_norm_comparison(experiments=norm_exps)
    else:
        print("Warning: Need both rmsnorm and layernorm_comp for plot7")
    
    # Plot 8: Deep model
    deep_exps = [e for e in experiments if e.startswith('deep_')]
    if len(deep_exps) >= 2:
        plot_deep_model(experiments=deep_exps[:2])
    else:
        print("Warning: Need both deep_pre_ln and deep_post_ln for plot8")
    
    print("\nAll plots generated!")


if __name__ == '__main__':
    generate_all_plots()

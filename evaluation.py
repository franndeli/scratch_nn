import numpy as np
import time
import matplotlib.pyplot as plt
import itertools
from neural_network import NeuralNetwork

def evaluate_performance(topology=[8, 3, 8]):    
    print("="*80)
    print("PERFORMANCE EVALUATION")
    print("="*80)
    
    # Parameters
    epoch_values = [3000, 5000, 7000, 10000] #, 3000, 5000, 7000]
    learning_rates = [0.03, 0.05, 0.07, 0.1]
    weight_scales = [0.2, 0.5, 0.7, 1] #, 0.1, 0.5]
    
    combinations = list(itertools.product(epoch_values, learning_rates, weight_scales))
    total = len(combinations)
    
    print(f"\nTesting {total} combinations of Epochs × LR × Weight Scale")
    print("-"*80)
    
    results = []
    losses_by_lr = {lr: [] for lr in learning_rates}  # store all loss histories per learning rate
    
    for idx, (epochs, lr, scale) in enumerate(combinations, 1):
        print(f"[{idx}/{total}] Epochs={epochs}, LR={lr}, Scale={scale}...", end=" ")
        
        nn = NeuralNetwork(topology, epochs=epochs, learning_rate=lr, weight_scale=scale)
        
        start_time = time.time()
        mse_history = nn.train_with_history()
        elapsed = time.time() - start_time
        
        losses_by_lr[lr].append((epochs, scale, mse_history))
        
        # Accuracy test
        matrix = np.eye(8)
        correct = 0

        for _ in range(1000):
            idx = np.random.randint(8)
            correct += np.argmax(nn.forward(matrix[idx])) == idx

        accuracy = correct / 1000
        
        result = {
            'epochs': epochs,
            'lr': lr,
            'weight_scale': scale,
            'accuracy': accuracy,
            'final_mse': mse_history[-1],
            'time': elapsed,
            'mse_history': mse_history
        }
        results.append(result)
        
        status = "✅" if accuracy == 1.0 else "❌"
        print(f"{status} Acc={accuracy*100:.0f}% MSE={result['final_mse']:.4f}")
    
    # Heatmap
    print("\n\nGenerating visualizations...")
    print("-"*80)
    
    fig1 = plt.figure(figsize=(14, 10))
    for idx, lr in enumerate(learning_rates):
        ax = plt.subplot(2, 2, idx + 1)
        accuracy_matrix = np.zeros((len(epoch_values), len(weight_scales)))
        for i, epochs in enumerate(epoch_values):
            for j, scale in enumerate(weight_scales):
                match = [r for r in results if r['epochs']==epochs and r['lr']==lr and r['weight_scale']==scale]
                if match:
                    accuracy_matrix[i, j] = match[0]['accuracy'] * 100
        im = ax.imshow(accuracy_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
        ax.set_xticks(range(len(weight_scales)))
        ax.set_xticklabels([f'{ws}' for ws in weight_scales], fontsize=9)
        ax.set_yticks(range(len(epoch_values)))
        ax.set_yticklabels([f'{e}' for e in epoch_values], fontsize=9)
        ax.set_xlabel('Weight Scale', fontsize=10)
        ax.set_ylabel('Epochs', fontsize=10)
        ax.set_title(f'Accuracy % (LR={lr})', fontsize=11, fontweight='bold')
        for i in range(len(epoch_values)):
            for j in range(len(weight_scales)):
                ax.text(j, i, f'{accuracy_matrix[i, j]:.0f}', ha="center", va="center", color="black", fontsize=7)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig('heatmaps_by_lr.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Loss Curve
    print("\nPlotting combined loss curves by learning rate...")
    plt.figure(figsize=(10, 6))
    
    for lr, runs in losses_by_lr.items():
        for (epochs, scale, losses) in runs:
            plt.plot(losses, alpha=0.5, label=f'LR={lr}, S={scale}, Ep={epochs}')
    
    plt.title('Loss Curves (All Evaluations)')
    plt.xlabel('Epochs')
    plt.ylabel('Average MSE Loss')
    plt.legend(fontsize=8, ncol=2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('loss_curves_all.png', dpi=300, bbox_inches='tight')
    
    return results

if __name__ == "__main__":
    results = evaluate_performance()

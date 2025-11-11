"""
Comparison: SGLD vs SGD

This example compares traditional SGD with SGLD, demonstrating:
1. Point estimate (SGD) vs distribution (SGLD)
2. No uncertainty (SGD) vs uncertainty quantification (SGLD)
3. Overconfidence (SGD) vs honest uncertainty (SGLD)
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pytorch_simple import SGLD, SimpleNN, generate_synthetic_data


def train_with_sgd(model, X_train, y_train, n_iterations=10000):
    """Train model with standard SGD"""
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    losses = []
    
    print("Training with SGD...")
    for i in range(n_iterations):
        # Forward pass
        predictions = model(X_train)
        loss = criterion(predictions, y_train)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if i % 1000 == 0:
            print(f"Iteration {i}/{n_iterations}, Loss: {loss.item():.4f}")
    
    return losses


def train_with_sgld_wrapper(model, X_train, y_train, n_iterations=10000, burn_in=7000):
    """Train model with SGLD (wrapper around previous function)"""
    optimizer = SGLD(model.parameters(), lr=1e-3, prior_precision=1e-4)
    criterion = nn.MSELoss()
    
    samples = []
    losses = []
    
    print("Training with SGLD...")
    for i in range(n_iterations):
        predictions = model(X_train)
        loss = criterion(predictions, y_train)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if i >= burn_in:
            state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            samples.append(state_dict)
        
        if i % 1000 == 0:
            print(f"Iteration {i}/{n_iterations}, Loss: {loss.item():.4f}")
    
    return samples, losses


def predict_sgd(model, X_test):
    """Make predictions with SGD (single model)"""
    model.eval()
    with torch.no_grad():
        pred = model(X_test).cpu().numpy()
    return pred


def predict_sgld(model, samples, X_test):
    """Make predictions with SGLD (ensemble)"""
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for state_dict in samples:
            model.load_state_dict(state_dict)
            pred = model(X_test)
            predictions.append(pred.cpu().numpy())
    
    predictions = np.array(predictions)
    mean_pred = predictions.mean(axis=0)
    std_pred = predictions.std(axis=0)
    
    return mean_pred, std_pred


def compare_methods():
    """Compare SGD and SGLD side by side"""
    
    print("=" * 70)
    print("COMPARISON: SGD vs SGLD")
    print("=" * 70)
    
    # Generate data
    print("\nGenerating data...")
    X_train, y_train = generate_synthetic_data(n_samples=500)
    X_test = torch.linspace(-1, 2*np.pi + 1, 200).unsqueeze(1)
    
    # Train with SGD
    print("\n" + "-" * 70)
    print("Training with SGD (Standard Approach)")
    print("-" * 70)
    model_sgd = SimpleNN()
    losses_sgd = train_with_sgd(model_sgd, X_train, y_train)
    pred_sgd = predict_sgd(model_sgd, X_test)
    
    # Train with SGLD
    print("\n" + "-" * 70)
    print("Training with SGLD (Bayesian Approach)")
    print("-" * 70)
    model_sgld = SimpleNN()
    samples_sgld, losses_sgld = train_with_sgld_wrapper(model_sgld, X_train, y_train)
    mean_pred_sgld, std_pred_sgld = predict_sgld(model_sgld, samples_sgld, X_test)
    
    # Visualize comparison
    print("\nCreating comparison visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: SGD Predictions (no uncertainty)
    ax = axes[0, 0]
    ax.scatter(X_train.numpy(), y_train.numpy(), alpha=0.3, s=10, label='Training data')
    ax.plot(X_test.numpy(), pred_sgd, 'b-', linewidth=2, label='SGD prediction')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('SGD: Point Estimate (No Uncertainty)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-2, 2)
    
    # Plot 2: SGLD Predictions (with uncertainty)
    ax = axes[0, 1]
    ax.scatter(X_train.numpy(), y_train.numpy(), alpha=0.3, s=10, label='Training data')
    ax.plot(X_test.numpy(), mean_pred_sgld, 'r-', linewidth=2, label='SGLD mean')
    ax.fill_between(
        X_test.numpy().flatten(),
        (mean_pred_sgld - 2*std_pred_sgld).flatten(),
        (mean_pred_sgld + 2*std_pred_sgld).flatten(),
        alpha=0.3,
        color='red',
        label='95% confidence'
    )
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('SGLD: Distribution with Uncertainty')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-2, 2)
    
    # Plot 3: Uncertainty visualization
    ax = axes[1, 0]
    ax.plot(X_test.numpy(), std_pred_sgld, 'g-', linewidth=2)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5, label='Training region')
    ax.axvline(2*np.pi, color='gray', linestyle='--', alpha=0.5)
    ax.fill_betweenx([0, std_pred_sgld.max()], 0, 2*np.pi, alpha=0.2, color='blue')
    ax.set_xlabel('x')
    ax.set_ylabel('Uncertainty (std)')
    ax.set_title('SGLD: Uncertainty Across Input Space')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.text(np.pi, std_pred_sgld.max() * 0.8, 'Low uncertainty\n(inside training)', 
            ha='center', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax.text(-0.5, std_pred_sgld.max() * 0.8, 'High\nuncertainty', 
            ha='center', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    # Plot 4: Training loss comparison
    ax = axes[1, 1]
    ax.plot(losses_sgd, label='SGD', alpha=0.7)
    ax.plot(losses_sgld, label='SGLD', alpha=0.7)
    ax.axvline(7000, color='r', linestyle='--', alpha=0.5, label='SGLD burn-in end')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('sgd_vs_sgld_comparison.png', dpi=150, bbox_inches='tight')
    print("Comparison saved to 'sgd_vs_sgld_comparison.png'")
    plt.show()
    
    # Quantitative comparison
    print("\n" + "=" * 70)
    print("QUANTITATIVE COMPARISON")
    print("=" * 70)
    
    # Inside training region
    X_inside = torch.tensor([[np.pi]])
    pred_sgd_inside = predict_sgd(model_sgd, X_inside)
    mean_sgld_inside, std_sgld_inside = predict_sgld(model_sgld, samples_sgld, X_inside)
    
    print(f"\nInside Training Region (x = π):")
    print(f"  SGD:  {pred_sgd_inside[0][0]:.3f} (no uncertainty)")
    print(f"  SGLD: {mean_sgld_inside[0][0]:.3f} ± {std_sgld_inside[0][0]:.3f}")
    print(f"  → Both confident (low uncertainty)")
    
    # Outside training region
    X_outside = torch.tensor([[10.0]])
    pred_sgd_outside = predict_sgd(model_sgd, X_outside)
    mean_sgld_outside, std_sgld_outside = predict_sgld(model_sgld, samples_sgld, X_outside)
    
    print(f"\nOutside Training Region (x = 10):")
    print(f"  SGD:  {pred_sgd_outside[0][0]:.3f} (no uncertainty)")
    print(f"  SGLD: {mean_sgld_outside[0][0]:.3f} ± {std_sgld_outside[0][0]:.3f}")
    print(f"  → SGLD shows HIGH uncertainty (honest about not knowing!)")
    print(f"  → SGD gives overconfident prediction")
    
    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
1. SGD provides POINT ESTIMATES without uncertainty
   - Can be overconfident outside training data
   - No way to know when predictions are unreliable
   
2. SGLD provides DISTRIBUTIONS with uncertainty quantification
   - Honest about uncertainty (high uncertainty outside training)
   - Enables risk-aware decision making
   - Useful for safety-critical applications
   
3. Computational cost:
   - SGD: Faster (single model)
   - SGLD: Slightly slower (collect samples), but similar per-iteration cost
   
4. Use SGLD when:
   - Uncertainty quantification is important
   - Safety-critical applications
   - Need confidence intervals
   - Want to know when model is uncertain
   
5. Use SGD when:
   - Only need best prediction
   - Computational budget is tight
   - Uncertainty is not important
    """)


def demonstrate_ensemble_diversity():
    """Show diversity of SGLD ensemble"""
    
    print("\n" + "=" * 70)
    print("DEMONSTRATING ENSEMBLE DIVERSITY")
    print("=" * 70)
    
    # Generate data
    X_train, y_train = generate_synthetic_data(n_samples=100)
    X_test = torch.linspace(0, 2*np.pi, 100).unsqueeze(1)
    
    # Train SGLD
    model = SimpleNN()
    samples, _ = train_with_sgld_wrapper(model, X_train, y_train, 
                                         n_iterations=5000, burn_in=3000)
    
    # Plot individual ensemble members
    plt.figure(figsize=(12, 6))
    plt.scatter(X_train.numpy(), y_train.numpy(), alpha=0.5, s=20, 
                color='black', label='Training data')
    
    # Plot first 20 ensemble members
    model.eval()
    with torch.no_grad():
        for i, state_dict in enumerate(samples[:20]):
            model.load_state_dict(state_dict)
            pred = model(X_test)
            plt.plot(X_test.numpy(), pred.numpy(), alpha=0.3, linewidth=1)
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('SGLD Ensemble: Individual Models (first 20 samples)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig('sgld_ensemble_diversity.png', dpi=150, bbox_inches='tight')
    print("Ensemble diversity plot saved to 'sgld_ensemble_diversity.png'")
    plt.show()
    
    print("\nNote how different ensemble members explore different solutions!")
    print("This diversity is what enables uncertainty quantification.")


if __name__ == "__main__":
    # Run comparison
    compare_methods()
    
    # Show ensemble diversity
    demonstrate_ensemble_diversity()
    
    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE!")
    print("=" * 70)


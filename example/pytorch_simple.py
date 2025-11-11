"""
Simple SGLD implementation in PyTorch

This example demonstrates basic SGLD training on a simple regression problem.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


class SGLD(torch.optim.Optimizer):
    """
    Stochastic Gradient Langevin Dynamics optimizer
    
    Args:
        params: Iterable of parameters to optimize
        lr: Learning rate (step size)
        prior_precision: Prior precision (lambda), acts as L2 regularization
    """
    
    def __init__(self, params, lr=1e-3, prior_precision=1e-4):
        defaults = dict(lr=lr, prior_precision=prior_precision)
        super(SGLD, self).__init__(params, defaults)
    
    def step(self):
        """Perform a single optimization step"""
        for group in self.param_groups:
            lr = group['lr']
            prior_precision = group['prior_precision']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # Get gradient
                grad = p.grad.data
                
                # Add prior gradient (L2 regularization)
                grad.add_(p.data, alpha=prior_precision)
                
                # Generate Gaussian noise
                noise_scale = np.sqrt(2 * lr)
                noise = torch.randn_like(p.data) * noise_scale
                
                # SGLD update: gradient descent + noise
                p.data.add_(grad, alpha=-lr)
                p.data.add_(noise)


def generate_synthetic_data(n_samples=500):
    """Generate synthetic regression data"""
    np.random.seed(42)
    torch.manual_seed(42)
    
    # True function: y = sin(x) + noise
    X = torch.linspace(0, 2*np.pi, n_samples).unsqueeze(1)
    y = torch.sin(X) + torch.randn_like(X) * 0.2
    
    return X, y


class SimpleNN(nn.Module):
    """Simple neural network for regression"""
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 1)
        )
    
    def forward(self, x):
        return self.net(x)


def train_with_sgld(model, X_train, y_train, n_iterations=10000, burn_in=7000):
    """
    Train model with SGLD
    
    Returns:
        samples: List of model states (post burn-in)
        losses: Training loss history
    """
    optimizer = SGLD(model.parameters(), lr=1e-3, prior_precision=1e-4)
    criterion = nn.MSELoss()
    
    samples = []
    losses = []
    
    print("Training with SGLD...")
    for i in range(n_iterations):
        # Forward pass
        predictions = model(X_train)
        loss = criterion(predictions, y_train)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # SGLD step
        optimizer.step()
        
        # Record loss
        losses.append(loss.item())
        
        # Collect samples after burn-in
        if i >= burn_in:
            # Save model state
            state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            samples.append(state_dict)
        
        # Print progress
        if i % 1000 == 0:
            print(f"Iteration {i}/{n_iterations}, Loss: {loss.item():.4f}")
    
    print(f"Training complete! Collected {len(samples)} samples")
    return samples, losses


def predict_with_uncertainty(model, samples, X_test):
    """
    Make predictions with uncertainty quantification
    
    Args:
        model: PyTorch model
        samples: List of model states from SGLD
        X_test: Test inputs
    
    Returns:
        mean_predictions: Mean prediction across ensemble
        std_predictions: Standard deviation (uncertainty)
    """
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for state_dict in samples:
            # Load parameters
            model.load_state_dict(state_dict)
            
            # Make prediction
            pred = model(X_test)
            predictions.append(pred.cpu().numpy())
    
    predictions = np.array(predictions)
    
    # Compute statistics
    mean_pred = predictions.mean(axis=0)
    std_pred = predictions.std(axis=0)
    
    return mean_pred, std_pred


def visualize_results(X_train, y_train, X_test, mean_pred, std_pred, losses):
    """Visualize predictions with uncertainty bands"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Predictions with uncertainty
    ax = axes[0]
    ax.scatter(X_train.numpy(), y_train.numpy(), alpha=0.3, label='Training data')
    ax.plot(X_test.numpy(), mean_pred, 'r-', linewidth=2, label='Mean prediction')
    ax.fill_between(
        X_test.numpy().flatten(),
        (mean_pred - 2*std_pred).flatten(),
        (mean_pred + 2*std_pred).flatten(),
        alpha=0.3,
        color='red',
        label='95% confidence interval'
    )
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('SGLD: Predictions with Uncertainty')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Training loss
    ax = axes[1]
    ax.plot(losses)
    ax.axvline(7000, color='r', linestyle='--', label='Burn-in end')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sgld_results.png', dpi=150)
    print("Results saved to 'sgld_results.png'")
    plt.show()


def main():
    """Main function demonstrating SGLD"""
    
    print("=" * 60)
    print("SGLD Simple Example: Bayesian Neural Network")
    print("=" * 60)
    
    # Generate data
    print("\n1. Generating synthetic data...")
    X_train, y_train = generate_synthetic_data(n_samples=500)
    print(f"   Generated {len(X_train)} training samples")
    
    # Create model
    print("\n2. Creating model...")
    model = SimpleNN()
    print(f"   Model has {sum(p.numel() for p in model.parameters())} parameters")
    
    # Train with SGLD
    print("\n3. Training with SGLD...")
    samples, losses = train_with_sgld(
        model, X_train, y_train,
        n_iterations=10000,
        burn_in=7000
    )
    
    # Make predictions
    print("\n4. Making predictions with uncertainty...")
    X_test = torch.linspace(-1, 2*np.pi + 1, 200).unsqueeze(1)
    mean_pred, std_pred = predict_with_uncertainty(model, samples, X_test)
    
    # Print some statistics
    print(f"\n5. Results:")
    print(f"   Average uncertainty: {std_pred.mean():.4f}")
    print(f"   Max uncertainty: {std_pred.max():.4f}")
    print(f"   Min uncertainty: {std_pred.min():.4f}")
    
    # Visualize
    print("\n6. Visualizing results...")
    visualize_results(X_train, y_train, X_test, mean_pred, std_pred, losses)
    
    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)
    
    # Demonstrate uncertainty in different regions
    print("\n7. Uncertainty analysis:")
    
    # Inside training region
    X_inside = torch.tensor([[np.pi]])
    mean_inside, std_inside = predict_with_uncertainty(model, samples, X_inside)
    print(f"   Inside training region (x={np.pi:.2f}):")
    print(f"     Prediction: {mean_inside[0][0]:.3f} ± {std_inside[0][0]:.3f}")
    
    # Outside training region
    X_outside = torch.tensor([[10.0]])
    mean_outside, std_outside = predict_with_uncertainty(model, samples, X_outside)
    print(f"   Outside training region (x=10.0):")
    print(f"     Prediction: {mean_outside[0][0]:.3f} ± {std_outside[0][0]:.3f}")
    print(f"     Note: Higher uncertainty outside training data!")


if __name__ == "__main__":
    main()


# Data augmentation for drifted activities with Gaussian sampling around activity prototypes

import torch

def distribution_aug(x, y, activities_to_augment, gamma: float = 0.3, eps: float = 1e-3, aug_ratio: float = 0.5):
    """
    Generate augmented samples using prototype jittering (Gaussian sampling around activity prototypes).
    
    Args:
        x: Input features [B, H] (tensor) - all features from training data
        y: Class labels [B] (integer tensor) - all labels from training data
        activities_to_augment: Set or list of activity IDs to augment
        gamma: Regularization parameter for covariance matrix (default: 0.3)
        eps: Small constant for numerical stability (default: 1e-3)
        aug_ratio: Ratio of augmented samples to real samples per activity (default: 0.5)
        
    Returns:
        aug_features: Augmented features [M, H] (tensor) or None
        aug_labels: Augmented labels [M] (integer tensor) or None
    """
    
    # Convert to list and ensure it's not empty
    activities = list(activities_to_augment)
    if not activities:
        return None, None
    
    # Ensure x and y are tensors on the correct device
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
    if not isinstance(y, torch.Tensor):
        y = torch.tensor(y, dtype=torch.long)
    
    device = x.device
    x = x.to(device)
    y = y.to(device)
    
    F_aug = []
    Y_aug = []
    
    # Group features by activity
    for act in activities:
        # Select all samples for this activity
        activity_mask = (y == act)
        if not activity_mask.any():
            continue
        
        feats = x[activity_mask]  # [n_samples, hidden_dim]
        real_count = len(feats)
        
        # Skip if no samples
        if real_count == 0:
            continue
        
        # Calculate number of augmented samples to generate
        # For very few samples, generate more augmented samples to compensate
        if real_count < 5:
            aug_count = max(3, int(2.0 * real_count))
        else:
            aug_count = max(1, int(aug_ratio * real_count))
        
        mu = feats.mean(0)
        if real_count == 1:
            # Single sample: use isotropic Gaussian with small variance
            std = 0.1 * torch.abs(mu).mean() + eps
            z = torch.randn(aug_count, feats.size(1), device=device) * std + mu
        elif real_count < 5:
            # Few samples (2-4): use diagonal covariance (isotropic per dimension)
            X = feats - mu
            var_per_dim = torch.var(X, dim=0, unbiased=False)
            var_per_dim = var_per_dim + eps
            std_per_dim = torch.sqrt(var_per_dim)
            z = torch.randn(aug_count, feats.size(1), device=device) * std_per_dim.unsqueeze(0) + mu
        else:
            # Enough samples (>=5): use full covariance matrix
            X = feats - mu
            cov = (X.t() @ X) / max(1, real_count - 1)
            
            cov_s = (1 - gamma) * cov + gamma * torch.diag(torch.diag(cov)) + eps * torch.eye(cov.size(0), device=device)
            try:
                L = torch.linalg.cholesky(cov_s)
            except RuntimeError:
                var_per_dim = torch.diag(cov_s)
                std_per_dim = torch.sqrt(var_per_dim + eps)
                z = torch.randn(aug_count, feats.size(1), device=device) * std_per_dim.unsqueeze(0) + mu
            else:
                # Sample from Gaussian: z ~ N(mu, cov_s)
                z = torch.randn(aug_count, feats.size(1), device=device) @ L.T + mu
        
        if z.dim() == 1:
            z = z.unsqueeze(0)
        
        y_aug = torch.full((aug_count,), int(act), dtype=torch.long, device=device)
        
        F_aug.append(z)
        Y_aug.append(y_aug)
    
    # Concatenate all augmented samples
    if not F_aug:
        return None, None
    
    aug_features = torch.cat(F_aug, dim=0)
    aug_labels = torch.cat(Y_aug, dim=0)
    
    return aug_features, aug_labels 
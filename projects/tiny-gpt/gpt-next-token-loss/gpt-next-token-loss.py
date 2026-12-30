import torch

def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    # Check shape to ensure target and logits match
    B,S,T = logits.shape
    logits = logits.reshape(-1,T)
    targets = targets.reshape(-1)
    # Note if you see targets and logits it could mean logits are off 
    mask = targets != -1
    logits = logits[mask]
    targets = targets[mask]
    # Sanity Check
    A,D = logits.shape
    # Apply cross entropy
    loss = torch.nn.functional.cross_entropy(logits,targets)
    # Or
    # counts = logits.exp()
    # sum = counts / counts.sum(dim=1,keepdims=True)
    # -sum[torch.arange(A),targets].log().mean
    # Improved 
    log_probs = logits - torch.logsumexp(
    logits, dim=1, keepdim=True)

    return -log_probs[
    torch.arange(A, device=logits.device),
    targets
].mean()
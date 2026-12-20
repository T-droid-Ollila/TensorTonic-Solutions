import torch

def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """
    # Compute 1st output
    first = x @ W1 + b1
    relu_one = torch.relu(first)
    # Compute 2nd output
    relu_two = (relu_one @ W2) + b2

    return relu_two  
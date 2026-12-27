import math
import torch
import numpy

def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights) where each position attends only to itself and earlier positions.
    """    
    # compute attention
    qk = q@k.transpose(-2,-1)
    # Generate token positions
    positions = torch.arange(k.shape[-2], device=q.device)
    # True wherever col > row (future tokens)
    row , col = torch.meshgrid(positions,positions, indexing="ij")# Why R ? Number of tokens
    mask = col > row
    qk = qk.masked_fill(mask,float('-inf'))
    weights = torch.softmax((qk/math.sqrt(k.shape[-1])),dim=-1)
    output = weights @ v
    
    return output,weights

import torch

def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    # layer rorm ; compute mean , var/std
    std = x.std(axis=-1,keepdims=True,correction=0)
    mean = x.mean(axis=-1,keepdims=True)
    return gamma * (x-mean) / torch.sqrt(std**2 + eps) + beta

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
       # dimensions for each head
    h = num_heads
    d = int(Q.shape[-1] / h)
    # change the size of projecions
    q = Q @ W_q
    k = K @ W_k
    v = V @ W_v
    # view allows us to add more elements in our tensor !
    # now without transpose , have some time to think , can't we just add h to shape[1] , without transpose
    q = q.view(q.shape[0], q.shape[1], h, d).transpose(1, 2)
    k = k.view(k.shape[0], k.shape[1], h, d).transpose(1, 2)
    v = v.view(v.shape[0], v.shape[1], h, d).transpose(1, 2)
    # apply MHA
    attention = torch.softmax(q @ k.transpose(-2,-1) / (d**0.5),dim=-1) @ v
    # transpose
    attention = attention.transpose(1,2)
    # apply projection
    attention = attention.reshape(attention.shape[0], attention.shape[1], h * d)
    attention = attention @ W_o
    return attention
    
def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """
    output = torch.relu((x@W1)+b1)
    return ((output@W2) + b2)
    
def encoder_block(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                  W_o: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                  W2: torch.Tensor, b2: torch.Tensor, gamma1: torch.Tensor,
                  beta1: torch.Tensor, gamma2: torch.Tensor, beta2: torch.Tensor,
                  num_heads: int) -> torch.Tensor:
    """
    Returns the post-normalized Transformer encoder states with the shape and dtype of x.
    """
    
    attention = multi_head_attention(x,x,x,W_q,W_k,W_v,W_o,num_heads)

    z = layer_norm(x+attention,gamma1,beta1)
    
    end = layer_norm(z+feed_forward(z,W1,b1,W2,b2),gamma2,beta2)
    
    return end
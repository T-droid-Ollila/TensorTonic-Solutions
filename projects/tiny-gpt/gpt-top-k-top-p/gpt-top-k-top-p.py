import torch
import numpy as np


def filter_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """
    Returns next-token probabilities after temperature, top-k and top-p, renormalized to sum to 1.
    
    """
    # we need to understand that tensors enable us to call function with dot , so instaed of torch.topk , we can use x.topk returns a pair(values,indices)

    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
                         
    # Store original shape and vocabulary size
    original_shape = logits.shape
            
    logit_temp =  logits / temperature

    if top_k != None and 0.0 < top_k <= logit_temp.size(-1):
        # torch.topk() returns a pair(values,indices) , we need values
        sort_logits, sort_indices = logit_temp.sort(dim=-1,descending=True,stable=True)
        # Based on top indices select probabilities , also based on the prob filter the indices to be more refined
        threshold = sort_logits.narrow(-1,top_k-1,1)
        mask = logit_temp < threshold
        logit_temp[mask] = float('-inf')
        # Normalize
        temp_probs = torch.softmax(logit_temp,dim=-1)
    else:
        temp_probs = torch.softmax(logit_temp ,dim=-1)
    # Top P nucleus
    if top_p != None and 0.0 < top_p < 1:
        # Make sense to use top because top ones remain
        top_probs, top_indices = temp_probs.sort(descending=True,stable=True)
    
        new_probs = torch.cumsum(top_probs,dim=-1)
        # 3cumsum minus the probability itself gives the probability ranked above each token.
        # Mask those that are beyond 
        # By this we preserve prob order and indices
        # False means we still need the token. True means we have already accumulated enough probability and can discard the token
        mask = (new_probs - top_probs) >= top_p
    
        top_probs[mask] = 0.0
    
        # Renormalization
        top_probs /= top_probs.sum(dim=-1,keepdim=True) # re-normalze
    
        # Restore vocabulary indices
        final_probs = torch.zeros_like(temp_probs)
        final_probs.scatter_(
            dim=-1,
            index=top_indices,
            src=top_probs
        )
        
        return final_probs
    else:
        return temp_probs
import math


def kv_cache_capacity(num_layers: int, num_kv_heads: int, head_dim: int, bytes_per_value: int,
                      memory_bytes: int, max_seq_len: int, block_size: int, request_lengths: list[int]) -> dict:
    """
    Returns the KV cache bytes per token and how many requests fit with reserved and with paged memory.
    """
    # bytes per value is the floting point , which dtermines how much mem is taking !
    
    # b / bytes represent mem / bytes for 1 token

    # memory bytes is memory allocated , but we need to ask , what determines it !
    
    bytes = 2 * num_layers * num_kv_heads * head_dim * bytes_per_value

    reserved_fit = min(memory_bytes // ( bytes * max_seq_len),len(request_lengths))

    # int numbers are available because of ceil
    mem_per_block = bytes * block_size
    
    # n_blocks = math.ceil(sum(request_lengths)/block_size
    
    # # Requests handled with paging 
    paged_fit = 0
    accumulation = 0
    for r in request_lengths:
        m = mem_per_block * math.ceil(r/block_size)
        accumulation += m
        if accumulation <= memory_bytes:
            paged_fit += 1
        else:
            break
            
    return {'bytes_per_token' : bytes,
           'reserved_fit' : reserved_fit,
           'paged_fit' : paged_fit}

    # Continous batching!
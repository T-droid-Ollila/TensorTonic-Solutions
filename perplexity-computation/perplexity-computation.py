import math

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity
    
    """
    # Write code here

    # requiremnts
    # -log2P / N
    # exponent

    # math for e , mean , log
    probs = [dist[token] for token , dist in zip(actual_tokens , prob_distributions)]
    H = - sum(math.log(p) for p in probs ) / len(actual_tokens)
    P = math.exp(H)

    return P
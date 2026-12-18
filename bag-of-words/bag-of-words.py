import numpy as np
from collections import Counter

def bag_of_words_vector(tokens: list, vocab: list) -> np.ndarray:
    """
    Returns a NumPy array with length len(vocab).
    """
    # Write code here

    counts = Counter(tokens)
    vector = [counts.get(word, 0) for word in vocab]
    return np.array(vector)
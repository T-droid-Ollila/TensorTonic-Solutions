def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    # create opy to avoid destroying original corpus
    copy = corpus.copy()
    # Tokenise
    t_tokens = [list(char.encode('utf-8')) for char in copy]
    # determine our v.s
    n_mereges = vocab_size - 256
    # Tracks raw byte list for every token ID so we can expand new tokens & break ties
    token_bytes = {i: [i] for i in range(256)}
    # Merge :returns L ,R ids seuence
    merge = []
    # Vocab , shows ids changes
    vocab = []
    # load seq
    # Place here to allow for corpus/pi o use 1 count sequence ratehr than overwride for many corpi
    for n in range(n_mereges):
        j = 256 + n
        count = {}
        for seq in t_tokens:
            for pair in zip(seq,seq[1:]):
                count[pair] = count.get(pair,0) + 1
        if not count:
            break
            # Frequency
        best_pair = max(count,key=lambda pair:(count[pair],token_bytes[pair[0]], token_bytes[pair[1]]))
        left , right = best_pair
        token_bytes[j] = token_bytes[left] + token_bytes[right]
        merge.append([left,right,j])
        vocab.append([j,token_bytes[j]])
            # loop in while with condition
        for seq in t_tokens:
            i=0
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i],seq[i+1]) == best_pair:
                    seq[i:i+2] = [j]
                    i += 1  # Advance by 1 because slice assignment shortened seq by 1
                else:
                    i +=1
    return {'vocab': vocab,
    'merges':merge}
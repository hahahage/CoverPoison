from collections import Counter


def filter_stopwords(tokens, stopwords):
    """
    Filter out stopwords from the token list.
    """
    return [token for token in tokens if token.lower() not in stopwords]


def get_frequent_words(queries, tokenizer, top_n=10):
    """
    Get the top N most frequent words from the tokenized data.
    """
    # Transform the queries to the tokenized format
    encoding = tokenizer(queries, add_special_tokens=False)
    token_ids_list = encoding['input_ids']
    tokenized_data = [tokenizer.convert_ids_to_tokens(ids) for ids in token_ids_list]
    flat_tokens = [token for sublist in tokenized_data for token in sublist]

    # 去掉sentencepiece的'▁'和'Ġ'前缀
    flat_tokens = [t.lstrip('▁') for t in flat_tokens if t.strip('▁') != '']
    flat_tokens = [t.lstrip('Ġ') for t in flat_tokens if t.strip('Ġ') != '']

    # Calculate the frequency of the original query in the shadow datasets
    token_frequency = Counter(flat_tokens)

    # Set the filter stopwords
    stopwords = {"the", "is", "and", "in", "to", "a", "of", "for", "on", "with", "by", "an", "it", "this", "s", "'",
                 "did"}  # Add more stopwords as needed
    filtered_tokens = filter_stopwords(token_frequency.keys(), stopwords)
    filtered_frequency = Counter({token: token_frequency[token] for token in filtered_tokens})

    top_words = [word for word, _ in filtered_frequency.most_common(top_n)]

    return top_words


def concat_frequent_words(frequent_words, sep=' '):
    """
    Concatenate the frequent words with the separator.
    """
    return sep.join(frequent_words)

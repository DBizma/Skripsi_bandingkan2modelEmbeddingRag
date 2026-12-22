def precision_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / k


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def hit_at_k(ranked, relevant, k):
    return int(bool(set(ranked[:k]) & set(relevant)))


def reciprocal_rank(ranked, relevant, depth=10):
    """RR pada kedalaman 10; 0 jika tidak ada chunk relevan sampai peringkat 10."""
    rel = set(relevant)
    for rank, d in enumerate(ranked[:depth], start=1):
        if d in rel:
            return 1.0 / rank
    return 0.0


def evaluate_query(ranked, relevant, ks=(1, 3, 5, 10)):
    out = {"RR": reciprocal_rank(ranked, relevant)}
    for k in ks:
        out[f"P@{k}"] = precision_at_k(ranked, relevant, k)
        out[f"R@{k}"] = recall_at_k(ranked, relevant, k)
        out[f"Hit@{k}"] = hit_at_k(ranked, relevant, k)
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values)

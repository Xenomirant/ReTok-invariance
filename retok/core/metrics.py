from __future__ import annotations

import re
from collections import Counter


_TOKEN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def normalized_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def token_f1(reference: str, prediction: str) -> float:
    reference_tokens = normalized_tokens(reference)
    prediction_tokens = normalized_tokens(prediction)
    if not reference_tokens and not prediction_tokens:
        return 1.0
    if not reference_tokens or not prediction_tokens:
        return 0.0
    overlap = sum(
        (Counter(reference_tokens) & Counter(prediction_tokens)).values()
    )
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2.0 * precision * recall / (precision + recall)


def rouge_l_f1(reference: str, prediction: str) -> float:
    reference_tokens = normalized_tokens(reference)
    prediction_tokens = normalized_tokens(prediction)
    if not reference_tokens and not prediction_tokens:
        return 1.0
    if not reference_tokens or not prediction_tokens:
        return 0.0
    previous = [0] * (len(prediction_tokens) + 1)
    for reference_token in reference_tokens:
        current = [0]
        for index, prediction_token in enumerate(prediction_tokens, start=1):
            if reference_token == prediction_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(prediction_tokens)
    recall = lcs / len(reference_tokens)
    return (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )


def best_reference_score(references: list[str], prediction: str, metric) -> float:
    return max(metric(reference, prediction) for reference in references)


from itertools import combinations

import numpy as np
import pandas as pd

from evaluate_plan import CONDITIONS
from prompt_banks import PROPERTIES


PAIRS = list(combinations(range(5), 2))


def expand(phrases, prop, task):
    finding = phrases[0]
    label = prop.replace("_", " ").capitalize()
    prefixes = [
        f"{label}:",
        f"{label} on imaging:",
        f"Image assessment of {label.lower()}:",
        f"On inspection of the image, {label.lower()}:",
        "A visible finding:",
        "On the image:",
        "Visible on the current image:",
        "A finding visible on the current image:",
    ]

    if task == "COVID":
        prefixes.extend([
            "Radiographic observation:",
            "Radiological characterization:",
            "Radiographic characterization on inspection:",
            "Finding on systematic review of this chest radiograph:",
            "Current radiographic observation:",
            "The radiographic finding on review:",
            "The observation on review of the radiograph:",
            "On review of this chest radiograph:",
        ])
    else:
        prefixes.extend([
            "Funduscopic observation:",
            "Ophthalmic photographic characterization:",
            "Funduscopic characterization on review:",
            "A description of the visible ocular finding on the current photograph:",
            "Observations on review of the retinal fundus photograph:",
            "Funduscopic characterization:",
            "Qualitative ophthalmic image observation:",
            "Finding on systematic review of this retinal photograph:",
            "On review of the fundus photograph:",
            "An observation from the fundus photograph:",
            "An observation from the current retinal photograph:",
        ])

    return list(dict.fromkeys([*phrases, *(f"{p} {finding}" for p in prefixes)]))


def high_choices(measurement):
    vectors, words, tokens = measurement
    similarities = vectors @ vectors.T
    indices = np.asarray(list(combinations(range(len(words)), 5)))
    a, b = np.asarray(PAIRS).T
    scores = similarities[indices[:, a], indices[:, b]].mean(
        axis=1, dtype=np.float64
    )
    valid = indices[(0.75 <= scores) & (scores <= 0.95)]

    options = {}
    for ids, word_count, max_tokens in zip(
        valid, words[valid].sum(axis=1), tokens[valid].max(axis=1)
    ):
        key = (int(word_count), int(max_tokens))
        options.setdefault(key, ids.tolist())

    return options


def choose_family(rows):
    highs = [high_choices(row) for row in rows]
    budgets = set.intersection(*(set(options) for options in highs))

    word_limit = sum(int(words.max()) for _, words, _ in rows)
    token_limit = max(int(tokens.max()) for _, _, tokens in rows)
    allowed = np.zeros((word_limit + 1, token_limit + 1), dtype=bool)
    for w, t in budgets:
        allowed[w, t] = True

    cross = {(i, j): rows[i][0] @ rows[j][0].T for i, j in PAIRS}
    tail = np.indices(tuple(len(row[1]) for row in rows[1:]), dtype=np.int32)
    tail = tail.reshape(4, -1)

    tail_words = sum(rows[i][1][tail[i - 1]] for i in range(1, 5))
    tail_tokens = np.maximum.reduce([
        rows[i][2][tail[i - 1]] for i in range(1, 5)
    ])
    tail_scores = sum(
        cross[i, j][tail[i - 1], tail[j - 1]].astype(np.float64)
        for i, j in PAIRS if i > 0
    )

    selected = None
    fallback = None
    best_distance = np.inf
    min_low = np.inf
    min_matched = np.inf

    for first in range(len(rows[0][1])):
        words = tail_words + rows[0][1][first]
        tokens = np.maximum(tail_tokens, rows[0][2][first])
        first_scores = sum(
            cross[0, j][first, tail[j - 1]].astype(np.float64)
            for j in range(1, 5)
        )
        score = (tail_scores + first_scores) / len(PAIRS)
        min_low = min(min_low, float(score.min()))

        matched = allowed[words, tokens]
        if matched.any():
            min_matched = min(min_matched, float(score[matched].min()))
            distance = np.maximum(0.35 - score, score - 0.50)
            distance[~matched] = np.inf
            nearest = int(distance.argmin())
            if distance[nearest] < best_distance:
                best_distance = float(distance[nearest])
                key = (int(words[nearest]), int(tokens[nearest]))
                fallback = (
                    [first, *tail[:, nearest].tolist()],
                    [options[key] for options in highs],
                )

        valid = np.flatnonzero(matched & (0.35 <= score) & (score <= 0.50))
        if selected is None and valid.size:
            hit = valid[0]
            key = (int(words[hit]), int(tokens[hit]))
            selected = (
                [first, *tail[:, hit].tolist()],
                [options[key] for options in highs],
            )

    if selected:
        status = "pass"
    elif any(not options for options in highs):
        status = "High outside agreement range"
    elif not budgets:
        status = "High lengths do not match"
    elif not np.isfinite(min_matched):
        status = "Low lengths do not match High"
    else:
        status = "Length-matched Low outside agreement range"

    return (
        selected or fallback,
        status,
        min_low,
        min_matched if np.isfinite(min_matched) else None,
    )


def audit_prompts(task, classes, bank, encode, frozen):
    report, selected, prototypes = [], {}, []

    for name in classes:
        if len(bank[name]) != 3:
            raise ValueError(f"Expected three text families for {name}.")
        selected[name] = []
        class_prototypes = []

        for block, family in enumerate(bank[name]):
            props = PROPERTIES[task][block]
            min_low = min_matched = None

            if frozen:
                if not isinstance(family, dict):
                    raise ValueError("Run the new audit before primary evaluation.")
                low, high = family["low"], family["high"]
                status = "frozen"
            else:
                if len(family) != 5:
                    raise ValueError(
                        f"Expected five properties for {name}, block {block + 1}."
                    )
                options = [
                    expand(phrases, prop, task)
                    for phrases, prop in zip(family, props)
                ]
                result, status, min_low, min_matched = choose_family([
                    encode(phrases) for phrases in options
                ])
                low_ids, high_ids = result or (
                    [0] * 5, [list(range(5)) for _ in props]
                )
                low = [phrases[i] for phrases, i in zip(options, low_ids)]
                high = [
                    [phrases[i] for i in ids]
                    for phrases, ids in zip(options, high_ids)
                ]

            sets = [low, *high]
            if len(sets) != 6 or any(len(set(group)) != 5 for group in sets):
                raise ValueError(
                    f"Expected six sets of five distinct descriptions for {name}."
                )

            selected[name].append({"low": low, "high": high})
            stats = [encode(group) for group in sets]
            lengths = [(int(w.sum()), int(t.max())) for _, w, t in stats]
            class_prototypes.append(np.stack([v.mean(0) for v, _, _ in stats]))

            for j, (vectors, _, _) in enumerate(stats):
                cosine = vectors @ vectors.T
                score = float(np.mean(
                    [cosine[i, k] for i, k in PAIRS], dtype=np.float64
                ))
                lo, hi = (0.35, 0.50) if j == 0 else (0.75, 0.95)
                report.append({
                    "dataset": task,
                    "class": name,
                    "block": block + 1,
                    "condition": CONDITIONS[j],
                    "property": "|".join(props) if j == 0 else props[j - 1],
                    "words": lengths[j][0],
                    "max_tokens": lengths[j][1],
                    "agreement": score,
                    "agreement_ok": lo <= score <= hi,
                    "lengths_match": len(set(lengths)) == 1,
                    "selection": status,
                    "lowest_candidate_low": min_low,
                    "lowest_length_matched_low": min_matched,
                })

        prototypes.append(class_prototypes)

    text = np.asarray(prototypes, dtype=np.float32).transpose(1, 2, 0, 3)
    return text, pd.DataFrame(report), selected

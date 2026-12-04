"""Evaluate text-only and few-shot classifiers using cached CPU features."""

import numpy as np
import pandas as pd

CONDITIONS = ("low", "high1", "high2", "high3", "high4", "high5")
KS = (1, 2, 4, 8, 16)
N_SEEDS = 20
N_BOOT = 2000


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm == 0).any() or not np.isfinite(norm).all():
        raise ValueError("Zero or non-finite embedding.")
    return x / norm


def repel(q):
    return q - unit(2 * q - q.mean(axis=-2, keepdims=True))


def predict(q, images):
    scores = unit(q).reshape(-1, q.shape[-1]) @ images.T
    return scores.reshape(*q.shape[:-1], len(images)).argmax(axis=-2)


def bootstrap_weights(y, blocks):
    rng = np.random.default_rng(42)
    image_w = np.zeros((N_BOOT, len(y)), dtype=np.float32)

    for c in range(4):
        idx = np.flatnonzero(y == c)
        n = len(idx)
        image_w[:, idx] = (
            rng.multinomial(n, np.full(n, 1 / n), N_BOOT) / (4 * n)
        )

    block_w = rng.multinomial(
        blocks, np.full(blocks, 1 / blocks), N_BOOT
    ) / blocks
    seed_w = rng.multinomial(
        N_SEEDS, np.full(N_SEEDS, 1 / N_SEEDS), N_BOOT
    ) / N_SEEDS
    return image_w, block_w, seed_w


def paired_aca(correct, weights):
    image_w, block_w, seed_w = weights
    diff = correct[:, 1:].astype(np.float32) - correct[:, :1]
    blocks, alternatives, seeds, images = diff.shape
    if seeds == 1:
        seed_w = np.ones((N_BOOT, 1))

    values = (image_w @ diff.reshape(-1, images).T).reshape(
        N_BOOT, blocks, alternatives, seeds
    )
    return 100 * np.einsum("rbjs,rb,rs->rj", values, block_w, seed_w)


def contrast_rows(meta, points, draws):
    columns = np.column_stack([draws, draws.mean(axis=1), draws.min(axis=1)])
    low, high = np.quantile(columns, [0.025, 0.975], axis=0)

    # Bonferroni simultaneous intervals across the five High alternatives.
    sim_low, sim_high = np.quantile(draws, [0.005, 0.995], axis=0)
    names = [*CONDITIONS[1:], "mean", "minimum"]
    values = [*points, points.mean(), points.min()]
    return [
        dict(
            meta,
            contrast=name,
            delta_aca_pp=value,
            ci95_low=low[i],
            ci95_high=high[i],
            simultaneous_low=sim_low[i] if i < 5 else np.nan,
            simultaneous_high=sim_high[i] if i < 5 else np.nan,
        )
        for i, (name, value) in enumerate(zip(names, values))
    ]


def evaluate(features, text_bank, classes, log_scale, folder):
    train_x, train_y, test_x, y = features
    test_x = unit(test_x)
    scale = float(np.exp(log_scale))

    pools = [np.flatnonzero(train_y == c) for c in range(4)]
    picks = []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        picks.append([rng.choice(pool, max(KS), replace=False) for pool in pools])

    support = np.asarray(picks)
    np.save(folder / "support_indices.npy", support)
    visual = {k: train_x[support[:, :, :k]].mean(axis=2) for k in KS}
    weights = bootstrap_weights(y, text_bank.shape[0])

    metrics, contrasts, changes = [], [], []
    for intervention in ["all_classes", *classes]:
        text = text_bank.copy()
        if intervention != "all_classes":
            other = np.arange(4) != classes.index(intervention)
            text[:, 1:, other, :] = text[:, :1, other, :]

        def record(pred, method, k, normalization):
            correct = pred == y
            per_image = correct.mean(axis=(0, 2))
            acc = 100 * per_image.mean(axis=1)
            recall = 100 * np.stack(
                [per_image[:, y == c].mean(axis=1) for c in range(4)], axis=1
            )
            aca = recall.mean(axis=1)
            meta = dict(
                intervention=intervention, method=method, k=k,
                normalization=normalization,
            )
            for j, condition in enumerate(CONDITIONS):
                metrics.append(dict(
                    meta, condition=condition, ACC=acc[j], ACA=aca[j],
                    **{f"recall_{c}": recall[j, i] for i, c in enumerate(classes)},
                ))

            points = aca[1:] - aca[0]
            draws = paired_aca(correct, weights)
            rows = contrast_rows(meta, points, draws)
            for j, row in enumerate(rows[:5], start=1):
                row["delta_acc_pp"] = acc[j] - acc[0]
                for i, c in enumerate(classes):
                    row[f"delta_recall_{c}_pp"] = recall[j, i] - recall[0, i]
            contrasts.extend(rows)
            return points, draws

        record(predict(text[:, :, None], test_x), "text_only", 0, "mean")

        for normalization in ("mean", "unit_mean"):
            t = text if normalization == "mean" else unit(text)
            gaps = {}
            for k in KS:
                original = predict(
                    repel(t[:, :, None] + (scale * k / 4) * visual[k]), test_x
                )
                fixed = predict(
                    repel(t[:, :, None] + (scale / 4) * visual[k]), test_x
                )
                if k == 1:
                    np.testing.assert_array_equal(original, fixed)

                gaps["original", k] = record(original, "original", k, normalization)
                gaps["fixed", k] = record(fixed, "fixed", k, normalization)

            meta = dict(intervention=intervention, normalization=normalization)
            reductions = {}
            for method in ("original", "fixed"):
                p1, d1 = gaps[method, 1]
                p16, d16 = gaps[method, 16]
                reductions[method] = p1 - p16, d1 - d16
                changes.extend(contrast_rows(
                    dict(meta, comparison=f"{method}: gap(K=1) - gap(K=16)"),
                    *reductions[method],
                ))

            po, do = reductions["original"]
            pf, df = reductions["fixed"]
            changes.extend(contrast_rows(
                dict(meta, comparison="original reduction - fixed reduction"),
                po - pf, do - df,
            ))

    return {
        "metrics": pd.DataFrame(metrics),
        "high_minus_low": pd.DataFrame(contrasts),
        "gap_changes": pd.DataFrame(changes),
    }

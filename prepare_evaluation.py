"""Audit both prompt banks and run the requested SS-Text evaluation."""

import argparse
import gc
import hashlib
import json
import os
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from evaluate_plan import CONDITIONS, evaluate
from prompt_banks import PROPERTIES, candidate_bank

TASKS = {
    "COVID": ("covid", "convirt", "tawsifurrahman/covid19-radiography-database"),
    "FIVES": ("FIVES", "flair", "nikitamanaenkov/fundus-image-dataset-for-vessel-segmentation"),
}
PAIRS = np.triu_indices(5, 1)


def load_model(task, vlm, setting, device):
    import gdown
    from modeling.vlms.configs import get_model_config
    from modeling.vlms.model import VLMModel

    args = SimpleNamespace(vlm_id=vlm)
    get_model_config(args)
    cfg = args.model_config
    path = Path(cfg["weights_path"])

    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        if task == "COVID":
            downloaded = gdown.download(
                id="1YUFjy_lNZTuUMqcLcaKFjBPOt7hnpCUs",
                output=str(partial),
            )
            if not downloaded:
                raise RuntimeError("ConVIRT weights could not be downloaded.")
        else:
            urlretrieve(
                "https://huggingface.co/davanstrien/flair/resolve/main/flair_resnet.pth",
                partial,
            )
        partial.replace(path)

    model = VLMModel(
        vision_type=cfg["architecture"],
        modality=setting["modality"],
        vlm_id=vlm,
        from_checkpoint=cfg["load_weights"],
        weights_path=str(path),
        vision_pretrained=cfg["init_imagenet"],
    )
    return model.to(device).float().eval().requires_grad_(False), cfg


def encode(model, phrases, device):
    import torch
    from torch.nn.functional import normalize

    tokenizer = model.text_model.tokenizer
    batch = tokenizer(phrases, padding=True, truncation=False, return_tensors="pt")
    tokens = batch["attention_mask"].sum(dim=1).numpy()

    if tokens.max() > tokenizer.model_max_length:
        raise ValueError("A candidate exceeds the tokenizer limit.")

    with torch.inference_mode():
        embeddings = model.text_model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        ).float()
        embeddings = normalize(embeddings, dim=-1).cpu().numpy()

    words = np.array([len(p.split()) for p in phrases])
    return embeddings, words, tokens


def agreement(vectors):
    return float((vectors @ vectors.T)[PAIRS].mean())


def select_family(rows):
    by_property = []
    for vectors, words, tokens in rows:
        similarity = vectors @ vectors.T
        options = {}
        for combo in combinations(range(len(words)), 5):
            idx = np.array(combo)
            score = similarity[idx[PAIRS[0]], idx[PAIRS[1]]].mean()
            if 0.75 <= score <= 0.95:
                length = (int(words[idx].sum()), int(tokens[idx].max()))
                for first in combo:
                    options.setdefault(length, {}).setdefault(first, combo)
        by_property.append(options)

    if any(not options for options in by_property):
        return None, "High outside agreement range"

    common = sorted(set.intersection(*(set(options) for options in by_property)))
    if not common:
        return None, "High lengths do not match"

    for word_count, max_tokens in common:
        choices = [options[word_count, max_tokens] for options in by_property]
        for anchors in product(*choices):
            if sum(row[1][i] for row, i in zip(rows, anchors)) != word_count:
                continue
            if max(row[2][i] for row, i in zip(rows, anchors)) != max_tokens:
                continue

            low = np.stack([row[0][i] for row, i in zip(rows, anchors)])
            if 0.35 <= agreement(low) <= 0.50:
                return [
                    [i, *(j for j in options[i] if i != j)]
                    for options, i in zip(choices, anchors)
                ], "pass"

    return None, "No Low with matching lengths and agreement"


def audit_prompts(model, task, classes, bank, device, frozen):
    report, selected, prototypes = [], {}, []

    for name in classes:
        if len(bank[name]) != 3:
            raise ValueError(f"Expected three families for {name}")

        selected[name] = []
        class_prototypes = []
        for block, phrases in enumerate(bank[name]):
            if len(phrases) != 5 or any(
                len(set(group)) != len(group) or len(group) < 5
                for group in phrases
            ):
                raise ValueError(
                    f"Expected five properties with distinct prompts for {name}"
                )
            if frozen and any(len(group) != 5 for group in phrases):
                raise ValueError("A frozen High set must contain exactly five prompts.")

            measured = [encode(model, group, device) for group in phrases]
            if frozen:
                indices, status = [list(range(5)) for _ in phrases], "frozen"
            else:
                indices, status = select_family(measured)
                if indices is None:
                    indices = [list(range(5)) for _ in phrases]

            selected[name].append([
                [group[i] for i in ids]
                for group, ids in zip(phrases, indices)
            ])

            high = [
                tuple(x[ids] for x in row)
                for row, ids in zip(measured, indices)
            ]
            low = tuple(np.stack([row[i][0] for row in high]) for i in range(3))
            sets = [low, *high]
            lengths = [(int(words.sum()), int(tokens.max())) for _, words, tokens in sets]
            properties = PROPERTIES[task][block]
            class_prototypes.append(np.stack([
                vectors.mean(axis=0) for vectors, _, _ in sets
            ]))

            for j, (vectors, _, _) in enumerate(sets):
                score = agreement(vectors)
                lo, hi = (0.35, 0.50) if j == 0 else (0.75, 0.95)
                report.append({
                    "dataset": task,
                    "class": name,
                    "block": block + 1,
                    "condition": CONDITIONS[j],
                    "property": "|".join(properties) if j == 0 else properties[j - 1],
                    "words": lengths[j][0],
                    "max_tokens": lengths[j][1],
                    "agreement": score,
                    "agreement_ok": lo <= score <= hi,
                    "lengths_match": len(set(lengths)) == 1,
                    "selection": status,
                })

        prototypes.append(class_prototypes)

    # Axes are block, Low/High condition, class, and embedding dimension.
    text = np.asarray(prototypes, dtype=np.float32).transpose(1, 2, 0, 3)
    return text, pd.DataFrame(report), selected


def load_splits(task, source, settings, classes, data_root, folder):
    splits = []
    for setting in settings:
        frame = pd.read_csv(setting["dataframe"])
        labels = frame[classes]
        keep = labels.sum(axis=1).eq(1)
        split = frame.loc[keep, ["Path"]].copy()
        split["label"] = labels.loc[keep].to_numpy().argmax(axis=1)
        splits.append(split)

    def relative(ref):
        path = Path(ref)
        return path.relative_to("13_FIVES") if task == "FIVES" else path

    if data_root:
        root = data_root / settings[0]["base_samples_path"]
        if task == "FIVES":
            root /= "13_FIVES"
    else:
        import kagglehub

        downloaded = Path(kagglehub.dataset_download(source))
        sample = relative(splits[0].iloc[0]["Path"])
        roots = sorted({
            path.parents[len(sample.parts) - 1]
            for path in downloaded.rglob(sample.name)
            if path.parts[-len(sample.parts):] == sample.parts
        })
        if len(roots) != 1:
            raise ValueError(f"Expected one dataset root containing {sample}; found {roots}")

        # The original image transforms identify the modality from the path.
        modality = "CXR" if task == "COVID" else "Ophthalmology"
        root = Path("downloaded_data") / modality / task
        root.parent.mkdir(parents=True, exist_ok=True)
        if not root.is_symlink():
            root.symlink_to(roots[0].resolve(), target_is_directory=True)

    def image_path(ref):
        ref = relative(ref)
        path = root / ref
        if not path.is_file() and task == "COVID" and ref.parts[0] == "ViralPneumonia":
            path = root / "Viral Pneumonia" / Path(*ref.parts[1:])
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path.absolute())

    def digest(path):
        with open(path, "rb") as image:
            return hashlib.file_digest(image, "sha256").hexdigest()

    for split in splits:
        split["image_path"] = split["Path"].map(image_path)
        split["sha256"] = split["image_path"].map(digest)

    train, test = splits
    test["excluded_train_duplicate"] = test["sha256"].isin(train["sha256"])
    retained = test.loc[~test["excluded_train_duplicate"]]

    train.to_csv(folder / "train_hashes.csv", index=False)
    test.to_csv(folder / "test_hashes.csv", index=False)
    counts = pd.DataFrame({
        "dataset": task,
        "class": classes,
        "train": np.bincount(train["label"], minlength=4),
        "test_before": np.bincount(test["label"], minlength=4),
        "test_after": np.bincount(retained["label"], minlength=4),
    })
    if (counts["train"] < 16).any() or (counts["test_after"] == 0).any():
        raise ValueError("Each class needs 16 training images and a retained test image.")

    return train, retained, counts


def extract_features(model, cfg, splits):
    from torchvision.transforms import Compose
    from data.dataloader import get_loader
    from data.transforms import LoadImage
    from modeling.utils import extract_vision_features

    transform = Compose([
        LoadImage(size=(cfg["size"], cfg["size"]), canvas=True, norm=cfg["norm"])
    ])
    arrays = []
    for split in splits:
        images = split[["image_path", "label"]].to_dict("records")
        # Some upstream image transforms use CUDA in the main process.
        loader = get_loader(images, transform, batch_size=64, num_workers=0)
        feats, labels = extract_vision_features(model.vision_model, loader)
        arrays.extend([feats.astype(np.float32), labels.astype(np.int64)])
    return arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", required=True, choices=("audit", "primary", "exploratory")
    )
    parser.add_argument("--out", type=Path, default=Path("evaluation_plan"))
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()

    import torch
    from data.configs import get_experiment_setting

    dest = args.out / args.mode
    device = "cuda" if torch.cuda.is_available() else "cpu"
    combined, completed = {}, []

    for task, (prefix, vlm, source) in TASKS.items():
        print(f"\n=== {task}: {args.mode} ===", flush=True)
        folder = dest / task.lower()
        folder.mkdir(parents=True, exist_ok=True)
        model = None

        try:
            settings = [
                get_experiment_setting(f"{prefix}_{split}")
                for split in ("train", "test")
            ]
            classes = settings[0]["targets"]
            if classes != settings[1]["targets"] or len(classes) != 4:
                raise ValueError("Expected four matching class labels in the two splits.")

            frozen = args.mode == "primary"
            if frozen:
                path = args.out / "audit" / task.lower() / "selected_prompts.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not payload["passed"]:
                    raise ValueError(
                        f"The last audit did not pass. See {path.parent / 'prompt_audit.csv'}"
                    )
                bank = payload["prompts"]
            else:
                bank = candidate_bank(task, classes)

            model, cfg = load_model(task, vlm, settings[0], device)
            text, audit, selected = audit_prompts(
                model, task, classes, bank, device, frozen
            )
            passed = bool(audit[["agreement_ok", "lengths_match"]].to_numpy().all())
            print(
                f"Agreement: {audit['agreement_ok'].sum()}/{len(audit)}; "
                f"lengths: {audit['lengths_match'].sum()}/{len(audit)}.",
                flush=True,
            )

            audit.to_csv(folder / "prompt_audit.csv", index=False)
            (folder / "selected_prompts.json").write_text(
                json.dumps({"passed": passed, "prompts": selected}, indent=2),
                encoding="utf-8",
            )
            combined.setdefault("prompt_audit", []).append(audit)

            if args.mode != "audit":
                if frozen and not passed:
                    raise ValueError("The frozen descriptions failed re-audit.")
                if device != "cuda":
                    raise RuntimeError("Select a GPU runtime for upstream image preprocessing.")

                train, test, counts = load_splits(
                    task, source, settings, classes, args.data_root, folder
                )
                features = extract_features(model, cfg, (train, test))
                logit_scale = model.logit_scale.item()
                model.cpu()
                torch.cuda.empty_cache()

                np.savez(
                    folder / "features.npz",
                    train_x=features[0],
                    train_y=features[1],
                    test_x=features[2],
                    test_y=features[3],
                    text=text,
                    logit_scale=logit_scale,
                )

                tables = {
                    "class_counts": counts,
                    **evaluate(features, text, classes, logit_scale, folder),
                }
                for name, table in tables.items():
                    if "dataset" not in table:
                        table.insert(0, "dataset", task)
                    table.insert(1, "mode", args.mode)
                    table.to_csv(folder / f"{name}.csv", index=False)
                    combined.setdefault(name, []).append(table)

            completed.append(task)

        except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as error:
            print(f"{task} stopped: {type(error).__name__}: {error}", flush=True)
        finally:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    for name, tables in combined.items():
        pd.concat(tables, ignore_index=True).to_csv(
            dest / f"combined_{name}.csv", index=False
        )

    print(f"Completed: {', '.join(completed) or 'none'}")
    print(f"Reports: {dest.resolve()}")
    if len(completed) != len(TASKS):
        raise SystemExit(1)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()

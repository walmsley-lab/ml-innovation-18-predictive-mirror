"""Probe reappearance side in a frozen NCA, with a paired option to abstain."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.object_permanence_campaign import dataset
from src import predictive_rgb_nca as nca
from src.reappearance_scoring import score


def observations(records, visible):
    """Render a matched control by drawing the same disc in front of the barrier."""
    context = records[0]["context"]
    rgb = np.stack([r["frames"][:context] for r in records])
    for clip, record in zip(rgb, records):
        if not np.all(record["visibility_reason"][context-2:context] == "barrier"):
            raise ValueError("Both intervention frames must be fully occluded")
        if visible:
            yy, xx = np.indices(clip.shape[1:3])
            for frame, (x, y) in zip(clip, record["positions"][:context]):
                frame[(xx-x)**2 + (yy-y)**2 <= 2.25**2] = record["color"]
    return rgb


def block_neighbors(params):
    """Gate hidden-to-neighbor messages, retaining self, RGB and error inputs."""
    kernel = params["perception"]
    channels = params["rgb_readout"].shape[0]
    gated = kernel.at[:, :, :channels].set(0)
    gated = gated.at[1, 1, :channels].set(kernel[1, 1, :channels])
    return dict(params, perception=gated)


def readouts(params, rgb, ticks, horizon, interrupt):
    # The first gated observe consumes the ordinary prediction from the prefix.
    state = nca.encode_context(params, rgb[:, :-2], ticks)
    state, _ = nca.dream(params, state, ticks)
    active = block_neighbors(params) if interrupt else params
    state = nca.observe(active, state, rgb[:, -2], ticks)
    state, _ = nca.dream(active, state, ticks)
    state = nca.observe(active, state, rgb[:, -1], ticks)

    def step(carry, _):
        return nca.dream(params, carry, ticks)

    # Restore all weights before the first decision and all forecast steps.
    state, first = step(state, None)
    hidden = state[0]
    half = hidden.shape[2] // 2
    features = (hidden[:, :, -half:].mean(axis=(1, 2))
                - hidden[:, :, :half].mean(axis=(1, 2)))
    _, later = jax.lax.scan(step, state, None, length=horizon-1)
    frames = jnp.concatenate((first[None], later), axis=0)
    return features, frames.swapaxes(0, 1)


def choices(margins, labels, threshold):
    margins = np.asarray(margins)
    if not np.isfinite(margins).all() or not np.isfinite(threshold):
        raise ValueError("Non-finite choice evidence")
    # A tie always selects left. Each seed contains exactly one of each label.
    forced = np.where(margins > 0, 1, -1)
    accept = np.abs(margins) > threshold
    correct = forced == labels
    return {
        "forced_accuracy": float(correct.mean()),
        "abstention_rate": float(1 - accept.mean()),
        "accepted_accuracy": float(correct[accept].mean()) if accept.any() else None,
        "forced_side": forced.tolist(),
        "optional_side": np.where(accept, forced, 0).tolist(),
        "margin": margins.tolist(),
    }


def evaluate(params, pairs=12, ticks=2):
    if not 1 <= pairs <= 30000 or ticks < 1:
        raise ValueError("Need disjoint seed ranges and positive ticks")
    horizon = 10
    run = jax.jit(readouts, static_argnums=(2, 3, 4))

    def extract(records, visible, interrupt):
        # Keep peak device memory bounded across split sizes.
        features, forecasts = [], []
        for i in range(0, len(records), 8):
            rgb = observations(records[i:i+8], visible)
            latent, frames = run(params, rgb, ticks, horizon, interrupt)
            features.append(np.asarray(latent))
            forecasts.append(np.asarray(frames))
        return np.concatenate(features), np.concatenate(forecasts)

    train, _ = dataset("train", pairs)
    valid, _ = dataset("validation", pairs)
    test, _ = dataset("test", pairs)
    labels = np.array([r["direction"] for r in train])
    train_x, _ = extract(train, False, False)
    # Difference of class centroids, centered at their midpoint.
    left, right = (train_x[labels == side].mean(axis=0) for side in (-1, 1))
    def margin(features):
        return (features - (left + right) / 2) @ (right - left)

    valid_x, _ = extract(valid, False, False)
    threshold = float(np.quantile(np.abs(margin(valid_x)), 0.25))
    labels = np.array([r["direction"] for r in test])
    result = {"pairs_per_split": pairs, "ticks": ticks, "threshold": threshold,
              "test_seeds": [r["seed"] for r in test], "return_side": labels.tolist(),
              "conditions": {}}
    for visible in (False, True):
        for interrupted in (False, True):
            features, frames = extract(test, visible, interrupted)
            row = choices(margin(features), labels, threshold)
            if not visible:
                events = score(frames, test, test[0]["context"])["results"]
                missed = np.array([r["events"][0]["missed_reappearance"] for r in events])
                correct = np.array(row["forced_side"]) == labels
                row["rgb_missed_return"] = missed.tolist()
                row["forced_accuracy_on_rgb_misses"] = (
                    float(correct[missed].mean()) if missed.any() else None)
            name = ("visible" if visible else "occluded") + (
                "_interrupted" if interrupted else "_intact")
            result["conditions"][name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--ticks", type=int, default=2)
    parser.add_argument("--initialization-seed", type=int,
                        help="Also evaluate an untrained NCA of the same width")
    parser.add_argument("--out", type=Path, default=Path("runs/paired-choice/metrics.json"))
    args = parser.parse_args()
    with np.load(args.checkpoint, allow_pickle=False) as data:
        params = {key: jnp.asarray(data[key]) for key in data.files}
    report = evaluate(params, args.pairs, args.ticks)
    report["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.initialization_seed is not None:
        initial = nca.init(jax.random.PRNGKey(args.initialization_seed),
                           channels=params["rgb_readout"].shape[0])
        report["initialization_seed"] = args.initialization_seed
        report["untrained_control"] = evaluate(initial, args.pairs, args.ticks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, row in report["conditions"].items():
        print(f"{name}: forced={row['forced_accuracy']:.1%}, abstained={row['abstention_rate']:.1%}")


if __name__ == "__main__":
    main()

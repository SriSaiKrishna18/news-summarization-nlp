"""
Human Evaluation Aggregator — Computes Krippendorff's alpha from filled
human evaluation templates and generates summary statistics.
"""

import json
import logging
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_evaluations(eval_dir: str = "evaluation/human_eval") -> List[Dict]:
    """Load all filled evaluation JSON files from a directory."""
    eval_path = Path(eval_dir)
    evaluations = []

    for json_file in eval_path.glob("*.json"):
        if json_file.name == "template.json":
            continue
        with open(json_file, "r") as f:
            data = json.load(f)
            if "samples" in data:
                evaluations.extend(data["samples"])

    logger.info(f"Loaded {len(evaluations)} evaluated samples")
    return evaluations


def extract_ratings(evaluations: List[Dict]) -> Dict[str, np.ndarray]:
    """
    Extract rating matrices per dimension for inter-annotator agreement.

    Returns:
        Dict of {dimension: ndarray of shape (n_annotators, n_samples)}
    """
    dimensions = ["coherence", "relevance", "conciseness", "faithfulness"]
    ratings = {dim: [] for dim in dimensions}

    for sample in evaluations:
        sample_ratings = sample.get("ratings", {})
        annotator_ids = sorted(sample_ratings.keys())

        for dim in dimensions:
            dim_ratings = []
            for ann_id in annotator_ids:
                ann_ratings = sample_ratings.get(ann_id, {})
                rating = ann_ratings.get(dim)
                dim_ratings.append(rating if rating is not None else np.nan)
            ratings[dim].append(dim_ratings)

    # Convert to arrays (n_samples x n_annotators) → transpose to (n_annotators x n_samples)
    result = {}
    for dim in dimensions:
        arr = np.array(ratings[dim], dtype=float)
        if arr.ndim == 2:
            result[dim] = arr.T
        else:
            result[dim] = arr

    return result


def krippendorff_alpha(data: np.ndarray) -> float:
    """
    Compute Krippendorff's alpha for ordinal data.

    Args:
        data: ndarray of shape (n_annotators, n_items), with np.nan for missing

    Returns:
        Alpha value (>0.6 = acceptable, >0.8 = good)
    """
    # Implementation of Krippendorff's alpha for ordinal scale
    n_annotators, n_items = data.shape

    # Collect all valid pairs of values per item
    observed_disagreement = 0
    expected_disagreement = 0
    n_pairs_observed = 0

    all_values = []

    for item in range(n_items):
        values = data[:, item]
        valid = values[~np.isnan(values)]
        all_values.extend(valid)

        if len(valid) < 2:
            continue

        # Observed disagreement for this item
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                observed_disagreement += (valid[i] - valid[j]) ** 2
                n_pairs_observed += 1

    if n_pairs_observed == 0:
        return 0.0

    observed_disagreement /= n_pairs_observed

    # Expected disagreement (from marginal distribution)
    all_values = np.array(all_values)
    n_total = len(all_values)
    n_expected_pairs = 0

    for i in range(n_total):
        for j in range(i + 1, n_total):
            expected_disagreement += (all_values[i] - all_values[j]) ** 2
            n_expected_pairs += 1

    if n_expected_pairs == 0:
        return 0.0

    expected_disagreement /= n_expected_pairs

    if expected_disagreement == 0:
        return 1.0

    alpha = 1 - (observed_disagreement / expected_disagreement)
    return round(alpha, 4)


def compute_agreement(evaluations: List[Dict]) -> Dict:
    """
    Compute inter-annotator agreement (Krippendorff's alpha) per dimension.

    Returns:
        Dict with alpha values and interpretation
    """
    ratings = extract_ratings(evaluations)
    results = {}

    for dim, data in ratings.items():
        if data.size == 0:
            results[dim] = {"alpha": None, "interpretation": "No data"}
            continue

        alpha = krippendorff_alpha(data)
        if alpha >= 0.8:
            interp = "Good agreement"
        elif alpha >= 0.6:
            interp = "Acceptable agreement"
        elif alpha >= 0.4:
            interp = "Fair agreement"
        else:
            interp = "Poor agreement — consider re-annotation"

        results[dim] = {"alpha": alpha, "interpretation": interp}

    return results


def compute_summary_stats(evaluations: List[Dict]) -> Dict:
    """Compute mean ratings per dimension and per system."""
    dimensions = ["coherence", "relevance", "conciseness", "faithfulness"]

    # Global stats
    global_stats = {}
    for dim in dimensions:
        all_ratings = []
        for sample in evaluations:
            for ann_id, ratings in sample.get("ratings", {}).items():
                val = ratings.get(dim)
                if val is not None:
                    all_ratings.append(val)

        if all_ratings:
            global_stats[dim] = {
                "mean": round(np.mean(all_ratings), 2),
                "std": round(np.std(all_ratings), 2),
                "median": round(np.median(all_ratings), 2),
                "count": len(all_ratings),
            }

    # Per-system stats
    system_stats = {}
    for sample in evaluations:
        system = sample.get("system", "unknown")
        if system not in system_stats:
            system_stats[system] = {dim: [] for dim in dimensions}

        for ann_id, ratings in sample.get("ratings", {}).items():
            for dim in dimensions:
                val = ratings.get(dim)
                if val is not None:
                    system_stats[system][dim].append(val)

    for system, dims in system_stats.items():
        for dim in dimensions:
            vals = dims[dim]
            if vals:
                system_stats[system][dim] = {
                    "mean": round(np.mean(vals), 2),
                    "count": len(vals),
                }
            else:
                system_stats[system][dim] = {"mean": None, "count": 0}

    return {"global": global_stats, "per_system": system_stats}


def generate_report(
    eval_dir: str = "evaluation/human_eval",
    output_path: str = "evaluation/human_eval/report.json",
) -> Dict:
    """Generate full human evaluation report."""
    evaluations = load_evaluations(eval_dir)

    if not evaluations:
        logger.warning("No evaluations found!")
        return {}

    agreement = compute_agreement(evaluations)
    stats = compute_summary_stats(evaluations)

    report = {
        "total_samples_evaluated": len(evaluations),
        "inter_annotator_agreement": agreement,
        "summary_statistics": stats,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"\nHuman Evaluation Report:")
    logger.info(f"  Samples: {len(evaluations)}")
    logger.info(f"\n  Inter-Annotator Agreement (Krippendorff's α):")
    for dim, result in agreement.items():
        logger.info(f"    {dim:15s}: α = {result['alpha']}  ({result['interpretation']})")

    logger.info(f"\n  Mean Ratings:")
    for dim, s in stats.get("global", {}).items():
        logger.info(f"    {dim:15s}: {s['mean']} ± {s['std']}")

    logger.info(f"\nReport saved to {output_path}")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Aggregate human evaluations")
    parser.add_argument("--eval-dir", default="evaluation/human_eval")
    parser.add_argument("--output", default="evaluation/human_eval/report.json")
    args = parser.parse_args()

    generate_report(eval_dir=args.eval_dir, output_path=args.output)

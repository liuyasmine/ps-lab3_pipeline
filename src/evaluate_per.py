import json
import os
from pathlib import Path

import yaml


def load_jsonl(path):
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            entries.append(json.loads(line))
    return entries


def write_json_atomic(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    os.replace(temp_path, output_path)


def tokenize_phonemes(phoneme_string):
    """
    Normalize phoneme string and compare at character level.
    This is more robust here because ref_phon and pred_phon
    do not use exactly the same whitespace format.
    """
    phoneme_string = phoneme_string.strip()

    if not phoneme_string:
        return []

    phoneme_string = phoneme_string.replace(" ", "")
    phoneme_string = phoneme_string.replace("ˈ", "")
    phoneme_string = phoneme_string.replace("ˌ", "")

    return list(phoneme_string)


def edit_distance(ref_tokens, pred_tokens):
    m = len(ref_tokens)
    n = len(pred_tokens)

    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == pred_tokens[j - 1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[m][n]


def compute_per(ref_phon, pred_phon):
    ref_tokens = tokenize_phonemes(ref_phon)
    pred_tokens = tokenize_phonemes(pred_phon)

    if len(ref_tokens) == 0:
        return None, 0, 0

    distance = edit_distance(ref_tokens, pred_tokens)
    per = distance / len(ref_tokens)

    return per, distance, len(ref_tokens)


def safe_per(total_distance, total_ref_length):
    if total_ref_length == 0:
        return None
    return total_distance / total_ref_length


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    manifest_dir = Path(params["manifest_dir"])
    input_path = manifest_dir / "predictions.jsonl"
    output_path = Path("results/metrics/per.json")

    entries = load_jsonl(input_path)

    total_distance = 0
    total_ref_length = 0
    per_per_utterance = []

    by_snr_stats = {}
    by_language_stats = {}
    by_language_and_snr_stats = {}

    for entry in entries:
        ref_phon = entry.get("ref_phon", "")
        pred_phon = entry.get("pred_phon", "")
        snr_db = str(entry.get("snr_db", "unknown"))
        lang = entry.get("lang", "unknown")

        per, distance, ref_len = compute_per(ref_phon, pred_phon)

        if per is None:
            continue

        total_distance += distance
        total_ref_length += ref_len

        # by snr
        if snr_db not in by_snr_stats:
            by_snr_stats[snr_db] = {
                "total_distance": 0,
                "total_ref_length": 0,
                "num_samples": 0
            }

        by_snr_stats[snr_db]["total_distance"] += distance
        by_snr_stats[snr_db]["total_ref_length"] += ref_len
        by_snr_stats[snr_db]["num_samples"] += 1

        # by language
        if lang not in by_language_stats:
            by_language_stats[lang] = {
                "total_distance": 0,
                "total_ref_length": 0,
                "num_samples": 0
            }

        by_language_stats[lang]["total_distance"] += distance
        by_language_stats[lang]["total_ref_length"] += ref_len
        by_language_stats[lang]["num_samples"] += 1

        # by language and snr
        if lang not in by_language_and_snr_stats:
            by_language_and_snr_stats[lang] = {}

        if snr_db not in by_language_and_snr_stats[lang]:
            by_language_and_snr_stats[lang][snr_db] = {
                "total_distance": 0,
                "total_ref_length": 0,
                "num_samples": 0
            }

        by_language_and_snr_stats[lang][snr_db]["total_distance"] += distance
        by_language_and_snr_stats[lang][snr_db]["total_ref_length"] += ref_len
        by_language_and_snr_stats[lang][snr_db]["num_samples"] += 1

        per_per_utterance.append({
            "utt_id": entry["utt_id"],
            "lang": lang,
            "snr_db": entry.get("snr_db"),
            "per": per
        })

    overall_per = safe_per(total_distance, total_ref_length)

    by_snr = {}
    for snr_db, stats in by_snr_stats.items():
        by_snr[snr_db] = {
            "per": safe_per(stats["total_distance"], stats["total_ref_length"]),
            "num_samples": stats["num_samples"]
        }

    by_language = {}
    for lang, stats in by_language_stats.items():
        by_language[lang] = {
            "per": safe_per(stats["total_distance"], stats["total_ref_length"]),
            "num_samples": stats["num_samples"]
        }

    by_language_and_snr = {}
    for lang, snr_dict in by_language_and_snr_stats.items():
        by_language_and_snr[lang] = {}
        for snr_db, stats in snr_dict.items():
            by_language_and_snr[lang][snr_db] = {
                "per": safe_per(stats["total_distance"], stats["total_ref_length"]),
                "num_samples": stats["num_samples"]
            }

    results = {
        "overall_per": overall_per,
        "num_samples": len(per_per_utterance),
        "by_snr": by_snr,
        "by_language": by_language,
        "by_language_and_snr": by_language_and_snr,
        "per_per_utterance": per_per_utterance
    }

    write_json_atomic(results, output_path)

    print(f"Saved evaluation results to {output_path}")
    print(f"Number of evaluated samples: {len(per_per_utterance)}")
    print(f"Overall PER: {overall_per}")


if __name__ == "__main__":
    main()
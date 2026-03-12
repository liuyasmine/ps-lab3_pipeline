import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    input_path = Path("results/metrics/per.json")
    output_path = Path("results/figures/per_vs_snr_multilang.png")

    with open(input_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    by_language_and_snr = results["by_language_and_snr"]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))

    # collect all snr values
    all_snr_values = set()
    for lang, snr_dict in by_language_and_snr.items():
        for snr in snr_dict.keys():
            all_snr_values.add(int(snr))
    all_snr_values = sorted(all_snr_values)

    # plot one line per language
    language_curves = {}
    for lang, snr_dict in by_language_and_snr.items():
        snr_values = sorted([int(snr) for snr in snr_dict.keys()])
        per_values = [snr_dict[str(snr)]["per"] for snr in snr_values]

        plt.plot(snr_values, per_values, marker="o", label=lang)
        language_curves[lang] = {int(s): snr_dict[str(s)]["per"] for s in snr_values}

    # mean curve across languages
    mean_per_values = []
    for snr in all_snr_values:
        vals = []
        for lang in language_curves:
            if snr in language_curves[lang]:
                vals.append(language_curves[lang][snr])

        if vals:
            mean_per_values.append(sum(vals) / len(vals))
        else:
            mean_per_values.append(None)

    plt.plot(all_snr_values, mean_per_values, marker="o", linestyle="--", label="mean")

    plt.xlabel("SNR (dB)")
    plt.ylabel("PER")
    plt.title("PER vs Noise Level by Language")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Saved figure to {output_path}")


if __name__ == "__main__":
    main()
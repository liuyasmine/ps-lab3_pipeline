import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    input_path = Path("results/metrics/per.json")
    output_path = Path("results/figures/per_vs_snr.png")

    with open(input_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    by_snr = results["by_snr"]

    snr_values = sorted([int(snr) for snr in by_snr.keys()])
    per_values = [by_snr[str(snr)]["per"] for snr in snr_values]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(snr_values, per_values, marker="o")
    plt.xlabel("SNR (dB)")
    plt.ylabel("PER")
    plt.title("Phoneme Error Rate vs Noise Level")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Saved figure to {output_path}")


if __name__ == "__main__":
    main()
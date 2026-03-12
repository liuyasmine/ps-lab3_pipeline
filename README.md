# Phoneme ASR Noise Robustness Pipeline

This project builds a DVC pipeline to test the performance of a phoneme ASR model under different noise levels.

## Current progress

The dataset subset preparation stage, the clean manifest stage, the text-to-phoneme stage, the noise addition stage, the inference stage, the evaluation stage, and the plotting stage have been implemented.
The project can now generate a PER curve across different noise levels.

## Main files

- `src/` for Python scripts
- `data/raw/` stores local audio data
- `params.yaml` for parameters
- `dvc.yaml` for pipeline stages
- `data/manifests/` for manifests
- `results/` for outputs

## Current command

pip install matplotlib
dvc stage add -n plot_per \
  -d src/plot_per.py \
  -d results/metrics/per.json \
  -o results/figures/per_vs_snr.png \
  python src/plot_per.py
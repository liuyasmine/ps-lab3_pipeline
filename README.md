# Phoneme ASR Noise Robustness Pipeline

This project builds a DVC pipeline to test the performance of a phoneme ASR model under different noise levels.

## Current progress

The dataset subset preparation stage, the clean manifest stage, the text-to-phoneme stage, the noise addition stage, the inference stage, and the evaluation stage have been implemented.
The project can now compute phoneme error rate (PER) from model predictions across different noise levels.

## Main files

- `src/` for Python scripts
- `data/raw/` stores local audio data
- `params.yaml` for parameters
- `dvc.yaml` for pipeline stages
- `data/manifests/` for manifests
- `results/` for outputs

## Current command

pip install transformers torch
dvc stage add -n evaluate_per \
  -d src/evaluate_per.py \
  -d params.yaml \
  -d data/manifests/predictions.jsonl \
  -o results/metrics/per.json \
  python src/evaluate_per.py
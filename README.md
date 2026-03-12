# Phoneme ASR Noise Robustness Pipeline

This project builds a DVC pipeline to test the performance of a phoneme ASR model under different noise levels.

## Current progress

The dataset subset preparation stage, the clean manifest stage, the text-to-phoneme stage, the noise addition stage, and the inference stage have been implemented.
The project can now generate model predictions for noisy audio files and store them in a prediction manifest.

## Main files

- `src/` for Python scripts
- `data/raw/` stores local audio data
- `params.yaml` for parameters
- `dvc.yaml` for pipeline stages
- `data/manifests/` for manifests
- `results/` for outputs

## Current command

dvc stage add -n run_inference \
  -d src/run_inference.py \
  -d params.yaml \
  -d data/manifests/noisy.jsonl \
  -o data/manifests/predictions.jsonl \
  python src/run_inference.py
# Phoneme ASR Noise Robustness Pipeline

This project builds a DVC pipeline to test the performance of a phoneme ASR model under different noise levels.

## Current progress

The dataset subset preparation stage, the clean manifest stage, the text-to-phoneme stage, and the noise addition stage have been implemented.
The project can now generate noisy audio files at different SNR levels and create a noisy manifest for later inference and evaluation.

## Main files

- `src/` for Python scripts
- `data/raw/` stores local audio data
- `params.yaml` for parameters
- `dvc.yaml` for pipeline stages
- `data/manifests/` for manifests
- `results/` for outputs

## Current command

dvc stage add -n add_noise \
  -d src/add_noise.py \
  -d params.yaml \
  -d data/manifests/phonemized.jsonl \
  -o data/manifests/noisy.jsonl \
  -o data/noisy \
  python src/add_noise.py
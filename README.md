# Phoneme ASR Noise Robustness Pipeline

This project builds a DVC pipeline to test the performance of a phoneme ASR model under different noise levels.

## Current progress

The dataset subset preparation stage and the clean manifest stage have been implemented.
A small English subset was downloaded and saved locally as `.wav` files with a `transcripts.tsv` file.
The project can now generate a `clean.jsonl` manifest from local audio files and transcripts.

## Main files

- `src/` for Python scripts
- `data/raw/` stores local audio data
- `params.yaml` for parameters
- `dvc.yaml` for pipeline stages
- `data/manifests/` for manifests
- `results/` for outputs

## Current command

dvc stage add -n build_manifest \
  -d src/build_manifest.py \
  -d params.yaml \
  -d data/raw/en/transcripts.tsv \
  -o data/manifests/clean.jsonl \
  python src/build_manifest.py

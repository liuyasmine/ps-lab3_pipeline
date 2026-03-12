# Phoneme ASR Noise Robustness Pipeline

This project builds a DVC pipeline to test the performance of a phoneme ASR model under different noise levels.

## Current progress

The dataset subset preparation stage, the clean manifest stage, and the text-to-phoneme stage have been implemented.
The project can now generate a phonemized manifest from local audio files and transcripts.

## Main files

- `src/` for Python scripts
- `data/raw/` stores local audio data
- `params.yaml` for parameters
- `dvc.yaml` for pipeline stages
- `data/manifests/` for manifests
- `results/` for outputs

## Current command

dvc stage add -n text_to_phoneme \
  -d src/text_to_phoneme.py \
  -d params.yaml \
  -d data/manifests/clean.jsonl \
  -o data/manifests/phonemized.jsonl \
  python src/text_to_phoneme.py

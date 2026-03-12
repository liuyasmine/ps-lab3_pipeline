# Phoneme ASR Noise Robustness Pipeline

This project builds a DVC pipeline to test the performance of a phoneme ASR model under different noise levels.

## Current progress

The pipeline has been extended from English-only processing to multilingual processing with English and French.
The evaluation stage now reports PER by language and by noise level, and the plotting stage generates a figure with one curve per language together with a mean curve.

## Main files

- `src/` for Python scripts
- `data/raw/` stores local audio data
- `params.yaml` for parameters
- `dvc.yaml` for pipeline stages
- `data/manifests/` for manifests
- `results/` for outputs


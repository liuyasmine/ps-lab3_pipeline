import json
import os
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml


def load_jsonl(path):
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            entries.append(json.loads(line))
    return entries


def write_jsonl_atomic(entries, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    os.replace(temp_path, output_path)


def get_md5(file_path):
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def add_noise(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    signal_power = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear

    noise = rng.normal(
        loc=0.0,
        scale=np.sqrt(noise_power),
        size=signal.shape,
    )

    noisy_signal = signal + noise
    noisy_signal = np.clip(noisy_signal, -1.0, 1.0)
    return noisy_signal


def add_noise_to_file(
    input_wav: str,
    output_wav: str,
    snr_db: float,
    seed: int | None = None,
) -> None:
    signal, sr = sf.read(input_wav)

    if signal.ndim != 1:
        raise ValueError("Only mono audio is supported")

    rng = np.random.default_rng(seed)
    noisy_signal = add_noise(signal, snr_db, rng)

    Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_wav, noisy_signal, sr)


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    manifest_dir = Path(params["manifest_dir"])
    input_path = manifest_dir / "phonemized.jsonl"
    output_path = manifest_dir / "noisy.jsonl"

    snr_levels = params["noise"]["snr_levels"]
    seed = params["noise"]["seed"]
    output_dir = Path(params["noise"]["output_dir"])

    entries = load_jsonl(input_path)
    noisy_entries = []

    for entry in entries:
        clean_wav_path = entry["wav_path"]
        lang = entry["lang"]
        utt_id = entry["utt_id"]

        for snr_db in snr_levels:
            noisy_wav_path = output_dir / lang / f"snr_{snr_db}" / f"{utt_id}.wav"

            add_noise_to_file(
                input_wav=clean_wav_path,
                output_wav=str(noisy_wav_path),
                snr_db=snr_db,
                seed=seed,
            )

            new_entry = dict(entry)
            new_entry["wav_path"] = str(noisy_wav_path)
            new_entry["audio_md5"] = get_md5(noisy_wav_path)
            new_entry["snr_db"] = snr_db

            noisy_entries.append(new_entry)

    write_jsonl_atomic(noisy_entries, output_path)

    print(f"Saved noisy manifest to {output_path}")
    print(f"Number of entries: {len(noisy_entries)}")


if __name__ == "__main__":
    main()
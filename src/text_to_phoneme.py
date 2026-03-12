import json
import os
import subprocess
from pathlib import Path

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


def phonemize_text(text, voice_code):
    cmd = [
        "espeak-ng",
        "-q",
        "--ipa",
        "-v",
        voice_code,
        text
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True
    )

    phonemes = result.stdout.strip()
    return phonemes


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    manifest_dir = Path(params["manifest_dir"])
    input_path = manifest_dir / "clean.jsonl"
    output_path = manifest_dir / "phonemized.jsonl"

    language_map = params["phonemizer"]["language_map"]

    entries = load_jsonl(input_path)
    new_entries = []

    for entry in entries:
        lang = entry["lang"]
        text = entry["ref_text"].strip()

        if not text:
            entry["ref_phon"] = ""
            new_entries.append(entry)
            continue

        voice_code = language_map[lang]

        try:
            phonemes = phonemize_text(text, voice_code)
        except subprocess.CalledProcessError as e:
            print(f"Warning: phonemization failed for {entry['utt_id']}")
            print(e)
            phonemes = ""

        entry["ref_phon"] = phonemes
        new_entries.append(entry)

    write_jsonl_atomic(new_entries, output_path)

    print(f"Saved phonemized manifest to {output_path}")
    print(f"Number of entries: {len(new_entries)}")


if __name__ == "__main__":
    main()
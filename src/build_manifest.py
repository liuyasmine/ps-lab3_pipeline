import os
import csv
import json
import wave
import hashlib
from pathlib import Path

import yaml


def get_audio_info(wav_path):
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        duration_s = n_frames / float(sr)
    return sr, duration_s


def get_md5(file_path):
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def build_entries_for_language(lang, data_dir):
    lang_dir = Path(data_dir) / lang
    transcript_path = lang_dir / "transcripts.tsv"
    wav_dir = lang_dir / "wavs"

    entries = []

    with open(transcript_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:
            utt_id = row["utt_id"]
            text = row["text"].strip()
            wav_path = wav_dir / f"{utt_id}.wav"

            if not wav_path.exists():
                print(f"Warning: missing wav file for {utt_id}")
                continue

            sr, duration_s = get_audio_info(wav_path)
            audio_md5 = get_md5(wav_path)

            entry = {
                "utt_id": utt_id,
                "lang": lang,
                "wav_path": str(wav_path),
                "ref_text": text,
                "ref_phon": "",
                "audio_md5": audio_md5,
                "sr": sr,
                "duration_s": duration_s
            }

            entries.append(entry)

    return entries


def write_jsonl_atomic(entries, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    os.replace(temp_path, output_path)


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    languages = params["languages"]
    data_dir = params["data_dir"]
    manifest_dir = params["manifest_dir"]

    all_entries = []

    for lang in languages:
        lang_entries = build_entries_for_language(lang, data_dir)
        all_entries.extend(lang_entries)

    output_path = Path(manifest_dir) / "clean.jsonl"
    write_jsonl_atomic(all_entries, output_path)

    print(f"Saved manifest to {output_path}")
    print(f"Number of entries: {len(all_entries)}")


if __name__ == "__main__":
    main()
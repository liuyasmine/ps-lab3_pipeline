import csv
from pathlib import Path

import soundfile as sf
import yaml
from datasets import load_dataset


LANG_MAP = {
    "en": "en_us",
    "fr": "fr_fr"
}


def save_subset_for_language(project_lang, hf_lang, split_name, max_samples, output_dir):
    dataset = load_dataset("google/fleurs", hf_lang, split=split_name)

    lang_dir = Path(output_dir) / project_lang
    wav_dir = lang_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    transcript_path = lang_dir / "transcripts.tsv"

    with open(transcript_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["utt_id", "text"])

        for i, example in enumerate(dataset.select(range(max_samples))):
            utt_id = f"{project_lang}_{i:04d}"
            text = example["transcription"].strip()

            audio = example["audio"]["array"]
            sr = example["audio"]["sampling_rate"]

            wav_path = wav_dir / f"{utt_id}.wav"
            sf.write(wav_path, audio, sr)

            writer.writerow([utt_id, text])

    print(f"Saved {max_samples} samples for {project_lang} to {lang_dir}")


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    languages = params["languages"]
    data_dir = params["data_dir"]

    dataset_name = params["dataset"]["name"]
    split_name = params["dataset"]["split"]
    max_samples = params["dataset"]["max_samples"]

    if dataset_name != "google/fleurs":
        raise ValueError("This simple script currently supports only google/fleurs")

    for lang in languages:
        hf_lang = LANG_MAP[lang]
        save_subset_for_language(lang, hf_lang, split_name, max_samples, data_dir)


if __name__ == "__main__":
    main()
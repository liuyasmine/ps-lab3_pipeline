import json
import os
from pathlib import Path

import librosa
import torch
import yaml
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from phonemizer.backend.espeak.wrapper import EspeakWrapper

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


def predict_phonemes(wav_path, processor, model, target_sr=16000, device="cpu"):
    audio, sr = librosa.load(wav_path, sr=target_sr)

    inputs = processor(
        audio,
        sampling_rate=target_sr,
        return_tensors="pt"
    )

    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    pred_ids = torch.argmax(logits, dim=-1)
    pred_text = processor.batch_decode(pred_ids)[0]

    return pred_text.strip()


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    espeak_library = params["phonemizer"].get("espeak_library")
    if espeak_library:
        EspeakWrapper.set_library(espeak_library)

    manifest_dir = Path(params["manifest_dir"])
    input_path = manifest_dir / "noisy.jsonl"
    output_path = manifest_dir / "predictions.jsonl"

    model_name = params["model"]["name"]
    target_sr = params["sample_rate"]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model: {model_name}")
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
    model.eval()

    entries = load_jsonl(input_path)
    pred_entries = []

    for i, entry in enumerate(entries, start=1):
        wav_path = entry["wav_path"]

        try:
            pred_phon = predict_phonemes(
                wav_path=wav_path,
                processor=processor,
                model=model,
                target_sr=target_sr,
                device=device
            )
        except Exception as e:
            print(f"Warning: inference failed for {entry['utt_id']} at SNR {entry.get('snr_db')}")
            print(e)
            pred_phon = ""

        new_entry = dict(entry)
        new_entry["pred_phon"] = pred_phon
        pred_entries.append(new_entry)

        if i % 10 == 0:
            print(f"Processed {i}/{len(entries)} files")

    write_jsonl_atomic(pred_entries, output_path)

    print(f"Saved predictions to {output_path}")
    print(f"Number of entries: {len(pred_entries)}")


if __name__ == "__main__":
    main()
import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from delay_and_sum import delay_and_sum
from inspect_mcas import load_mcas_record
from make_demo_mix import read_clip
from metrics import si_sdr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Собрать 60 смесей и проверить Delay-and-Sum.")
    parser.add_argument("--speech", type=Path, default=Path("data/raw/LibriSpeech/dev-clean"))
    parser.add_argument("--scene", type=Path, default=Path("results/demo_mix"))
    parser.add_argument("--output", type=Path, default=Path("results/experiment"))
    args = parser.parse_args()

    scene = json.loads((args.scene / "metadata.json").read_text())
    beamformer = json.loads((args.scene / "delay_and_sum.json").read_text())
    rate = scene["sample_rate_hz"]
    mic = scene["reference_channel"]
    delays = beamformer["relative_delays_samples"]
    arrival = beamformer["clean_alignment_samples"]
    record = load_mcas_record(Path(scene["rir_file"]))
    mouth = record["mic_to_mouth_source"][scene["mouth_id"]]["rir"]
    far = record["mic_to_ft_sound_source"][scene["far_id"]]["rir"]

    clips = {}
    for path in sorted(args.speech.rglob("*.flac")):
        info = sf.info(path)
        if info.samplerate == rate and info.channels == 1 and 5 <= info.duration <= 6:
            speaker = path.stem.split("-")[0]
            clips.setdefault(speaker, []).append(path)
    if len(clips) < 40:
        raise ValueError(f"Нужно 40 разных дикторов с подходящими репликами, найдено {len(clips)}")

    # Каждый диктор участвует в одной паре. Разбиение делаем до выбора SNR.
    seed = 42
    rng = random.Random(seed)
    speakers = sorted(clips)
    rng.shuffle(speakers)
    snrs = (-5, 0, 5)
    pairs = []
    for index in range(20):
        pair_id = f"pair_{index + 1:02d}"
        split = "calibration" if index < 6 else "test"
        owner_id, other_id = speakers[2 * index : 2 * index + 2]
        owner_path = rng.choice(clips[owner_id])
        other_path = rng.choice(clips[other_id])
        owner = read_clip(owner_path, rate)
        other = read_clip(other_path, rate)

        target = fftconvolve(owner[None, :], mouth, axes=1)
        interference = fftconvolve(other[None, :], far, axes=1)
        length = max(target.shape[1], interference.shape[1])
        target = np.pad(target, ((0, 0), (0, length - target.shape[1])))
        interference = np.pad(interference, ((0, 0), (0, length - interference.shape[1])))
        target_norm = np.linalg.norm(target[mic])
        interference_norm = np.linalg.norm(interference[mic])
        if target_norm == 0 or interference_norm == 0:
            raise ValueError(f"{pair_id}: один из голосов имеет нулевую энергию на опорном микрофоне")

        folder = args.output / split / pair_id
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(folder / "owner_clean.wav", owner, rate, subtype="FLOAT")
        sf.write(folder / "owner_ref_mic.wav", target[mic], rate, subtype="FLOAT")

        variants = []
        for snr in snrs:
            # SNR в дБ задаёт отношение норм, а множитель меняет только собеседника.
            gain = target_norm / interference_norm * 10 ** (-snr / 20)
            mixture = target + gain * interference
            processed = delay_and_sum(mixture, delays)
            label = f"snr_{snr:+d}db"
            mix_path = folder / f"{label}_mixture.wav"
            das_path = folder / f"{label}_das.wav"
            sf.write(mix_path, mixture.T, rate, subtype="FLOAT")
            sf.write(das_path, processed, rate, subtype="FLOAT")

            scores = {}
            for name, reference, interval in (
                ("owner_ref_mic", target[mic], slice(None)),
                ("owner_clean", owner, slice(arrival, arrival + len(owner))),
            ):
                before = si_sdr(reference, mixture[mic, interval])
                after = si_sdr(reference, processed[interval])
                scores[name] = {"baseline_db": before, "delay_and_sum_db": after,
                                "improvement_db": after - before}
            variants.append({
                "input_snr_db": snr,
                "other_gain": float(gain),
                "mixture": str(mix_path.relative_to(args.output)),
                "delay_and_sum": str(das_path.relative_to(args.output)),
                "si_sdr": scores,
            })
        pairs.append({
            "id": pair_id,
            "split": split,
            "owner_file": str(owner_path),
            "other_file": str(other_path),
            "owner_clean": str((folder / "owner_clean.wav").relative_to(args.output)),
            "owner_ref_mic": str((folder / "owner_ref_mic.wav").relative_to(args.output)),
            "variants": variants,
        })

    # Итоговая таблица использует только 14 тестовых пар.
    summary = {}
    for snr in snrs:
        improvements = [variant["si_sdr"] for pair in pairs if pair["split"] == "test"
                        for variant in pair["variants"] if variant["input_snr_db"] == snr]
        summary[snr] = {}
        for reference in ("owner_ref_mic", "owner_clean"):
            values = [scores[reference]["improvement_db"] for scores in improvements]
            summary[snr][reference] = float(np.median(values))
        print(f"{snr:+d} дБ: медианное изменение SI-SDR {summary[snr]}")

    result = {
        "seed": seed,
        "rir_file": scene["rir_file"],
        "mouth_id": scene["mouth_id"],
        "far_id": scene["far_id"],
        "sample_rate_hz": rate,
        "clip_samples": len(owner),
        "reference_channel": mic,
        "relative_delays_samples": delays,
        "clean_alignment_samples": arrival,
        "pairs": pairs,
        "median_test_si_sdr_improvement_db": summary,
    }
    (args.output / "experiment.json").write_text(json.dumps(result, indent=2) + "\n")

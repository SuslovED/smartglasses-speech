import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from delay_and_sum import delay_and_sum
from equalizer import BAND_EDGES, apply_eq, band_corrections
from inspect_mcas import load_mcas_record
from make_demo_mix import read_clip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнить тембр владельца и остаток помехи.")
    parser.add_argument("folder", type=Path, help="Папка с experiment.json и equalizer.json")
    parser.add_argument("--owner-only", action="store_true", help="Взять EQ, настроенный на голосе владельца")
    args = parser.parse_args()
    folder = args.folder
    suffix = "_owner_only" if args.owner_only else ""
    experiment = json.loads((folder / "experiment.json").read_text())
    equalizer = json.loads((folder / f"equalizer{suffix}.json").read_text())
    rate = experiment["sample_rate_hz"]
    mic = experiment["reference_channel"]
    delays = experiment["relative_delays_samples"]
    arrival = experiment["clean_alignment_samples"]
    gains = equalizer["gains_db"]
    record = load_mcas_record(Path(experiment["rir_file"]))
    mouth = record["mic_to_mouth_source"][experiment["mouth_id"]]["rir"]
    far = record["mic_to_ft_sound_source"][experiment["far_id"]]["rir"]
    methods = ("reference_mic", "das", "das_eq")

    pairs = []
    for pair in experiment["pairs"]:
        if pair["split"] != "test":
            continue
        clean, _ = sf.read(folder / pair["owner_clean"])
        other = read_clip(Path(pair["other_file"]), rate)
        owner_channels = fftconvolve(clean[None, :], mouth, axes=1)
        other_channels = fftconvolve(other[None, :], far, axes=1)
        length = max(owner_channels.shape[1], other_channels.shape[1])
        owner_channels = np.pad(owner_channels, ((0, 0), (0, length - owner_channels.shape[1])))
        other_channels = np.pad(other_channels, ((0, 0), (0, length - other_channels.shape[1])))

        # DAS и EQ линейны. Обрабатываем голоса отдельно теми же настройками.
        owner_das = delay_and_sum(owner_channels, delays)
        other_das = delay_and_sum(other_channels, delays)
        owners = (owner_channels[mic], owner_das, apply_eq(owner_das, gains, rate))
        others = (other_channels[mic], other_das, apply_eq(other_das, gains, rate))

        # После выравнивания и RMS-нормировки берём модуль ошибки по каждой полосе.
        interval = slice(arrival, arrival + len(clean))
        band_error = {}
        mean_error = {}
        for method, owner in zip(methods, owners, strict=True):
            errors = np.abs(band_corrections(clean, owner[interval], rate))
            band_error[method] = errors.tolist()
            mean_error[method] = float(errors.mean())

        snrs = {}
        for variant in pair["variants"]:
            gain = variant["other_gain"]
            snrs[variant["input_snr_db"]] = {
                method: float(20 * np.log10(np.linalg.norm(owner) / np.linalg.norm(gain * other)))
                for method, owner, other in zip(methods, owners, others, strict=True)
            }
        pairs.append({
            "id": pair["id"],
            "band_error_db": band_error,
            "mean_band_error_db": mean_error,
            "output_snr_db": snrs,
        })

    summary = {
        "median_mean_band_error_db": {
            method: float(np.median([pair["mean_band_error_db"][method] for pair in pairs]))
            for method in methods
        },
        "median_band_error_db": {
            method: np.median([pair["band_error_db"][method] for pair in pairs], axis=0).tolist()
            for method in methods
        },
        "median_eq_change_in_output_snr_db": {
            snr: float(np.median([pair["output_snr_db"][snr]["das_eq"] -
                                  pair["output_snr_db"][snr]["das"] for pair in pairs]))
            for snr in (-5, 0, 5)
        },
    }
    result = {"band_edges_hz": BAND_EDGES, "summary": summary, "test_pairs": pairs}
    (folder / f"timbre{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


BAND_EDGES = (125, 250, 500, 1000, 2000, 4000, 8000)
FRAME_MS = 32
SPEECH_THRESHOLD_DB = -35
GAIN_LIMIT_DB = 6


def band_masks(frequencies):
    for low, high in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        upper = frequencies <= high if high == BAND_EDGES[-1] else frequencies < high
        yield (frequencies >= low) & upper


def band_corrections(clean, processed, rate):
    frame_size = round(rate * FRAME_MS / 1000)
    samples = len(clean) // frame_size * frame_size
    clean_frames = clean[:samples].reshape(-1, frame_size)
    processed_frames = processed[:samples].reshape(-1, frame_size)

    # Маску делаем по чистой речи владельца, чтобы паузы не влияли на настройку.
    frame_rms = np.sqrt(np.mean(clean_frames**2, axis=1))
    active = frame_rms > frame_rms.max() * 10 ** (SPEECH_THRESHOLD_DB / 20)
    clean_frames = clean_frames[active]
    processed_frames = processed_frames[active]
    window = np.hanning(frame_size)
    powers = []
    frequencies = np.fft.rfftfreq(frame_size, 1 / rate)
    for frames in (clean_frames, processed_frames):
        rms = np.sqrt(np.mean(frames**2))
        if not np.isfinite(rms) or rms == 0:
            raise ValueError("Для настройки EQ нужны непустые речевые участки")
        # Уравниваем общий уровень, затем сравниваем мощность по полосам.
        spectrum = np.fft.rfft(frames / rms * window, axis=1)
        power = np.mean(np.abs(spectrum) ** 2, axis=0)
        powers.append(np.array([power[mask].sum() for mask in band_masks(frequencies)]))
    clean_power, processed_power = powers
    floor = np.finfo(float).eps
    return 10 * np.log10(np.maximum(clean_power, floor) / np.maximum(processed_power, floor))


def apply_eq(signal, gains_db, rate):
    # Нулевое дополнение оставляет запас по краям при фильтрации через БПФ.
    padded = np.pad(signal, (len(signal), len(signal)))
    spectrum = np.fft.rfft(padded)
    frequencies = np.fft.rfftfreq(len(padded), 1 / rate)
    for mask, gain_db in zip(band_masks(frequencies), gains_db, strict=True):
        spectrum[mask] *= 10 ** (gain_db / 20)
    filtered = np.fft.irfft(spectrum, n=len(padded))
    return filtered[len(signal) : 2 * len(signal)]


if __name__ == "__main__":
    from metrics import si_sdr

    parser = argparse.ArgumentParser(description="Настроить EQ на калибровке и оценить на тесте.")
    parser.add_argument("folder", type=Path, help="Папка с experiment.json и аудио")
    parser.add_argument("--owner-only", action="store_true", help="Настроить EQ на голосе владельца без собеседника")
    args = parser.parse_args()
    folder = args.folder
    experiment = json.loads((folder / "experiment.json").read_text())
    rate = experiment["sample_rate_hz"]
    arrival = experiment["clean_alignment_samples"]
    suffix = "_owner_only" if args.owner_only else ""

    if args.owner_only:
        from scipy.signal import fftconvolve

        from delay_and_sum import delay_and_sum
        from inspect_mcas import load_mcas_record

        record = load_mcas_record(Path(experiment["rir_file"]))
        mouth = record["mic_to_mouth_source"][experiment["mouth_id"]]["rir"]
        delays = experiment["relative_delays_samples"]

    calibration = {}
    for pair in experiment["pairs"]:
        if pair["split"] != "calibration":
            continue
        clean, _ = sf.read(folder / pair["owner_clean"])
        interval = slice(arrival, arrival + len(clean))
        if args.owner_only:
            # Используем тот же отклик владельца и те же задержки, что при обработке смеси.
            channels = fftconvolve(clean[None, :], mouth, axes=1)
            processed = delay_and_sum(channels, delays)
            calibration[pair["id"]] = band_corrections(clean, processed[interval], rate).tolist()
            continue
        corrections = []
        for variant in pair["variants"]:
            processed, _ = sf.read(folder / variant["delay_and_sum"])
            corrections.append(band_corrections(clean, processed[interval], rate))
        # Каждая пара даёт одну поправку на полосу, независимо от трёх уровней SNR.
        calibration[pair["id"]] = np.median(corrections, axis=0).tolist()
    gains = np.clip(np.median(list(calibration.values()), axis=0), -GAIN_LIMIT_DB, GAIN_LIMIT_DB)

    results = []
    for pair in experiment["pairs"]:
        if pair["split"] != "test":
            continue
        clean, _ = sf.read(folder / pair["owner_clean"])
        wet, _ = sf.read(folder / pair["owner_ref_mic"])
        for variant in pair["variants"]:
            path = folder / variant["delay_and_sum"]
            processed, _ = sf.read(path)
            filtered = apply_eq(processed, gains, rate)
            output = path.with_name(f"{path.stem}_eq{suffix}.wav")
            sf.write(output, filtered, rate, subtype="FLOAT")
            scores = {}
            for name, reference, interval in (
                ("owner_ref_mic", wet, slice(None)),
                ("owner_clean", clean, slice(arrival, arrival + len(clean))),
            ):
                baseline = variant["si_sdr"][name]["baseline_db"]
                das = si_sdr(reference, processed[interval])
                das_eq = si_sdr(reference, filtered[interval])
                scores[name] = {
                    "delay_and_sum_eq_db": das_eq,
                    "change_vs_delay_and_sum_db": das_eq - das,
                    "change_vs_reference_mic_db": das_eq - baseline,
                }
            results.append({
                "pair_id": pair["id"],
                "input_snr_db": variant["input_snr_db"],
                "delay_and_sum_eq": str(output.relative_to(folder)),
                "si_sdr": scores,
            })

    summary = {}
    for snr in (-5, 0, 5):
        group = [row["si_sdr"] for row in results if row["input_snr_db"] == snr]
        summary[snr] = {}
        for name in ("owner_ref_mic", "owner_clean"):
            summary[snr][name] = {
                key: float(np.median([scores[name][key] for scores in group]))
                for key in ("change_vs_delay_and_sum_db", "change_vs_reference_mic_db")
            }

    report = {
        "calibration_source": "owner_only" if args.owner_only else "mixture",
        "band_edges_hz": BAND_EDGES,
        "frame_ms": FRAME_MS,
        "speech_threshold_db_below_max_rms": SPEECH_THRESHOLD_DB,
        "gain_limit_db": GAIN_LIMIT_DB,
        "calibration_corrections_db": calibration,
        "gains_db": gains.tolist(),
        "test_results": results,
        "median_test_changes_db": summary,
    }
    (folder / f"equalizer{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Поправки EQ (дБ):", np.round(gains, 2))
    print(json.dumps(summary, indent=2))

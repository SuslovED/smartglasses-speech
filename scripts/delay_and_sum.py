import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import shift
from scipy.signal import correlate, correlation_lags


def estimate_delays(rir, reference_channel, arrival, half_window=32, max_delay=12):
    # Берём короткий участок около раннего пика, чтобы меньше захватывать отражения.
    start = max(0, arrival - half_window)
    window = rir[:, start : arrival + half_window + 1]
    reference = window[reference_channel]
    lags = correlation_lags(len(reference), len(reference))
    nearby = np.abs(lags) <= max_delay
    delays = []
    for channel in window:
        correlation = correlate(channel, reference)
        peak = np.flatnonzero(nearby)[np.argmax(correlation[nearby])]
        delay = float(lags[peak])
        if abs(delay) == max_delay:
            raise ValueError("Пик корреляции на границе поиска задержки")

        # Парабола через три точки уточняет вершину между целыми отсчётами.
        left, center, right = correlation[peak - 1 : peak + 2]
        curvature = left - 2 * center + right
        if curvature < 0:
            delay += 0.5 * (left - right) / curvature
        delays.append(delay)
    return np.array(delays)


def delay_and_sum(channels, delays):
    # Поздний канал сдвигаем назад. Кубическая интерполяция даёт дробный сдвиг.
    aligned = [
        shift(channel, -delay, order=3, mode="constant", cval=0.0) if delay else channel
        for channel, delay in zip(channels, delays, strict=True)
    ]
    return np.mean(aligned, axis=0)


if __name__ == "__main__":
    from inspect_mcas import load_mcas_record
    from metrics import si_sdr

    parser = argparse.ArgumentParser(description="Применить Delay-and-Sum к пробной смеси.")
    parser.add_argument("folder", type=Path, help="Папка со смесью и метаданными")
    folder = parser.parse_args().folder

    metadata = json.loads((folder / "metadata.json").read_text())
    mixture, rate = sf.read(folder / "mixture.wav")
    wet, wet_rate = sf.read(folder / "owner_ref_mic.wav")
    dry, dry_rate = sf.read(folder / "owner_clean.wav")
    if not rate == wet_rate == dry_rate == metadata["sample_rate_hz"]:
        raise ValueError("Частоты дискретизации смеси и эталонов должны совпадать")

    reference_channel = metadata["reference_channel"]
    record = load_mcas_record(Path(metadata["rir_file"]))
    mouth_rir = record["mic_to_mouth_source"][metadata["mouth_id"]]["rir"]
    baseline = mixture[:, reference_channel]

    # Для этой записи ранний пик ищем в первых 20 мс отклика канала 0.
    arrival = int(np.argmax(np.abs(mouth_rir[reference_channel, : round(0.02 * rate)])))
    delays = estimate_delays(mouth_rir, reference_channel, arrival)
    processed = delay_and_sum(mixture.T, delays)

    # Для чистого эталона оба выхода сравниваем на одном интервале от прихода звука.
    dry_interval = slice(arrival, arrival + len(dry))
    scores = {}
    for name, reference, interval in (
        ("owner_ref_mic", wet, slice(None)),
        ("owner_clean", dry, dry_interval),
    ):
        baseline_score = si_sdr(reference, baseline[interval])
        processed_score = si_sdr(reference, processed[interval])
        scores[name] = {
            "baseline_db": baseline_score,
            "delay_and_sum_db": processed_score,
            "improvement_db": processed_score - baseline_score,
        }
        print(f"{name}: {baseline_score:.2f} → {processed_score:.2f} дБ SI-SDR")

    sf.write(folder / "delay_and_sum.wav", processed, rate, subtype="FLOAT")
    result = {
        "reference_channel": reference_channel,
        "clean_alignment_samples": arrival,
        "relative_delays_samples": delays.tolist(),
        "si_sdr": scores,
    }
    (folder / "delay_and_sum.json").write_text(json.dumps(result, indent=2) + "\n")

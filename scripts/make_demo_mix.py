import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from inspect_mcas import load_mcas_record
from metrics import si_sdr


def read_clip(path, sample_rate):
    speech, rate = sf.read(path, dtype="float64")
    samples = 5 * sample_rate
    if rate != sample_rate or speech.ndim != 1 or len(speech) < samples:
        raise ValueError(f"{path}: нужна монофоническая запись от 5 секунд при {sample_rate} Гц")
    return speech[:samples]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Собрать одну смесь LibriSpeech и MCAS при 0 дБ.")
    parser.add_argument("owner", type=Path)
    parser.add_argument("other", type=Path)
    parser.add_argument("rir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rir-rate", type=int, required=True, help="Частота RIR в Гц")
    args = parser.parse_args()
    if args.rir_rate <= 0:
        parser.error("--rir-rate должна быть положительной")
    if args.owner.stem.split("-")[0] == args.other.stem.split("-")[0]:
        parser.error("Выбери реплики двух разных дикторов LibriSpeech")

    rate = args.rir_rate
    owner = read_clip(args.owner, rate)
    other = read_clip(args.other, rate)
    record = load_mcas_record(args.rir)
    mouth_id, mouth = next(iter(record["mic_to_mouth_source"].items()))
    far_id, far = next(iter(record["mic_to_ft_sound_source"].items()))

    # Свёртка идёт по времени, отдельно для каждого из семи микрофонов.
    owner_channels = fftconvolve(owner[None, :], mouth["rir"], axes=1)
    other_channels = fftconvolve(other[None, :], far["rir"], axes=1)
    length = max(owner_channels.shape[1], other_channels.shape[1])
    owner_channels = np.pad(owner_channels, ((0, 0), (0, length - owner_channels.shape[1])))
    other_channels = np.pad(other_channels, ((0, 0), (0, length - other_channels.shape[1])))

    # Для 0 дБ уравниваем энергии на канале 0 одним множителем для всех каналов.
    owner_norm = np.linalg.norm(owner_channels[0])
    other_norm = np.linalg.norm(other_channels[0])
    if owner_norm == 0 or other_norm == 0:
        raise ValueError("Для расчёта SNR оба голоса должны быть слышны на опорном канале")
    gain = owner_norm / other_norm
    other_channels *= gain
    mixture = owner_channels + other_channels
    snr = 20 * np.log10(owner_norm / np.linalg.norm(other_channels[0]))

    args.output.mkdir(parents=True, exist_ok=True)
    # SoundFile ожидает форму (отсчёты, каналы). FLOAT сохраняет уровни без клиппинга.
    for name, audio in (
        ("mixture", mixture.T),
        ("mixture_ref_mic", mixture[0]),
        ("owner_ref_mic", owner_channels[0]),
        ("owner_clean", owner),
    ):
        sf.write(args.output / f"{name}.wav", audio, rate, subtype="FLOAT")

    score = si_sdr(owner_channels[0], mixture[0])
    metadata = {
        "owner_file": str(args.owner),
        "other_file": str(args.other),
        "rir_file": str(args.rir),
        "mouth_id": mouth_id,
        "far_id": far_id,
        "sample_rate_hz": rate,
        "clip_samples": len(owner),
        "reference_channel": 0,
        "other_gain": float(gain),
        "snr_db": float(snr),
        "si_sdr_owner_ref_mic_db": score,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Смесь {mixture.shape}, SNR на канале 0: {snr:.3f} дБ, SI-SDR: {score:.3f} дБ")

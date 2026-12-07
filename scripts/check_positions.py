import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from delay_and_sum import delay_and_sum
from inspect_mcas import load_mcas_record
from make_demo_mix import read_clip
from metrics import si_sdr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнить позиции собеседника в одной сцене MCAS.")
    parser.add_argument("folder", type=Path, help="Папка с результатами пробной смеси")
    folder = parser.parse_args().folder

    scene = json.loads((folder / "metadata.json").read_text())
    beamformer = json.loads((folder / "delay_and_sum.json").read_text())
    rate = scene["sample_rate_hz"]
    mic = scene["reference_channel"]
    delays = beamformer["relative_delays_samples"]
    arrival = beamformer["clean_alignment_samples"]
    owner = read_clip(Path(scene["owner_file"]), rate)
    other = read_clip(Path(scene["other_file"]), rate)
    record = load_mcas_record(Path(scene["rir_file"]))
    mouth_rir = record["mic_to_mouth_source"][scene["mouth_id"]]["rir"]
    owner_channels = fftconvolve(owner[None, :], mouth_rir, axes=1)

    positions = []
    for source_id, source in record["mic_to_ft_sound_source"].items():
        other_channels = fftconvolve(other[None, :], source["rir"], axes=1)
        length = max(owner_channels.shape[1], other_channels.shape[1])
        target = np.pad(owner_channels, ((0, 0), (0, length - owner_channels.shape[1])))
        interference = np.pad(other_channels, ((0, 0), (0, length - other_channels.shape[1])))

        # При каждой позиции заново выставляем 0 дБ на опорном микрофоне.
        interference *= np.linalg.norm(target[mic]) / np.linalg.norm(interference[mic])
        baseline = target[mic] + interference[mic]

        # Сдвиг и усреднение линейны. Обрабатываем вклады отдельно,
        # чтобы измерить их уровни и после сложения получить выход для SI-SDR.
        target_das = delay_and_sum(target, delays)
        interference_das = delay_and_sum(interference, delays)
        processed = target_das + interference_das
        output_snr = 20 * np.log10(np.linalg.norm(target_das) / np.linalg.norm(interference_das))

        scores = {}
        for name, reference, interval in (
            ("owner_ref_mic", target[mic], slice(None)),
            ("owner_clean", owner, slice(arrival, arrival + len(owner))),
        ):
            before = si_sdr(reference, baseline[interval])
            after = si_sdr(reference, processed[interval])
            scores[name] = {"baseline_db": before, "delay_and_sum_db": after, "improvement_db": after - before}

        positions.append({
            "source_id": source_id,
            "distance_m": float(source["r"]),
            "azimuth_deg": float(np.degrees(source["theta"])),
            "elevation_deg": float(np.degrees(source["phi"])),
            "output_snr_db": float(output_snr),
            "si_sdr": scores,
        })

    result = {
        "scene": scene,
        "input_snr_db": 0.0,
        "relative_delays_samples": delays,
        "clean_alignment_samples": arrival,
        "positions": positions,
    }
    (folder / "position_sweep.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Проверено позиций: {len(positions)}")

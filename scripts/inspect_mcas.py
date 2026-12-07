import argparse
import pickle
from pathlib import Path

import numpy as np
from numpy._core.numeric import _frombuffer


class MCASUnpickler(pickle.Unpickler):
    # В файлах MCAS эти два объекта нужны для восстановления массивов NumPy.
    def find_class(self, module, name):
        if (module, name) == ("numpy.core.numeric", "_frombuffer"):
            return _frombuffer
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"Неизвестный объект в файле MCAS: {module}.{name}")


def load_mcas_record(path):
    with path.open("rb") as stream:
        return MCASUnpickler(stream).load()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Показать структуру одного файла MCAS.")
    parser.add_argument("path", type=Path, help="Путь к файлу .pkl")
    args = parser.parse_args()

    record = load_mcas_record(args.path)
    print(args.path.name)
    for key in (
        "mic_to_mouth_source",
        "mic_to_ft_sound_source",
        "mic_to_distractor_sound_source",
        "mic_to_noise_source",
    ):
        group = record[key]
        # У отклика первая ось — микрофоны, вторая — отсчёты.
        first_rir = next(iter(group.values()))["rir"]
        print(f"{key}: {len(group)} sources, first RIR shape {first_rir.shape}")

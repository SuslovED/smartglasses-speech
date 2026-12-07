import numpy as np


def si_sdr(reference, estimate):
    """Считает SI-SDR в дБ для двух выровненных сигналов без вычитания среднего."""
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if reference.shape != estimate.shape or reference.ndim != 1:
        raise ValueError("Нужны два одномерных сигнала одинаковой длины")
    if reference.size == 0:
        raise ValueError("Сигналы пустые")
    if not np.isfinite(reference).all() or not np.isfinite(estimate).all():
        raise ValueError("В сигналах есть NaN или бесконечность")

    reference_energy = np.dot(reference, reference)
    if reference_energy == 0 or not np.any(estimate):
        raise ValueError("SI-SDR не определена, если один из сигналов — тишина")

    # Подбираем общий множитель, чтобы эталон был ближе всего к выходу.
    scale = np.dot(estimate, reference) / reference_energy
    target = scale * reference
    residual = estimate - target
    # Сравниваем энергию масштабированного эталона и оставшейся ошибки.
    target_energy = np.dot(target, target)
    error_energy = np.dot(residual, residual)
    if target_energy == 0:
        return float("-inf")
    if error_energy == 0:
        return float("inf")

    return float(10 * (np.log10(target_energy) - np.log10(error_energy)))

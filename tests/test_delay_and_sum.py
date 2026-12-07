import numpy as np

from scripts.delay_and_sum import delay_and_sum, estimate_delays


def test_fractional_delays_and_alignment():
    time = np.arange(256)
    delays = np.array([0, 2.4, -1.7])
    # Центры гладких импульсов сдвинуты на заранее известное число отсчётов.
    channels = np.exp(-0.5 * ((time - 100 - delays[:, None]) / 3) ** 2)

    estimated = estimate_delays(channels, reference_channel=0, arrival=100)
    np.testing.assert_allclose(estimated, delays, atol=0.02)

    aligned_average = delay_and_sum(channels, estimated)
    np.testing.assert_allclose(aligned_average, channels[0], atol=0.002)

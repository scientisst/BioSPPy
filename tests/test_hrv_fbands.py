import unittest

import numpy as np

from biosppy.signals import hrv


# HF band for infants and children, who breathe faster than adults (Shaffer &
# Ginsberg, 2017, doi: 10.3389/fpubh.2017.00258); LF is extended to meet it
INFANT_FBANDS = {'lf': [0.04, 0.24], 'hf': [0.24, 1.04]}


def infant_rri():
    """RR-intervals (ms) around 420 ms with a 10 ms oscillation at 0.1 Hz and
    a 5 ms respiratory oscillation at 0.6 Hz (36 breaths per minute)."""
    rri, t = [], 0.
    while t < 300:
        rri.append(420 + 10 * np.sin(2 * np.pi * 0.1 * t)
                   + 5 * np.sin(2 * np.pi * 0.6 * t))
        t += rri[-1] / 1000.
    return np.array(rri)


class TestFrequencyBands(unittest.TestCase):

    def test_custom_bands(self):
        out = hrv.hrv_frequencydomain(infant_rri(), fbands=INFANT_FBANDS,
                                      detrend_rri=False)

        # power of a sine wave: amplitude ** 2 / 2
        np.testing.assert_allclose(out['lf_pwr'], 50., rtol=0.05)
        np.testing.assert_allclose(out['hf_pwr'], 12.5, rtol=0.2)
        np.testing.assert_allclose(out['hf_peak'], 0.6, atol=0.02)
        self.assertNotIn('vhf_pwr', out.keys())

    def test_custom_bands_hrv(self):
        out = hrv.hrv(rri=infant_rri(), fbands=INFANT_FBANDS, show=False)
        np.testing.assert_allclose(out['hf_peak'], 0.6, atol=0.02)
        self.assertAlmostEqual(out['lf_hf'], out['lf_pwr'] / out['hf_pwr'])

    def test_no_lf_band(self):
        out = hrv.hrv_frequencydomain(infant_rri(), detrend_rri=False,
                                      fbands={'hf': [0.24, 1.04]})
        np.testing.assert_allclose(out['hf_peak'], 0.6, atol=0.02)
        self.assertNotIn('lf_hf', out.keys())


if __name__ == '__main__':
    unittest.main()

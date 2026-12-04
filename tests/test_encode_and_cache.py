"""Unit tests for the FDTD -> dataset encoding (order indexing, phase sign, wrapping)
and for the FDTD cache-key construction.

Run:  python -m unittest discover -s c:\\holo\\tests -v
No solver is needed; the tests use synthetic Jones matrices.
Note: the cache key is built inline in experiments/fdtd_batch.py::main, so
test_cache_key_* re-implement the identical expression; if that line changes, update _key().
"""
import hashlib
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from fdtd_encode import encode  # noqa: E402

RULE = {"off": 0, "g": 0, "layout": "T=[[0,1],[2,3]]", "conj": False, "pol": "AtA", "order": "sc", "neg": False}


def _d(phis):
    """phis: {wavelength_nm: phase}. Row index follows fdtd_encode (wl//10-52+off); T = exp(i*phi)*I."""
    d = np.zeros((40, 16), dtype=complex)
    for wl, ph in phis.items():
        z = np.exp(1j * ph)
        d[wl // 10 - 52, 0:4] = [z, 0, 0, z]
    return d


def _vec(phis, **kw):
    r = dict(RULE)
    r.update(kw)
    return encode(_d(phis), r)


class TestEncode(unittest.TestCase):
    def test_output_shape_and_wavelength_major_order(self):
        phis = {530: 0.3, 670: -1.1, 800: 2.0}
        v, ph, amp = _vec(phis)
        self.assertEqual(v.shape, (60,))
        self.assertEqual(ph.shape, (30,))
        for w, wl in enumerate((530, 670, 800)):
            for i in range(10):
                k = w * 10 + i
                self.assertAlmostEqual(ph[k], phis[wl], places=9)
                # order "sc": (sin, cos) of the phase, stored as x/2+0.5
                self.assertAlmostEqual(v[2 * k], np.sin(phis[wl]) / 2 + 0.5, places=9)
                self.assertAlmostEqual(v[2 * k + 1], np.cos(phis[wl]) / 2 + 0.5, places=9)

    def test_phase_sign_conj_and_neg(self):
        phis = {530: 0.7, 670: 0.7, 800: 0.7}
        _, ph0, _ = _vec(phis)
        _, ph_c, _ = _vec(phis, conj=True)
        _, ph_n, _ = _vec(phis, neg=True)
        np.testing.assert_allclose(ph_c, -ph0, atol=1e-9)
        np.testing.assert_allclose(ph_n, -ph0, atol=1e-9)

    def test_order_cs_swaps_channels(self):
        phis = {530: 0.9, 670: 0.9, 800: 0.9}
        a, _, _ = _vec(phis, order="sc")
        b, _, _ = _vec(phis, order="cs")
        np.testing.assert_allclose(a[0::2], b[1::2], atol=1e-12)
        np.testing.assert_allclose(a[1::2], b[0::2], atol=1e-12)

    def test_phase_wrapping_is_2pi_periodic(self):
        a, _, _ = _vec({530: 0.4, 670: 0.4, 800: 0.4})
        b, _, _ = _vec({530: 0.4 + 2 * np.pi, 670: 0.4 - 2 * np.pi, 800: 0.4 + 4 * np.pi})
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_wavelength_rows_are_not_interchanged(self):
        # only the 670 nm row carries a phase; other rows are zero -> phase of angle(0)=0
        _, ph, amp = _vec({670: 1.0})
        self.assertTrue(np.allclose(ph[10:20], 1.0))
        self.assertTrue(np.allclose(amp[10:20], 1.0))
        self.assertTrue(np.allclose(amp[:10], 0.0))
        self.assertTrue(np.allclose(amp[20:], 0.0))

    def test_encoded_values_in_unit_interval(self):
        rng = np.random.RandomState(0)
        phis = {wl: rng.uniform(-np.pi, np.pi) for wl in (530, 670, 800)}
        v, _, _ = _vec(phis)
        self.assertTrue(np.all(v >= 0) and np.all(v <= 1))


def _key(bits, cfg):
    return hashlib.sha1((bits + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:16]


class TestCacheKey(unittest.TestCase):
    CFG = {"mesh": 8, "reduced": True, "template": "abcdef0123"}

    def test_key_changes_with_one_bit(self):
        b = "0" * 36
        keys = {_key(b, self.CFG)}
        for i in range(36):
            bb = b[:i] + "1" + b[i + 1:]
            keys.add(_key(bb, self.CFG))
        self.assertEqual(len(keys), 37)

    def test_key_changes_with_solver_config_and_template(self):
        b = "01" * 18
        k0 = _key(b, self.CFG)
        self.assertNotEqual(k0, _key(b, dict(self.CFG, mesh=6)))
        self.assertNotEqual(k0, _key(b, dict(self.CFG, reduced=False)))
        self.assertNotEqual(k0, _key(b, dict(self.CFG, template="ffffffffff")))

    def test_key_is_deterministic_and_dict_order_invariant(self):
        b = "10" * 18
        self.assertEqual(_key(b, self.CFG), _key(b, dict(reversed(list(self.CFG.items())))))


if __name__ == "__main__":
    unittest.main()

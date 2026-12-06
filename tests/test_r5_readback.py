"""Manufactured assessment census and interaction including a technical truncation."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/r5a"))
from readback import effects
from study import cells


def test_paired_effect_sign_and_denominators():
    rates = {}
    for size, seed, m in cells():
        for bank, n in [("IID", 200), ("adaptive", 100)]:
            a = np.full(n, "goal", dtype="U12")
            a[::2] = "save"
            a[0] = "truncated"
            if size == 1500 and m == "iql":
                a[1] = "interception"
            rates[size, seed, m, bank] = a
    report = effects(rates)
    np.testing.assert_allclose(
        report["IID"]["prevention"]["interaction"]["pp"], 100 / 199
    )
    np.testing.assert_allclose(report["IID"]["interception"]["interaction"]["pp"], 0.5)
    assert report["adaptive"]["prevention"]["bc"]["conditional_ci"] == [0, 0]

"""Static deployment and synthetic ledger checks. No environment construction."""
import numpy as np
import pandas as pd
import pytest
import evaluate as ev
from verify import interval, outcomes
from football_rl.qa.m4 import deployment_inputs


def test_authorization_and_static_inference(monkeypatch):
    monkeypatch.setattr(ev.FootballEnv, "__init__", lambda *a, **kw: pytest.fail("unexpected construction"))
    ev.main([])
    with pytest.raises(ValueError, match="authentication"):
        ev.main(["--authorize-final", "--set-sha256", "invalid"])
    # The original one-time deployment requires private aliases. Authenticate all
    # recorded input bytes (including any originals present) before static loads.
    assert deployment_inputs(ev.ROOT) == 14
    assert all(ev.BANKS[k] == v for k, v in ev.BANK.items())
    for name in ev.NAMES:
        first, second = ev.policy(name), ev.policy(name)
        for obs in (np.zeros(14, "f4"), np.linspace(-1, 1, 14, dtype="f4")):
            np.testing.assert_array_equal(first(obs), second(obs))


def test_synthetic_denominators_and_pairing():
    rows = pd.DataFrame(dict(outcome=["goal","save","interception","miss","truncated"],
                             shot=[True,True,False,True,False], truncated=[False]*4+[True],
                             steps=[10]*5, base_reward=[-1,1,1,1,0]))
    result = outcomes(rows)
    assert result["prevention"] == .75 and result["conditional_save"] == 1/3
    assert result["mean_return"] == .5 and result["resolved"] == 4
    delta = pd.Series(np.tile([0.,1.],500), index=range(920000000,920001000))
    assert interval(delta,"iid") == dict(delta_pp=50., lower95_pp=50., upper95_pp=50.)

"""Manufactured tied-return, Q-tie and duplicate-command census without any reset."""

from rank import summarize


def test_six_pairs():
    row = dict(
        sid=1,
        phase="flight",
        opponent="direct",
        projected=[[1, 0], [1, 0], [0, 1], [0, -1]],
        returns={"greedy": [1, 1, 1, -1]},
        q={"test": [0.5, 0.5, 0.4, 0.4]},
    )
    (result,) = summarize([row])
    assert result["counts"] == dict(
        projected_duplicate=1, return_tie=2, concordant=2, q_tie=1
    )
    assert result["ci"] == [1, 1] and result["informative_pairs"] == 2

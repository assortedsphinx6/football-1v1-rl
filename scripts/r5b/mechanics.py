"""Manufactured identity, sampler and isolation checks. No simulator access."""

from core import *
from fit import check_controls
from football_rl.env import FootballEnv
from unittest.mock import patch


def main():
    spec = design(2105500000)[1]
    g = torch.Generator().manual_seed(7)

    def data():
        return dict(
            obs=torch.rand(128, 14, generator=g),
            action=torch.rand(128, 2, generator=g) * 2 - 1,
            next_obs=torch.rand(128, 14, generator=g),
            terminated=torch.rand(128, generator=g) > 0.8,
            reward=torch.zeros(128),
        )

    with patch.object(FootballEnv, "__init__", side_effect=AssertionError("env")):
        native, identical, other = [model_for(spec) for _ in range(3)]
        for _ in range(3):
            b = data()
            native.update(b)
            actor_only_update(identical, b, b)
            actor_only_update(other, b, data())
        require(
            ol.tensor_hash(native) == ol.tensor_hash(identical),
            "native full model parity",
        )
        for module in ("value", "targets", "critics"):
            require(
                ol.tensor_hash(getattr(native, module))
                == ol.tensor_hash(getattr(other, module)),
                module,
            )
        require(
            ol.tensor_hash(native.actor) != ol.tensor_hash(other.actor),
            "actor-only treatment",
        )
        require(
            native.counters() == other.counters() == identical.counters(),
            "optimizer counts",
        )
        d = inputs()
        gates = coverage_gate(d)
        sampler = Sampler(d, "phase")
        idx = sampler.draw(np.random.default_rng(9))
        require(
            d["obs"][idx, 12].sum() == 64 and not np.any(d["split"][idx]),
            "phase allocation",
        )
        require(np.isclose(gates["phase"]["flight_mass"], 0.5), "actor mass")
        for arm in ("mixed", "competent", "episode"):
            v = list(gates[arm]["episode_mass"].values())
            require(np.allclose(v, 1 / len(v)), "equal episode weighting")
        broken = {**d, "reward": d["reward"] * 0}
        try:
            coverage_gate(broken)
        except ValueError:
            pass
        else:
            raise AssertionError("coverage gate accepted absent reward")
    print(
        "Native model parity; actor-only critic/value/target parity; fixed 64/64 batch; episode masses; failed-coverage rejection passed."
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()

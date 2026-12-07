"""Planning arithmetic. Rates below are scenario assumptions, never measurements."""

import json
from pathlib import Path


def estimate():
    # (operation, unit, single-host planning rate/unit per second, A count, B count).
    # Collection stays together. Versions and assessment populations stay paired.
    schedule = [
        ("collection both versions", "episodes", 16, 4200, 0),
        ("freeze four views and verify coverage", "views", 1 / 40, 4, 0),
        ("SAC V1", "training transitions", 203.1, 409600, 409600),
        ("SAC V2", "training transitions", 150, 409600, 409600),
        ("PPO V1", "training transitions", 1600, 409600, 409600),
        ("PPO V2", "training transitions", 1200, 409600, 409600),
        ("improved prefit", "minibatches", 160, 16000, 16000),
        ("BC", "5000-batch fits", 1 / 18, 8, 4),
        ("IQL", "5000-batch fits", 1 / 43, 8, 4),
        ("V1 endpoints IID and held", "encounters", 50, 37 * 512, 36 * 512),
        ("V2 static IID endpoints", "encounters", 40, 37 * 256, 36 * 256),
        ("V2 risk held-out endpoints", "encounters", 8, 37 * 256, 36 * 256),
        ("V1 paired diagnostics", "encounters", 50, 2560, 2560),
        ("V2 static paired diagnostics", "encounters", 40, 2560, 2560),
        ("V1 LA", "encounters", 50, 1024, 1024),
        ("V2 static LA", "encounters", 40, 1024, 1024),
        ("native checkpoint save/reload", "snapshots", 1 / 3, 80 + 16, 80 + 8),
        ("endpoint and source verification", "actor/reference bundles", 1 / 6, 37, 36),
    ]
    rows = [
        dict(
            stage=n,
            unit=u,
            assumed_rate_per_s=r,
            A_units=a,
            B_units=b,
            A_s=a / r,
            B_s=b / r,
        )
        for n, u, r, a, b in schedule
    ]
    # Reserve 10 minutes total for transport/staging, separate from independent
    # endpoint byte verification. No bytes are approved for transport.
    shared = sum(x["A_s"] for x in rows[:2])
    work = [sum(x[k + "_s"] for x in rows[2:]) for k in ("A", "B")]
    risk = [x for x in rows if x["stage"] == "V2 risk held-out endpoints"][0]
    assess = sum(x["A_units"] + x["B_units"] for x in rows if x["unit"] == "encounters")
    assert (
        assess == 89088
        and sum(
            x["A_units"] + x["B_units"]
            for x in rows
            if x["unit"] == "training transitions"
        )
        == 3276800
    )
    return dict(
        schema="football-final-capacity-scenario/v1",
        status="conditional estimates; zero measured final rates",
        stages=rows,
        shared_collection_freeze_s=shared,
        parallel_lane_s=dict(A=work[0], B=work[1]),
        transfer_staging_allowance_s=600,
        margin_fraction=0.50,
        one_host_seconds_with_margin=1.5 * (shared + sum(work)),
        two_equal_hosts_seconds_with_margin=1.5 * (shared + 600 + max(work)),
        two_hosts_B_half_speed_seconds_with_margin=1.5
        * (shared + 600 + max(work[0], 2 * work[1])),
        risk_episodes=risk["A_units"] + risk["B_units"],
        risk_if_only_2_eps_per_s_extra_worker_s=18688 * (1 / 2 - 1 / 8),
        worker_seconds_throughput_includes_native_online_updates=True,
        slot_frozen=False,
    )


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2, sort_keys=True))

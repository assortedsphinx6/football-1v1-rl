"""Endpoint-law checks against deterministic quantile integration and archived shots."""

from pathlib import Path
import gzip
import hashlib
import json
import math
import subprocess
import numpy as np
from football_rl.research.strategic_forecast import (
    endpoint_probability,
    angular_nodes,
    z_quantile,
)

PIN = "4c8f21500926b98dcab0f3796c65e5d0d8025ea0"


def analyze():
    raw = gzip.decompress(
        subprocess.check_output(
            ["git", "show", PIN + ":results/r3/empirical/b/assessment.jsonl.gz"]
        )
    )
    assert (
        hashlib.sha256(raw).hexdigest()
        == "9de7c9ffe8dadef06c58a48e01a294be49505b32605c17b874d520a4560505f1"
    )
    z = angular_nodes(16384)

    def fixture(by, d, target):
        sig = math.radians(4)
        theta = math.atan2(target - by, d)
        ends = by + d * np.tan(theta + sig * z)
        p = endpoint_probability(by, d, target, 4, 3.66)
        error = abs(p - float((abs(ends) < 3.66).mean()))
        assert error <= 1 / len(z) + 1e-12
        return dict(
            depth=d,
            bearing_deg=math.degrees(theta),
            p_mouth=p,
            sd_endpoint_m=float(ends.std()),
            central95_width_m=d
            * (
                math.tan(theta + sig * z_quantile(0.975))
                - math.tan(theta + sig * z_quantile(0.025))
            ),
            abs_numerical_error=error,
        )

    fixtures = [
        fixture(-d * math.tan(math.radians(b)), d, 0.0)
        for d in (8, 12, 14)
        for b in (0, 25)
    ]
    fixtures += [fixture(0.0, 10.0, 3.4), fixture(0.0, 10.0, -3.4)]
    rows = [json.loads(l) for l in raw.splitlines()]
    by_group = {}
    for r in rows:
        if r["sigma_degrees"] != 4 or not r["shot"]:
            continue
        x, y = r["release"]["origin"]
        f = fixture(y, 25 - x, r["release"]["intended_y"])
        by_group.setdefault(r["timing"], []).append((f, r))
    stats = {}
    for k, v in by_group.items():
        stats[k] = dict(
            releases=len(v),
            mean_analytical=np.mean([f["p_mouth"] for f, r in v]),
            observed_on_target=np.mean([r["on_target"] for f, r in v]),
            max_quadrature_error=max(f["abs_numerical_error"] for f, r in v),
            mean_endpoint_sd_m=np.mean([f["sd_endpoint_m"] for f, r in v]),
            natural_misses=sum(r["detail"] == "natural_miss" for _, r in v),
            off_target_contact=sum(r["detail"] == "off_target_contact" for _, r in v),
            on_target_saves=sum(r["detail"] == "on_target_save" for _, r in v),
        )
    return dict(
        source=PIN,
        quadrature_nodes=len(z),
        known_intention_fixtures=fixtures,
        archived_release_groups=stats,
    )


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))

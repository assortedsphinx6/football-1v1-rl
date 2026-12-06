"""Mathematical E2 likelihood and sign-sensitive PPO clipping witnesses. No agent or env."""

import json
import numpy as np


def conditional(mu, sd, previous_mu, previous_sd, previous_latent, starts, rho):
    prev_noise = (previous_latent - previous_mu) / previous_sd
    mean = mu + rho * sd * prev_noise * (~starts[:, None])
    scale = sd * np.where(starts, 1.0, np.sqrt(1 - rho**2))[:, None]
    return mean, scale


def normal_log_density(u, m, s):
    return -0.5 * ((u - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)


def log_jac(u):
    return 2 * (np.log(2.0) - u - np.logaddexp(0.0, -2 * u))


def validate():
    # The observation and submitted-action history are held fixed across parameter settings.
    rng = np.random.default_rng(814)
    n = 8
    u = rng.normal(size=(n, 2))
    mu = rng.normal(size=(n, 2))
    sd = np.exp(rng.normal(scale=0.25, size=(n, 2)))
    new_mu = mu + 0.13 * rng.normal(size=mu.shape)
    new_sd = sd * np.exp(0.1 * rng.normal(size=sd.shape))
    starts = np.isin(np.arange(n), [0, 3, 6])
    prev = lambda x: np.roll(x, 1, axis=0)
    errors = {}
    for rho in (0.0, 0.9):
        old = conditional(mu, sd, prev(mu), prev(sd), prev(u), starts, rho)
        new = conditional(
            new_mu, new_sd, prev(new_mu), prev(new_sd), prev(u), starts, rho
        )
        logs = [
            (normal_log_density(u, *params) - log_jac(u)).sum(axis=1)
            for params in (old, new)
        ]
        order = rng.permutation(n)
        packed = [x[order] for x in (mu, sd, prev(mu), prev(sd), prev(u), starts)]
        shuffled = conditional(*packed, rho)
        result = (normal_log_density(u[order], *shuffled) - log_jac(u[order])).sum(
            axis=1
        )
        np.testing.assert_array_equal(result, logs[0][order])
        assert np.all(np.exp(logs[0] - logs[0]) == 1.0)
        independent = (normal_log_density(u, mu, sd) - log_jac(u)).sum(axis=1)
        np.testing.assert_array_equal(logs[0][starts], independent[starts])
        if rho == 0.0:
            np.testing.assert_array_equal(logs[0], independent)
        # Explicit joint probability of the standardized Gaussian path; contiguous episodes factor.
        full = 0.0
        for ep in np.split(np.arange(n), np.flatnonzero(starts)[1:]):
            lag = np.abs(ep[:, None] - ep[None, :])
            cov = rho**lag
            z = (u[ep] - mu[ep]) / sd[ep]
            sign, ld = np.linalg.slogdet(cov)
            assert sign == 1
            full += (
                -0.5 * np.sum(z * np.linalg.solve(cov, z))
                - ld
                - len(ep) * np.log(2 * np.pi)
                - np.log(sd[ep]).sum()
                - log_jac(u[ep]).sum()
            )
        err = abs(full - logs[0].sum())
        assert err < 1e-12
        old_m, old_s = old
        new_m, new_s = new
        kl = (
            np.log(new_s / old_s)
            + (old_s**2 + (old_m - new_m) ** 2) / (2 * new_s**2)
            - 0.5
        ).sum(axis=1)
        # Same-action transform Jacobians cancel in the ratio and KL.
        np.testing.assert_allclose(
            logs[1] - logs[0],
            (normal_log_density(u, *new) - normal_log_density(u, *old)).sum(axis=1),
            atol=1e-13,
        )
        nodes, weights = np.polynomial.hermite.hermgauss(64)
        sample = old_m[:, :, None] + np.sqrt(2) * old_s[:, :, None] * nodes
        integrate = (
            (
                normal_log_density(sample, old_m[:, :, None], old_s[:, :, None])
                - normal_log_density(sample, new_m[:, :, None], new_s[:, :, None])
            )
            @ weights
            / np.sqrt(np.pi)
        )
        kl_error = float(abs(integrate.sum(axis=1) - kl).max())
        assert kl_error < 1e-13
        entropy = (
            0.5 * np.log(2 * np.pi * np.e * old_s**2)
            + log_jac(sample) @ weights / np.sqrt(np.pi)
        ).sum(axis=1)
        assert np.isfinite(entropy).all()
        errors[str(rho)] = dict(
            joint_log_density_abs_error=float(err),
            conditional_kl_max_abs_error=kl_error,
            conditional_entropy_nats=entropy.tolist(),
        )
    r = np.array([1.08, 0.92])
    clipped = lambda a: ((a > 0) & (r > 1.05)) | ((a < 0) & (r < 0.95))
    active = [
        float(clipped(a).mean()) for a in (np.array([1.0, -1.0]), np.array([-1.0, 1.0]))
    ]
    assert active == [1.0, 0.0]
    return dict(
        e2_conditional_checks=errors,
        unsigned_crossing_fraction=float(np.mean(abs(r - 1) > 0.05)),
        active_fraction_by_advantage_assignment=active,
        optimizer_updates=0,
        rollouts=0,
    )


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))

import numpy as np
import pandas as pd
from scipy import stats

from varbt.models import (empirical_var_es, normal_var_es, t_var_es, fit_garch_t,
                          garch_filter, historical_simulation)


def test_normal_var_es_known_values():
    var, es = normal_var_es(0.0, 1.0, 0.975)
    assert abs(var - 1.959964) < 1e-5
    assert abs(es - 2.337803) < 1e-5


def test_t_es_matches_numerical_integral():
    nu, a = 5.0, 0.975
    var, es = t_var_es(0.0, 1.0, nu, a)
    xs = np.linspace(var, 200, 400001)
    num = np.trapezoid(xs * stats.t.pdf(xs, nu), xs) / (1 - a)
    assert abs(es - num) < 1e-3


def test_t_tends_to_normal():
    assert abs(t_var_es(0, 1, 1e6, 0.99)[0] - normal_var_es(0, 1, 0.99)[0]) < 1e-3


def test_empirical_es_above_var():
    x = np.random.default_rng(1).standard_normal(100_000)
    var, es = empirical_var_es(x, 0.975)
    assert abs(var - 1.96) < 0.03 and abs(es - 2.338) < 0.03


def test_garch_recovers_parameters():
    rng = np.random.default_rng(3)
    om, a, b, nu, n = 0.02, 0.08, 0.9, 6.0, 6000
    s = np.sqrt((nu - 2) / nu)
    x = np.empty(n); v = om / (1 - a - b)
    for t in range(n):
        x[t] = np.sqrt(v) * s * rng.standard_t(nu)
        v = om + a * x[t] ** 2 + b * v
    mu, om_h, a_h, b_h, nu_h = fit_garch_t(x)
    assert abs(a_h - a) < 0.03 and abs(b_h - b) < 0.04 and abs(nu_h - nu) < 2.0
    assert len(garch_filter(x, mu, om_h, a_h, b_h)) == n + 1


def test_hs_uses_only_past_data():
    r = pd.Series(np.r_[np.zeros(500), -50.0], index=pd.bdate_range("2020-01-01", periods=501))
    f = historical_simulation(r, window=500)
    assert f.table["VaR99"].iloc[0] == 0.0  # the -50 day is not in its own window

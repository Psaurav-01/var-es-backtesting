import numpy as np
import pandas as pd

from varbt.backtest import (kupiec_pof, christoffersen, traffic_light,
                            acerbi_szekely_z2, quantile_loss)


def test_kupiec_zero_when_rate_exact():
    hits = np.r_[np.ones(10), np.zeros(990)]
    lr, p = kupiec_pof(hits, 0.01)
    assert lr < 1e-9 and p > 0.99


def test_kupiec_rejects_too_many():
    hits = np.r_[np.ones(30), np.zeros(970)]
    assert kupiec_pof(hits, 0.01)[1] < 0.001


def test_christoffersen_detects_clustering():
    h = np.zeros(1000); h[100:110] = 1           # 10 breaches in a row
    spread = np.zeros(1000); spread[::100] = 1   # 10 breaches spread out
    assert christoffersen(h, 0.01)["p_ind"] < 0.001
    assert christoffersen(spread, 0.01)["p_ind"] > 0.3


def test_traffic_light_zones():
    hits = pd.Series(np.r_[np.zeros(240), np.ones(10)])
    assert traffic_light(hits)["zone"].iloc[-1] == "red"


def test_z2_zero_on_average_when_model_true():
    rng = np.random.default_rng(0)
    T = 200_000
    L = rng.standard_normal(T)
    z = acerbi_szekely_z2(L, np.full(T, 1.959964), np.full(T, 2.337803))
    assert abs(z) < 0.03


def test_quantile_loss_minimised_at_true_quantile():
    L = np.random.default_rng(2).standard_normal(200_000)
    vals = [quantile_loss(L, np.full(L.size, q), 0.99) for q in (2.0, 2.326, 2.7)]
    assert vals[1] < vals[0] and vals[1] < vals[2]

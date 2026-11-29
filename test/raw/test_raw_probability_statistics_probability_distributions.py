import math

import forge.raw.probability_statistics.probability_distributions as dist


def test_bernoulli_pmf_success():
    assert dist.bernoulli_pmf(1, 0.7) == 0.7


def test_bernoulli_pmf_failure():
    assert math.isclose(dist.bernoulli_pmf(0, 0.7), 0.3)


def test_bernoulli_pmf_fair_coin():
    assert dist.bernoulli_pmf(1, 0.5) == 0.5
    assert dist.bernoulli_pmf(0, 0.5) == 0.5


def test_bernoulli_pmf_certain_success():
    assert dist.bernoulli_pmf(1, 1.0) == 1.0
    assert dist.bernoulli_pmf(0, 1.0) == 0.0


def test_bernoulli_pmf_certain_failure():
    assert dist.bernoulli_pmf(1, 0.0) == 0.0
    assert dist.bernoulli_pmf(0, 0.0) == 1.0


def test_bernoulli_pmf_formula():
    p = 0.3
    assert math.isclose(dist.bernoulli_pmf(1, p), p**1 * (1 - p)**(1 - 1))
    assert math.isclose(dist.bernoulli_pmf(0, p), p**0 * (1 - p)**(1 - 0))


def test_bernoulli_pmf_sums_to_one():
    p = 0.42
    assert math.isclose(dist.bernoulli_pmf(0, p) + dist.bernoulli_pmf(1, p), 1.0)

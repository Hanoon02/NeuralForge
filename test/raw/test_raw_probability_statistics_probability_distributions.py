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


def test_binomial_pmf_known_value():
    assert math.isclose(dist.binomial_pmf(2, 4, 0.5), 0.375)


def test_binomial_pmf_zero_successes():
    assert math.isclose(dist.binomial_pmf(0, 3, 0.2), 0.8**3)


def test_binomial_pmf_all_successes():
    assert math.isclose(dist.binomial_pmf(3, 3, 0.2), 0.2**3)


def test_binomial_pmf_formula():
    k = 2
    n = 5
    p = 0.3
    expected = math.comb(n, k) * p**k * (1 - p)**(n - k)
    assert math.isclose(dist.binomial_pmf(k, n, p), expected)


def test_binomial_pmf_sums_to_one():
    n = 4
    p = 0.35
    total_probability = sum(dist.binomial_pmf(k, n, p) for k in range(n + 1))
    assert math.isclose(total_probability, 1.0)

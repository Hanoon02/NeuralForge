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


def test_categorical_pmf_lookup():
    probabilities = [0.1, 0.6, 0.3]
    assert dist.categorical_pmf(0, probabilities) == 0.1
    assert dist.categorical_pmf(1, probabilities) == 0.6
    assert dist.categorical_pmf(2, probabilities) == 0.3


def test_categorical_pmf_uniform():
    probabilities = [0.25, 0.25, 0.25, 0.25]
    assert dist.categorical_pmf(0, probabilities) == 0.25
    assert dist.categorical_pmf(3, probabilities) == 0.25


def test_categorical_pmf_two_classes_matches_bernoulli():
    p = 0.7
    probabilities = [1 - p, p]
    assert math.isclose(dist.categorical_pmf(1, probabilities), dist.bernoulli_pmf(1, p))
    assert math.isclose(dist.categorical_pmf(0, probabilities), dist.bernoulli_pmf(0, p))


def test_categorical_pmf_sums_to_one():
    probabilities = [0.2, 0.5, 0.3]
    total_probability = sum(
        dist.categorical_pmf(x, probabilities) for x in range(len(probabilities))
    )
    assert math.isclose(total_probability, 1.0)


def test_uniform_pdf_inside_interval():
    assert math.isclose(dist.uniform_pdf(0.5, 0.0, 1.0), 1.0)
    assert math.isclose(dist.uniform_pdf(3.0, 2.0, 6.0), 0.25)


def test_uniform_pdf_endpoints():
    assert math.isclose(dist.uniform_pdf(2.0, 2.0, 5.0), 1 / 3)
    assert math.isclose(dist.uniform_pdf(5.0, 2.0, 5.0), 1 / 3)


def test_uniform_pdf_outside_interval():
    assert dist.uniform_pdf(-1.0, 0.0, 1.0) == 0.0
    assert dist.uniform_pdf(2.0, 0.0, 1.0) == 0.0


def test_uniform_pdf_formula():
    a, b = -2.0, 3.0
    x = 1.0
    assert math.isclose(dist.uniform_pdf(x, a, b), 1 / (b - a))


def test_uniform_pdf_integrates_to_one():
    a, b = 1.0, 4.0
    assert math.isclose(dist.uniform_pdf((a + b) / 2, a, b) * (b - a), 1.0)


def test_gaussian_pdf_standard_normal_at_mean():
    assert math.isclose(dist.gaussian_pdf(0.0, 0.0, 1.0), 1 / math.sqrt(2 * math.pi))


def test_gaussian_pdf_peak_at_mean():
    mean, std = 2.0, 1.5
    peak = dist.gaussian_pdf(mean, mean, std)
    assert peak > dist.gaussian_pdf(mean + std, mean, std)
    assert peak > dist.gaussian_pdf(mean - std, mean, std)


def test_gaussian_pdf_symmetric():
    mean, std = 1.0, 2.0
    assert math.isclose(
        dist.gaussian_pdf(mean + 1.5, mean, std),
        dist.gaussian_pdf(mean - 1.5, mean, std),
    )


def test_gaussian_pdf_formula():
    x, mean, std = 1.0, 0.0, 2.0
    expected = 1 / (std * math.sqrt(2 * math.pi)) * math.exp(-(x - mean) ** 2 / (2 * std ** 2))
    assert math.isclose(dist.gaussian_pdf(x, mean, std), expected)


def test_gaussian_pdf_positive():
    assert dist.gaussian_pdf(-10.0, 0.0, 1.0) > 0.0
    assert dist.gaussian_pdf(10.0, 0.0, 1.0) > 0.0


def test_gaussian_cdf_at_mean():
    assert math.isclose(dist.gaussian_cdf(0.0, 0.0, 1.0), 0.5)
    assert math.isclose(dist.gaussian_cdf(3.0, 3.0, 2.0), 0.5)


def test_gaussian_cdf_known_values():
    assert math.isclose(dist.gaussian_cdf(1.0, 0.0, 1.0), 0.8413447460685429, rel_tol=1e-6)
    assert math.isclose(dist.gaussian_cdf(-1.0, 0.0, 1.0), 0.15865525393145707, rel_tol=1e-6)


def test_gaussian_cdf_symmetry():
    mean, std = 2.0, 1.5
    delta = 1.0
    assert math.isclose(
        dist.gaussian_cdf(mean - delta, mean, std),
        1 - dist.gaussian_cdf(mean + delta, mean, std),
    )


def test_gaussian_cdf_monotonic():
    mean, std = 0.0, 1.0
    assert dist.gaussian_cdf(-1.0, mean, std) < dist.gaussian_cdf(0.0, mean, std)
    assert dist.gaussian_cdf(0.0, mean, std) < dist.gaussian_cdf(1.0, mean, std)


def test_gaussian_cdf_tails():
    assert dist.gaussian_cdf(-10.0, 0.0, 1.0) < 1e-10
    assert dist.gaussian_cdf(10.0, 0.0, 1.0) > 1 - 1e-10


def test_gaussian_cdf_formula():
    x, mean, std = 1.5, 0.5, 2.0
    expected = 0.5 * (1 + math.erf((x - mean) / (std * math.sqrt(2))))
    assert math.isclose(dist.gaussian_cdf(x, mean, std), expected)

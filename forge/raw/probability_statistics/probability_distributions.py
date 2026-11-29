# Core distributions in ML: Bernoulli/Binomial, Categorical, Gaussian (uni- and multi-variate), sampling.
# TODO: binomial_pmf(k, n, p) - Probability of k successes in n trials.
# TODO: categorical_pmf(x, probabilities) - Probability mass of a categorical outcome.
# TODO: uniform_pdf(x, a, b) - Uniform density on [a, b].
# TODO: gaussian_pdf(x, mean, std) - Univariate Gaussian density.
# TODO: gaussian_cdf(x, mean, std) - Univariate Gaussian CDF (via numerical approximation is fine).
# TODO: multivariate_gaussian_pdf(x, mean, covariance) - Multivariate Gaussian density.
# TODO: calculate_expectation(values, probabilities) - Discrete expectation.
# TODO: calculate_distribution_variance(values, probabilities) - Discrete variance.
# TODO: sample_bernoulli(p, n) - Bernoulli samples.
# TODO: sample_categorical(probabilities, n) - Categorical samples.
# TODO: sample_uniform(a, b, size) - Uniform samples.
# TODO: sample_gaussian(mean, std, size) - Univariate Gaussian samples.
# TODO: empirical_distribution(samples) - Empirical distribution from observations.

'''
PMF - a mathematical function that gives us the possibility of each value of X. PDF is a continuous version of PMF.
'''


'''
Bernoulli Distribution - a distribution that models the probability of a binary outcome, its either 0 or 1.
PMF is P(X = x) = p^x * (1-p)^(1-x)
'''

def bernoulli_pmf(x, p):
    pmf = p**x * (1-p)**(1-x)   
    return pmf
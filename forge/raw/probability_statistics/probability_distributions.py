import math

# Core distributions in ML: Bernoulli/Binomial, Categorical, Gaussian (uni- and multi-variate), sampling.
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

'''
Binomial Distribution - multiple independent Bernoulli trials, counting total number of successes.

Here we specify two extra variables:
1. n = total number of trials
2. k = number of successes needed in these trials

Since its a repetition of Bernoulli, the final probability is p^k * (1-p)^(n-k)
But, there are multiple ways to get k successes in n trials, different combinations of successes and failures.
To account for this, we multiply this probability with combinations of k in n trials.

This results in the binomial PMF: P(X = k) = (n choose k) * p^k * (1-p)^(n-k)
'''

def binomial_pmf(k, n, p):
    pmf = (math.comb(n, k)) * p**k * (1-p)**(n-k)
    return pmf

'''
Categorical PMF - a distribution that model success probability when there can be multiple outcomes.

Since its a single event, PMF is just: P(X = x) = p_x

Now why was such simplicity not accounted in Bernoulli?
Its because Bernoulli's PMF actually accounts for all the events, which is just 2, but in one line.

The true Categorical PMF is: P(X = x) = product of all p_i for i in x, which is a single line, all case accounting situation like Bernoulli.
'''

def categorical_pmf(x, probabilities):
    return probabilities[x]
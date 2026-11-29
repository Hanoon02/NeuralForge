import math

# Core distributions in ML: Bernoulli/Binomial, Categorical, Gaussian (uni- and multi-variate), sampling.
# TODO: multivariate_gaussian_pdf(x, mean, covariance) - Multivariate Gaussian density.
# TODO: calculate_expectation(values, probabilities) - Discrete expectation.
# TODO: calculate_distribution_variance(values, probabilities) - Discrete variance.
# TODO: sample_bernoulli(p, n) - Bernoulli samples.
# TODO: sample_categorical(probabilities, n) - Categorical samples.
# TODO: sample_uniform(a, b, size) - Uniform samples.
# TODO: sample_gaussian(mean, std, size) - Univariate Gaussian samples.
# TODO: empirical_distribution(samples) - Empirical distribution from observations.

'''
Fundamentals
1. PMF - a mathematical function that gives us the possibility of each value of X. PDF is a continuous version of PMF.
2. CDF - gives the probability of a random variable being less than or equal to a certain value.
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


'''
Uniform Distribution - it describes a distribution where every value within an interval has same probability density.

Since PDF is constant, at any given point, each value has PDF as c.

Using the property of integrals, we can derive the value of c, by integrating the PDF over the interval [a, b].
Because its probability, this integral should be 1, and solving for it gives us c = 1/(b-a).
'''

def uniform_pdf(x, a, b):
    if x < a or x > b:
        return 0.0
    pdf = 1/(b-a)
    return pdf


'''
Gaussian Distribution - it is the probability density of a Normal Distribution.

Here is it simpler to directly use the formula, as it is a very standard formula.
The formula is: f(x) = 1/(sigma * sqrt(2 * pi)) * exp(-(x - mu)^2 / (2 * sigma^2))

This function will change values for different values of X, given the mean and standard deviation.
Similiar to uniform, where we found the value of c, which is the PDF, here we can find the PDF by plugging in the values of x, mean and standard deviation.
'''

def gaussian_pdf(x, mean, std):
    pdf = 1/(std * math.sqrt(2 * math.pi)) * math.exp(-(x - mean)**2 / (2 * std**2))
    return pdf


'''
Evaluating gaussian CDF is a bit more complex, as it involves numerical integration.

First we normalize the variable itself as z = (x - mean) / std
This converts any Gaussian into the standard normal (mean 0, std 1).

The CDF asks for P(X <= x), which after normalization is Φ(z) = P(Z <= z).
There is no closed-form elementary antiderivative for the Gaussian PDF, so we
approximate via the error function:
  Φ(z) = 0.5 * (1 + erf(z / sqrt(2)))

Putting it together:
  F(x) = 0.5 * (1 + erf((x - mean) / (std * sqrt(2))))
'''

def gaussian_cdf(x, mean, std):
    z = (x - mean) / (std * math.sqrt(2))
    return 0.5 * (1 + math.erf(z))

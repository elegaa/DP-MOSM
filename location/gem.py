import numpy as np

def exponential_mechanism(D, utility_function, candidates, epsilon):
    utilities = {v: utility_function(D, v) for v in candidates}

    max_utility = max(utilities.values())
    probabilities = {
        v: np.exp(epsilon * (utility - max_utility) / 2)
        for v, utility in utilities.items()
    }
    total = sum(probabilities.values())
    probabilities = {v: prob / total for v, prob in probabilities.items()}

    selected = np.random.choice(list(probabilities.keys()), p=list(probabilities.values()))
    return selected


def dp_greedy(f, D, V, k, epsilon_0):
    S = set()

    for i in range(1, k + 1):
        def marginal_utility(D, v):
            return f(S | {v}) - f(S)

        candidate = exponential_mechanism(D, marginal_utility, V - S, epsilon_0)

        S.add(candidate)

    return S
import numpy as np

def laplace_mechanism(sensitivity, scale):
    return np.random.laplace(0, sensitivity/scale)

def exponential_mechanism(qualities, epsilon):
    qualities_values = list(qualities.values())
    max_quality = np.max(qualities_values)

    pro = [np.exp(epsilon * (quality - max_quality) / (2 * 1)) for quality in qualities_values]

    pro_sum = np.sum(pro)
    if pro_sum != 0:
        pro = pro / pro_sum
    else:
        raise ValueError("The sum of probabilities is zero, check qualities or epsilon.")

    chosen_item = np.random.choice(list(qualities.keys()), 1, p=pro)[0]

    return chosen_item
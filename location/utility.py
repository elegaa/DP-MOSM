import numpy as np
from location.dp_mechanism import exponential_mechanism

def utility(selected_facilities, gamma_data, gamma):
    if len(selected_facilities) == 0:
        return 0
    selected_list = list(selected_facilities.keys())
    file = gamma_data[gamma]
    pre_utility = np.load(file)
    selected_utility = pre_utility[:, selected_list]
    max_utilities = np.max(selected_utility, axis=1)
    total_utility = np.sum(max_utilities)
    return total_utility

def compute_target_value(potential_spots, gamma_data, k, gamma):
    S = dict()
    current_utility = 0
    for _ in range(k):
        best_spot = None
        best_gain = -np.inf
        key_to_add = None
        for key, v in potential_spots.items():
            if key in S:
                continue
            new_S = S.copy()
            new_S[key] = v
            new_utility = utility(new_S, gamma_data, gamma)
            gain = max(0, new_utility - current_utility)
            if gain > best_gain:
                best_gain = gain
                best_spot = v
                key_to_add = key
        if key_to_add is not None:
            S[key_to_add] = best_spot
            current_utility += best_gain
    return utility(S, gamma_data, gamma)

def compute_Tlist(target_dict, gamma_data, k):
    T_list = []
    for key in target_dict.keys():
        t = pick_t(target_dict, k, gamma_data, key)
        T_list.append(t)
    return T_list

def pick_t(target_dict, k, gamma_data, gamma):
    target_v = target_dict[gamma]
    target = dict(list(target_v.items())[:k])
    return utility(target, gamma_data, gamma)

def compute_target_value_DP(potential_spots, gamma_data, k, epsilon0, gamma):
    S = {}
    current_utility = 0
    for i in range(1, k + 1):
        qualities = {}
        for v_key, v in potential_spots.items():
            if v_key not in S:
                new_S = S.copy()
                new_S[v_key] = v
                quality = utility(new_S, gamma_data, gamma) - current_utility
                qualities[v_key] = quality
        v_i = exponential_mechanism(qualities, epsilon0)
        S[v_i] = potential_spots[v_i]
        current_utility += qualities[v_i]
    return utility(S, gamma_data, gamma)

def fc(selected_spots, fc_cache, gamma_data, c, l):
    spots_key = tuple(sorted(selected_spots.keys()))
    if (spots_key, c, l) in fc_cache:
        return fc_cache[(spots_key, c, l)]
    result = sum(min(utility(selected_spots, gamma_data, gamma), c) for gamma in gamma_data.keys()) / l
    fc_cache[(spots_key, c, l)] = result
    return result

import numpy as np
import heapq
import time
import random
from location.utility import utility, compute_target_value, compute_Tlist

def stage1(potential_spots, gamma_data, T_list, epsilon, gamma_list, k):
    S1 = dict()
    for key, v in potential_spots.items():
        if v not in S1.values():
            all_satisfied = True
            for T, gamma in zip(T_list, gamma_list):
                current_utility = utility(S1, gamma_data, gamma)
                new_key = key
                new_S1 = S1.copy()
                new_S1[new_key] = v
                new_utility = utility(new_S1, gamma_data, gamma)
                marginal_gain = new_utility - current_utility
                if marginal_gain < (epsilon ** 3) * (T - current_utility):
                    all_satisfied = False
                    break
            if all_satisfied:
                S1.update({key: v})
            if len(S1) >= k:
                break
    return S1

def greedy_algorithm(gt, k):
    sorted_gt = sorted(gt.items(), key=lambda item: item[1], reverse=True)
    return {key: value for key, value in sorted_gt[:k]}

def convert_to_binary_list(Xt, num_locations):
    binary_list = [0] * num_locations
    for location in Xt:
        binary_list[location] = 1
    return binary_list

def stage2(potential_spots, S1, gamma_data, T_list, alpha, gamma_list, delta, k):
    num_locations = len(potential_spots)
    T = int(2 * np.log(len(T_list)) / (delta ** 2))
    lambdas = np.ones(len(T_list)) / len(T_list)
    X2 = np.zeros(num_locations)
    X = [None] * T
    for t in range(T):
        gt = {}
        for key, v in potential_spots.items():
            e_fi = [utility({**S1, key: v}, gamma_data, gamma) / (T_list[i] - utility(S1, gamma_data, gamma)) for i, gamma in enumerate(gamma_list)]
            gt[key] = sum(lambdas[i] * e_fi[i] for i in range(len(gamma_list)))
        X[t] = greedy_algorithm(gt, k - len(S1))
        res = set()
        for key in X[t].keys():
            res.add(key)
        binary_list = convert_to_binary_list(res, num_locations)
        X2 += np.array(binary_list)
        for i in range(len(gamma_list)):
            mt_i = utility(X[t], gamma_data, gamma_list[i]) / (T_list[i] - utility(S1, gamma_data, gamma_list[i])) - alpha
            lambdas[i] *= max(0, (1 - delta * mt_i))
    selected_keys = swap_rounding(X, k)
    final_solution = {key: potential_spots[key] for key in selected_keys}
    return final_solution

def swap_rounding(X, k):
    initial_probs = X[0]
    S_t_prime = set()
    fractional_solution = sorted(initial_probs.items(), key=lambda x: -x[1])
    for location, prob in fractional_solution:
        if random.random() < prob:
            S_t_prime.add(location)
        if len(S_t_prime) >= k:
            break
    for t in range(1, len(X)):
        next_probs = X[t]
        current_set = set(next_probs.keys())
        diff_t_prime = S_t_prime - current_set
        diff_t = current_set - S_t_prime
        diff_t_prime = list(diff_t_prime)
        diff_t = list(diff_t)
        for i in range(min(len(diff_t_prime), len(diff_t))):
            p_prime = diff_t_prime[i]
            p_double_prime = diff_t[i]
            prob = t / (t + 1)
            if random.random() < prob:
                S_t_prime.add(p_prime)
            else:
                S_t_prime.discard(p_prime)
                S_t_prime.add(p_double_prime)
    while len(S_t_prime) > k:
        S_t_prime.remove(random.choice(list(S_t_prime)))
    while len(S_t_prime) < k:
        remaining_elements = set().union(*[set(d.keys()) for d in X]) - S_t_prime
        if remaining_elements:
            S_t_prime.add(random.choice(list(remaining_elements)))
    return S_t_prime

def run_mwu(gamma_list, item_path_list, gamma_data_list, target_dict_list, alpha=0.5):
    for idx, (item_path, gamma_data, target_dict) in enumerate(zip(item_path_list, gamma_data_list, target_dict_list)):
        item_data = np.load(item_path, allow_pickle=True)
        res_filename = f'mwu_tky_d5_{idx + 1}.txt'
        time_filename = f'mwu_tky_d5_time_{idx + 1}.txt'
        res = []
        timev = []
        epsilon = 1
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in range(2, 11):
                start_time = time.time()
                T_list = compute_Tlist(target_dict, gamma_data, k)
                S1 = stage1(item_data, gamma_data, T_list, epsilon, gamma_list, k)
                X2 = stage2(item_data, S1, gamma_data, T_list, alpha, gamma_list, delta=0.5, k=k)
                final_utility = [utility(X2, gamma_data, gamma) for gamma in gamma_list]
                sum_u = min(final_utility)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time - start_time)
            res_file.write(f'Dataset {idx + 1}, res={res}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')

gamma_data_list = [
    {1: './df_tky_data/tky_group5_0.npy', 2: './df_tky_data/tky_group5_1.npy', 3: './df_tky_data/tky_group5_2.npy', 4: './df_tky_data/tky_group5_3.npy', 5: './df_tky_data/tky_group5_4.npy'},
    {1: './df_gowalla_data/gowalla_group5_0.npy', 2: './df_gowalla_data/gowalla_group5_1.npy', 3: './df_gowalla_data/gowalla_group5_2.npy', 4: './df_gowalla_data/gowalla_group5_3.npy', 5: './df_gowalla_data/gowalla_group5_4.npy'}
]
gamma_list = [1, 2, 3, 4, 5]
item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']

best_tky1 = {120: (35.685375, 139.75), 118: (35.685375, 139.7025), 137: (35.709, 139.77375), 71: (35.61450000000001, 139.72625), 150: (35.732625000000006, 139.7025), 22: (35.543625000000006, 139.7025), 96: (35.661750000000005, 139.56), 102: (35.661750000000005, 139.7025), 52: (35.590875000000004, 139.655), 105: (35.661750000000005, 139.77375)}
best_tky2 = {120: (35.685375, 139.75), 118: (35.685375, 139.7025), 137: (35.709, 139.77375), 71: (35.61450000000001, 139.72625), 150: (35.732625000000006, 139.7025), 22: (35.543625000000006, 139.7025), 113: (35.685375, 139.58375), 102: (35.661750000000005, 139.7025), 105: (35.661750000000005, 139.77375), 52: (35.590875000000004, 139.655)}
best_tky3 = {120: (35.685375, 139.75), 118: (35.685375, 139.7025), 137: (35.709, 139.77375), 71: (35.61450000000001, 139.72625), 150: (35.732625000000006, 139.7025), 22: (35.543625000000006, 139.7025), 96: (35.661750000000005, 139.56), 102: (35.661750000000005, 139.7025), 116: (35.685375, 139.655), 105: (35.661750000000005, 13_

import random
import time
from collections import defaultdict
import numpy as np
from dp_mechanism import exponential_mechanism, laplace_mechanism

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

def greedy_algorithm_EM(potential_spots, k, gamma_data, gamma, epsilon):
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
        if not qualities:
            break
        v_i = exponential_mechanism(qualities, epsilon)
        S[v_i] = potential_spots[v_i]
        current_utility += qualities[v_i]
    return S

def dp_multigreedy(potential_spots, k, epsilon, budget1, budget2, gamma_data, gamma_list):
    A = {}
    l = len(gamma_list)
    epsilon1 = budget1 * epsilon / k

    base = k // l
    rem = k % l

    for idx, gamma in enumerate(gamma_list):
        ki = base + (1 if idx < rem else 0)
        if ki > 0:
            Ai = greedy_algorithm_EM(potential_spots, ki, gamma_data, gamma, epsilon1)
            A.update(Ai)

    k_prime = len(A)
    if k_prime >= k:
        return A
    if k_prime == 0:
        return A

    epsilon2_1 = (1 - budget1) * budget2 * epsilon / (l * k_prime)
    epsilon2_2 = (1 - budget1) * (1 - budget2) * epsilon / k_prime

    current_utilities = {gamma: utility(A, gamma_data, gamma) for gamma in gamma_list}

    for i in range(k_prime, k):
        qualities_all = {}
        noisy_scores = {}

        for gamma in gamma_list:
            qualities = {}
            for v_key, v in potential_spots.items():
                if v_key not in A:
                    new_A = A.copy()
                    new_A[v_key] = v
                    quality = utility(new_A, gamma_data, gamma) - current_utilities[gamma]
                    qualities[v_key] = quality
            qualities_all[gamma] = qualities
            noisy_scores[gamma] = current_utilities[gamma] + laplace_mechanism(1, epsilon2_1)

        worst_gamma = min(noisy_scores, key=noisy_scores.get)
        if not qualities_all[worst_gamma]:
            break

        v = exponential_mechanism(qualities_all[worst_gamma], epsilon2_2)
        A[v] = potential_spots[v]

        for gamma in gamma_list:
            current_utilities[gamma] = utility(A, gamma_data, gamma)

    return A

item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']
gamma_data_list = [
    {
        1: './df_tky_data/tky_group3_0.npy',
        2: './df_tky_data/tky_group3_1.npy',
        3: './df_tky_data/tky_group3_2.npy'
    },
    {
        1: './df_gowalla_data/gowalla_group3_0.npy',
        2: './df_gowalla_data/gowalla_group3_1.npy',
        3: './df_gowalla_data/gowalla_group3_2.npy'
    }
]
gamma_list = [1, 2, 3]
k = 5
l = len(gamma_list)

for idx, (item_path, gamma_data) in enumerate(zip(item_path_list, gamma_data_list)):
    item_data = np.load(item_path, allow_pickle=True)
    res_filename = f'DP_Multi_location01_results_{idx + 1}.txt'
    time_filename = f'DP_Multi_location01_time_{idx + 1}.txt'
    f = []
    timev = []
    budget1 = 0.9
    budget2 = 0.1

    with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
        for e in np.arange(0.1, 0.2, 0.1):
            res = defaultdict(int)
            count = 0
            start_time = time.time()

            while count < 10:
                random.seed(count)
                np.random.seed(count)
                count += 1

                S1 = dp_multigreedy(item_data, k, e, budget1, budget2, gamma_data, gamma_list)
                final_utility = [utility(S1, gamma_data, gamma) for gamma in gamma_list]
                sum_u = min(final_utility)
                res[e] += sum_u
                res_file.write(f'e={e}, count={count}, min={sum_u}\n')

            avg_result = res[e] / 10
            f.append(avg_result)
            end_time = time.time()
            elapsed_time = end_time - start_time
            timev.append(elapsed_time / 10)

        res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
        time_file.write(f'Dataset {idx + 1}, time={timev}\n')
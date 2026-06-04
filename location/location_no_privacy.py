import random
import time
from collections import defaultdict

import numpy as np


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


def greedy_algorithm(potential_spots, k, gamma_data, gamma):
    S = {}
    current_utility = 0  #
    for i in range(1, k + 1):
        best_v_key = None
        best_quality = 0
        for v_key, v in potential_spots.items():
            if v_key not in S:
                new_S = S.copy()
                new_S[v_key] = v
                quality = utility(new_S, gamma_data, gamma) - current_utility
                if quality > best_quality:
                    best_quality = quality
                    best_v_key = v_key
        if best_v_key is not None:
            S[best_v_key] = potential_spots[best_v_key]
            current_utility += best_quality
    return S


def bi_greedy(potential_spots, k, gamma_data, gamma_list):
    A = {}

    A1 = greedy_algorithm(potential_spots, k // 2, gamma_data, gamma_list[0])
    A2 = greedy_algorithm(potential_spots, (k + 1) // 2, gamma_data, gamma_list[1])

    A.update(A1)
    A.update(A2)

    current_utility1 = utility(A, gamma_data, gamma_list[0])
    current_utility2 = utility(A, gamma_data, gamma_list[1])
    for i in range(len(A), k):
        best_v_key = None
        best_quality_diff = -1
        from_f1 = True

        for v_key, v in potential_spots.items():
            if v_key not in A:
                new_A = A.copy()
                new_A[v_key] = v
                quality_1 = utility(new_A, gamma_data, gamma_list[0]) - current_utility1
                quality_2 = utility(new_A, gamma_data, gamma_list[1]) - current_utility2

                if quality_1 > best_quality_diff:
                    best_quality_diff = quality_1
                    best_v_key = v_key
                    from_f1 = True

                if quality_2 > best_quality_diff:
                    best_quality_diff = quality_2
                    best_v_key = v_key
                    from_f1 = False

        if best_v_key is not None:
            A[best_v_key] = potential_spots[best_v_key]
            if from_f1:
                current_utility1 += best_quality_diff
            else:
                current_utility2 += best_quality_diff

    return A


item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']
gamma_data_list = [
    {1: './df_tky_data/tky_group2_0.npy', 2: './df_tky_data/tky_group2_1.npy'},
    {1: './df_gowalla_data/gowalla_group2_0.npy', 2: './df_gowalla_data/gowalla_group2_1.npy'}
]
gamma_list = [1, 2]
k = 5

for idx, (item_path, gamma_data) in enumerate(zip(item_path_list, gamma_data_list)):
    item_data = np.load(item_path, allow_pickle=True)

    res_filename = f'Bi_location_results_{idx + 1}.txt'
    time_filename = f'Bi_location_time_{idx + 1}.txt'

    f = []
    timev = []
    with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
        for k in np.arange(2, 11):
            res = defaultdict(int)
            count = 0
            start_time = time.time()
            random.seed(count)
            np.random.seed(count)
            S1 = bi_greedy(item_data, k, gamma_data, gamma_list)
            final_utility = [utility(S1, gamma_data, gamma) for gamma in gamma_list]
            sum_u = min(final_utility)
            res[k] += sum_u
            res_file.write(f'min={sum_u}\n')
            avg_result = res[k]
            f.append(avg_result)
            end_time = time.time()
            elapsed_time = end_time - start_time
            timev.append(elapsed_time)

        res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
        time_file.write(f'Dataset {idx + 1}, time={timev}\n')

    print(f'Results for Dataset {idx + 1}:', f)
    print(f'Time for Dataset {idx + 1}:', timev)

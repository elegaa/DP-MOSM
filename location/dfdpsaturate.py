from collections import defaultdict
import time
import random
import numpy as np
import math
from location.dp_mechanism import laplace_mechanism, exponential_mechanism
from location.utility import utility, compute_target_value_DP, fc

fc_cache = {}

def greedy_algorithm_EM(gt, k, epsilon):
    selected_elements = {}
    remaining_elements = gt.copy()
    for _ in range(k):
        chosen_element = exponential_mechanism(remaining_elements, epsilon/k)
        selected_elements[chosen_element] = remaining_elements[chosen_element]
        del remaining_elements[chosen_element]
    return selected_elements

def multi_objective_greedy_selection(potential_spots, gamma_data, k, c, l, epsilon):
    selected_spots = dict()
    for i in range(k):
        print('k', i)
        best_spot = None
        gains = dict()
        current_utility = fc(selected_spots, fc_cache, gamma_data, c, l)
        print('current utility', current_utility)
        for key, spot in potential_spots.items():
            if key in selected_spots:
                continue
            new_selected_spots = selected_spots.copy()
            new_selected_spots[key] = spot
            new_utility = fc(new_selected_spots, fc_cache, gamma_data, c, l)
            if current_utility == new_utility:
                continue
            marginal_gains = new_utility - current_utility
            gains[key] = marginal_gains
        if not gains:
            break
        best_spot = exponential_mechanism(gains, epsilon)
        if best_spot is not None:
            selected_spots[best_spot] = potential_spots[best_spot]
            print(f"Selected spot {best_spot} with combined gain {gains[best_spot]}")
        else:
            print("No more spots can be selected. Stopping early.")
            break
    return selected_spots

def dp_saturate(potential_spots, gamma_data, l, cmax, cmin, k, alpha, epsilon1, epsilon2):
    Abest = dict()
    while (cmax - cmin) > 100:
        c = (cmin + cmax) / 2
        print('c', c)
        A_hat = multi_objective_greedy_selection(potential_spots, gamma_data, k, c, l, epsilon1)
        print(A_hat)
        if fc(A_hat, fc_cache, gamma_data, c, l) + laplace_mechanism(1, epsilon2) > (1 - alpha / l) * c:
            cmin = c
            Abest = A_hat
            print('Abest', Abest)
        else:
            cmax = c
    return Abest

def run_df_dp_saturate(item_path_list, community_dict_list, cmax_list, cmin=0, k=5, alpha=0.05, e=1):
    for idx, (item_path, community_dict, cmax) in enumerate(zip(item_path_list, community_dict_list, cmax_list)):
        item_data = np.load(item_path, allow_pickle=True)
        res_filename = f'df_dp_saturate_e4_results_{idx}.txt'
        time_filename = f'df_dp_saturate_e4_time_{idx}.txt'
        timev = []
        f = []
        res = defaultdict(int)
        t = int(math.log2(cmax - cmin)) + 1
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for i in range(2, 9):
                gamma_list = list(range(i))
                count = 0
                start_time = time.time()
                gamma_data = dict()
                l = i
                for j in range(i):
                    gamma_data.update({j: community_dict[i][j]})
                print('gamma data', gamma_data)
                epsilon1 = 3 * e / (4 * k * t)
                epsilon2 = e / (4 * t)
                while count < 10:
                    count += 1
                    S = dp_saturate(item_data, gamma_data, l, cmax, cmin, k, alpha, epsilon1=epsilon1, epsilon2=epsilon2)
                    final_utility = [utility(S, gamma_data, gamma) for gamma in gamma_data.keys()]
                    sum_u = min(final_utility)
                    res[i] = res[i] + sum_u
                    res_file.write(f'l= {l},count={count}, result={sum_u}\n')
                f.append(res[i] / 10)
                end_time = time.time()
                timev.append((end_time - start_time) / 10)
            res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')
            print(f'Results for Dataset {idx + 1}:', res)
            print(f'Time for Dataset {idx + 1}:', timev)

item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']

community_dict_gowalla = {
    2: ['./df_gowalla_data/gowalla_group2_0.npy', './df_gowalla_data/gowalla_group2_1.npy'],
    3: ['./df_gowalla_data/gowalla_group3_0.npy', './df_gowalla_data/gowalla_group3_1.npy', './df_gowalla_data/gowalla_group3_2.npy'],
    4: ['./df_gowalla_data/gowalla_group4_0.npy', './df_gowalla_data/gowalla_group4_1.npy', './df_gowalla_data/gowalla_group4_2.npy', './df_gowalla_data/gowalla_group4_3.npy'],
    5: ['./df_gowalla_data/gowalla_group5_0.npy', './df_gowalla_data/gowalla_group5_1.npy', './df_gowalla_data/gowalla_group5_2.npy', './df_gowalla_data/gowalla_group5_3.npy', './df_gowalla_data/gowalla_group5_4.npy'],
    6: ['./df_gowalla_data/gowalla_group6_0.npy', './df_gowalla_data/gowalla_group6_1.npy', './df_gowalla_data/gowalla_group6_2.npy', './df_gowalla_data/gowalla_group6_3.npy', './df_gowalla_data/gowalla_group6_4.npy', './df_gowalla_data/gowalla_group6_5.npy'],
    7: ['./df_gowalla_data/gowalla_group7_0.npy', './df_gowalla_data/gowalla_group7_1.npy', './df_gowalla_data/gowalla_group7_2.npy', './df_gowalla_data/gowalla_group7_3.npy', './df_gowalla_data/gowalla_group7_4.npy', './df_gowalla_data/gowalla_group7_5.npy', './df_gowalla_data/gowalla_group7_6.npy'],
    8: ['./df_gowalla_data/gowalla_group8_0.npy', './df_gowalla_data/gowalla_group8_1.npy', './df_gowalla_data/gowalla_group8_2.npy', './df_gowalla_data/gowalla_group8_3.npy', './df_gowalla_data/gowalla_group8_4.npy', './df_gowalla_data/gowalla_group8_5.npy', './df_gowalla_data/gowalla_group8_6.npy', './df_gowalla_data/gowalla_group8_7.npy']
}
community_dict_tky = {
    2: ['./df_tky_data/tky_group2_0.npy', './df_tky_data/tky_group2_1.npy'],
    3: ['./df_tky_data/tky_group3_0.npy', './df_tky_data/tky_group3_1.npy', './df_tky_data/tky_group3_2.npy'],
    4: ['./df_tky_data/tky_group4_0.npy', './df_tky_data/tky_group4_1.npy', './df_tky_data/tky_group4_2.npy', './df_tky_data/tky_group4_3.npy'],
    5: ['./df_tky_data/tky_group5_0.npy', './df_tky_data/tky_group5_1.npy', './df_tky_data/tky_group5_2.npy', './df_tky_data/tky_group5_3.npy', './df_tky_data/tky_group5_4.npy'],
    6: ['./df_tky_data/tky_group6_0.npy', './df_tky_data/tky_group6_1.npy', './df_tky_data/tky_group6_2.npy', './df_tky_data/tky_group6_3.npy', './df_tky_data/tky_group6_4.npy', './df_tky_data/tky_group6_5.npy'],
    7: ['./df_tky_data/tky_group7_0.npy', './df_tky_data/tky_group7_1.npy', './df_tky_data/tky_group7_2.npy', './df_tky_data/tky_group7_3.npy', './df_tky_data/tky_group7_4.npy', './df_tky_data/tky_group7_5.npy', './df_tky_data/tky_group7_6.npy'],
    8: ['./df_tky_data/tky_group8_0.npy', './df_tky_data/tky_group8_1.npy', './df_tky_data/tky_group8_2.npy', './df_tky_data/tky_group8_3.npy', './df_tky_data/tky_group8_4.npy', './df_tky_data/tky_group8_5.npy', './df_tky_data/tky_group8_6.npy', './df_tky_data/tky_group8_7.npy']
}
community_dict_list = [community_dict_tky, community_dict_gowalla]

gamma_list = [1, 2]
cmax_gowalla = 138954
cmax_tky = 100000
cmax_list = [cmax_tky, cmax_gowalla]

run_df_dp_saturate(item_path_list, community_dict_list, cmax_list, cmin=0, k=5, alpha=0.05, e=4)

import numpy as np
from location.utility import utility
import time

fc_cache = {}

def multi_objective_greedy_selection(potential_spots, gamma_data, k, c, l):
    selected_spots = dict()
    for i in range(k):
        best_spot = None
        best_combined_gain = float('-inf')
        current_utility = fc(selected_spots, gamma_data, c, l)
        for key, spot in potential_spots.items():
            if key in selected_spots:
                continue
            new_selected_spots = selected_spots.copy()
            new_selected_spots[key] = spot
            new_utility = fc(new_selected_spots, gamma_data, c, l)
            if current_utility == new_utility:
                continue
            marginal_gains = new_utility - current_utility
            if marginal_gains > best_combined_gain:
                best_combined_gain = marginal_gains
                best_spot = key
        if best_spot is not None:
            selected_spots[best_spot] = potential_spots[best_spot]
        else:
            break
    return selected_spots

def fc(selected_spots, gamma_data, c, l):
    spots_key = tuple(sorted(selected_spots.keys()))
    if (spots_key, c, l) in fc_cache:
        return fc_cache[(spots_key, c, l)]
    result = sum(min(utility(selected_spots, gamma_data, gamma), c) for gamma in gamma_data.keys()) / l
    fc_cache[(spots_key, c, l)] = result
    return result

def saturate(potential_spots, gamma_data, l, cmax, cmin, k, alpha):
    Abest = dict()
    while (cmax - cmin) >= 100:
        c = (cmin + cmax) / 2
        A_hat = multi_objective_greedy_selection(potential_spots, gamma_data, k, c, l)
        if fc(A_hat, gamma_data, c, l) > (1 - alpha / l) * c:
            cmin = c
            Abest = A_hat
        else:
            cmax = c
    return Abest

def run_saturate(gamma_list, item_path_list, gamma_data_list, cmax_list, cmin=0, l=2):
    for idx, (item_path, gamma_data, cmax) in enumerate(zip(item_path_list, gamma_data_list, cmax_list)):
        item_data = np.load(item_path, allow_pickle=True)
        res_filename = f'saturate_d5_{idx + 1}.txt'
        time_filename = f'saturate_d5_time_{idx + 1}.txt'
        f = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in range(2, 11):
                star_time = time.time()
                S = saturate(item_data, gamma_data, l, cmax, cmin, k, alpha=0.05)
                final_utility = [utility(S, gamma_data, gamma) for gamma in gamma_list]
                sum_u = min(final_utility)
                end_time = time.time()
                f.append(sum_u)
                timev.append(end_time - star_time)
            res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')

item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']
gamma_data_list = [
    {1: './df_tky_data/tky_group5_0.npy', 2:'./df_tky_data/tky_group5_1.npy', 3:'./df_tky_data/tky_group5_2.npy', 4:'./df_tky_data/tky_group5_3.npy', 5:'./df_tky_data/tky_group5_4.npy'},
    {1: './df_gowalla_data/gowalla_group5_0.npy', 2: './df_gowalla_data/gowalla_group5_1.npy', 3: './df_gowalla_data/gowalla_group5_2.npy', 4: './df_gowalla_data/gowalla_group5_3.npy', 5:  './df_gowalla_data/gowalla_group5_4.npy'}
]
gamma_list = [1, 2, 3, 4, 5]
cmax_gowalla = 138954
cmax_tky = 100000
cmax_list = [cmax_tky, cmax_gowalla]
run_saturate(gamma_list, item_path_list, gamma_data_list, cmax_list, cmin=0, l=5)

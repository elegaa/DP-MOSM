import time
import numpy as np
from location.utility import utility

def multi_objective_greedy_selection(potential_spots, gamma_data, k, gamma_list):
    selected_spots = dict()
    for i in range(k):
        best_spot = None
        best_combined_gain = float('-inf')
        current_utility_list = [utility(selected_spots, gamma_data, gamma) for gamma in gamma_list]
        for key, spot in potential_spots.items():
            if key in selected_spots:
                continue
            new_selected_spots = selected_spots.copy()
            new_selected_spots[key] = spot
            new_utility_list = [utility(new_selected_spots, gamma_data, gamma) for gamma in gamma_list]
            combined_gain = sum(new_utility_list) - sum(current_utility_list)
            if combined_gain > best_combined_gain:
                best_combined_gain = combined_gain
                best_spot = key
        if best_spot is not None:
            selected_spots[best_spot] = potential_spots[best_spot]
        else:
            break
    return selected_spots

def run_greedy(gamma_list, item_path_list, gamma_data_list):
    for idx, (item_path, gamma_data) in enumerate(zip(item_path_list, gamma_data_list)):
        item_data = np.load(item_path, allow_pickle=True)
        res_filename = f'greedy_location_d5_{idx}.txt'
        time_filename = f'greedy_location_d5_time_{idx}.txt'
        res = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in range(2, 11):
                start_time = time.time()
                S = multi_objective_greedy_selection(item_data, gamma_data, k, gamma_list=gamma_list)
                final_utility = [utility(S, gamma_data, gamma) for gamma in gamma_list]
                sum_u = min(final_utility)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time - start_time)
            res_file.write(f'Dataset {idx + 1}, result={res}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')

item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']
gamma_data_list = [
    {1: './df_tky_data/tky_group5_0.npy', 2: './df_tky_data/tky_group5_1.npy', 3: './df_tky_data/tky_group5_2.npy', 4: './df_tky_data/tky_group5_3.npy', 5: './df_tky_data/tky_group5_4.npy'},
    {1: './df_gowalla_data/gowalla_group5_0.npy', 2: './df_gowalla_data/gowalla_group5_1.npy', 3: './df_gowalla_data/gowalla_group5_2.npy', 4: './df_gowalla_data/gowalla_group5_3.npy', 5: './df_gowalla_data/gowalla_group5_4.npy'}
]
gamma_list = [1, 2, 3, 4, 5]

run_greedy(gamma_list, item_path_list, gamma_data_list)

from collections import defaultdict
from location.utility import utility
import numpy as np
import random
import time


def multi_objective_random_selection(potential_spots, k):
    selected_spots = dict()
    potential_keys = list(potential_spots.keys())
    for _ in range(k):
        random_spot = random.choice(potential_keys)
        selected_spots[random_spot] = potential_spots[random_spot]
        potential_keys.remove(random_spot)
    return selected_spots


def run_random(gamma_list, item_path_list, gamma_data_list):
    for idx, (item_path, gamma_data) in enumerate(zip(item_path_list, gamma_data_list)):
        item_data = np.load(item_path, allow_pickle=True)
        res_filename = f'random_loaction_d5_{idx + 1}.txt'
        time_filename = f'random_location_d5_time_{idx + 1}.txt'
        f = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in range(2,11):
                start_time = time.time()
                res = defaultdict(int)
                count = 0
                while count <50:
                    random.seed(count+40)
                    np.random.seed(count+40)
                    count +=1
                    S = multi_objective_random_selection(item_data,k)
                    final_utility = [utility(S, gamma_data, gamma) for gamma in gamma_list]
                    sum_u = min(final_utility)
                    res[k] = res[k]+sum_u
                f.append(res[k]/50)
                end_time = time.time()
                timev.append((end_time-start_time)/50)
            res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')


item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']
gamma_data_list = [
    {1: './df_tky_data/tky_group5_0.npy', 2:'./df_tky_data/tky_group5_1.npy', 3:'./df_tky_data/tky_group5_2.npy', 4:'./df_tky_data/tky_group5_3.npy', 5:'./df_tky_data/tky_group5_4.npy'},
    {1: './df_gowalla_data/gowalla_group5_0.npy', 2: './df_gowalla_data/gowalla_group5_1.npy', 3: './df_gowalla_data/gowalla_group5_2.npy', 4: './df_gowalla_data/gowalla_group5_3.npy', 5:  './df_gowalla_data/gowalla_group5_4.npy'}
]
gamma_list = [1, 2, 3, 4, 5]
run_random(gamma_list,item_path_list,gamma_data_list)

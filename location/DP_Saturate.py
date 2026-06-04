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

def multi_objective_greedy_selection(potential_spots,gamma_data, k, c,l,epsilon):
    selected_spots = dict()

    for i in range(k):
        print('k',i)
        best_spot = None
        gains = dict()
        current_utility = fc(selected_spots,fc_cache,gamma_data, c, l)
        print('current utility',current_utility)
        for key, spot in potential_spots.items():
            if key in selected_spots:
                continue

            new_selected_spots = selected_spots.copy()
            new_selected_spots[key] = spot



            new_utility= fc(new_selected_spots, fc_cache,gamma_data, c, l)

            if current_utility == new_utility:
                continue



            marginal_gains = new_utility - current_utility
            gains[key] = marginal_gains

        if not gains: break
        best_spot = exponential_mechanism(gains, epsilon)

        if best_spot is not None:
            selected_spots[best_spot] = potential_spots[best_spot]

        else:
            break
    return selected_spots


def dp_saturate(potential_spots, gamma_data, l, cmax, cmin, k, alpha, epsilon1, epsilon2):
    Abest = dict()

    while (cmax - cmin) >= 100:
        # Step 3: Compute the middle point of cmin and cmax
        c = (cmin + cmax) / 2
        print('c',c)

        A_hat = multi_objective_greedy_selection(potential_spots, gamma_data, k, c, l, epsilon1)
        print(A_hat)

        if fc(A_hat,fc_cache,gamma_data, c, l)+ laplace_mechanism(1,epsilon2) > (1-alpha/l)*c:
            cmin = c
            Abest = A_hat
            print('Abest', Abest)
        else:
            cmax = c
    return Abest



def run_dp_saturate(item_path_list, gamma_data_list, cmax_list, k=5, cmin=0, l=5, alpha=0.05):
    for idx, (item_path, gamma_data, cmax) in enumerate(zip(item_path_list, gamma_data_list, cmax_list)):
        item_data = np.load(item_path, allow_pickle=True)

        res_filename = f'dp_saturate_d5_e2_001_{idx + 1}.txt'
        time_filename = f'dp_saturate_d5_e2_time_001_{idx + 1}.txt'

        f = []
        timev = []
        delta = 1 / cmax
        t = int(math.log2(cmax - cmin)) + 1

        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for e in np.arange(0.1, 0.2, 0.2):
                start_time = time.time()
                res = defaultdict(int)
                epsilon_1 = 7* e / (8 * k * t)
                epsilon_2 = e / (8 * t)
                count = 0
                while count < 10:
                    count += 1
                    S = dp_saturate(item_data, gamma_data, l, cmax, cmin, k, alpha, epsilon1=epsilon_1, epsilon2=epsilon_2)
                    print('S', S)
                    S_v = {i: item_data[i] for i in S}
                    final_utility = [utility(S_v, gamma_data, gamma) for gamma in gamma_data.keys()]
                    print(final_utility)
                    sum_u = min(final_utility)
                    res[e] = res[e] + sum_u
                    res_file.write(f'e={e}, count={count}, res={sum_u}\n')
                f.append((res[e] / 10))
                end_time = time.time()
                timev.append((end_time - start_time) / 10)
            res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')

            # 输出最终结果
            print(f'Results for Dataset {idx + 1}:', f)
            print(f'Time for Dataset {idx + 1}:', timev)



item_path_list = ['../data/foursquare/tky_grid_points16.pkl', '../data/Gowalla/ny_grid_points16.pkl']
gamma_data_list = [
    {1: './df_tky_data/tky_group5_0.npy', 2:'./df_tky_data/tky_group5_1.npy', 3:'./df_tky_data/tky_group5_2.npy', 4:'./df_tky_data/tky_group5_3.npy', 5:'./df_tky_data/tky_group5_4.npy'},
    {1: './df_gowalla_data/gowalla_group5_0.npy', 2: './df_gowalla_data/gowalla_group5_1.npy', 3: './df_gowalla_data/gowalla_group5_2.npy', 4: './df_gowalla_data/gowalla_group5_3.npy', 5:  './df_gowalla_data/gowalla_group5_4.npy'}
]
gamma_list = [1, 2, 3, 4, 5]
cmax_gowalla =138954
cmax_tky = 100000
cmax_list = [cmax_tky, cmax_gowalla]

run_dp_saturate(item_path_list, gamma_data_list, cmax_list, k=5, cmin=0, l=5, alpha=0.05)

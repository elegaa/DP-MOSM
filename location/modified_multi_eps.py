import random
import numpy as np
from collections import defaultdict
import time

from location.utility import utility
from location.dp_mechanism import laplace_mechanism, exponential_mechanism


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
        if not qualities:
            break
        v_i = exponential_mechanism(qualities, epsilon0)
        S[v_i] = potential_spots[v_i]
        current_utility += qualities[v_i]
    return utility(S, gamma_data, gamma)


def dp_multi(potential_spots, T_list, gamma_data, gamma_list, m, Delta, c, k, epsilon1, epsilon2):
    S1 = {}

    for i in range(k):
        A = {}
        noisy_scores = {}
        current_utilities = {}

        for gamma in gamma_list:
            current_utility = utility(S1, gamma_data, gamma)
            current_utilities[gamma] = current_utility
            rho = laplace_mechanism(Delta, epsilon1 / 2)
            noisy_scores[gamma] = current_utility + rho

        gamma_star = min(noisy_scores, key=noisy_scores.get)
        current_utility_star = current_utilities[gamma_star]
        T_star = T_list[gamma_star]

        for key, v in potential_spots.items():
            if v not in S1.values():
                new_A = A.copy()
                new_A[key] = v
                new_utility = utility({**S1, **new_A}, gamma_data, gamma_star)
                marginal_gain = new_utility - current_utility_star
                nu_i = laplace_mechanism(2 * c * Delta, epsilon2 / 2)

                if marginal_gain + nu_i > ((m - 1) / k) * (T_star - current_utility_star):
                    A[key] = v
                if len(A) >= c:
                    break

        if not A:
            remaining_items = {key: v for key, v in potential_spots.items() if v not in S1.values()}
            if not remaining_items:
                break
            random_key, random_value = random.choice(list(remaining_items.items()))
            S1[random_key] = random_value
            continue

        selected_from_A = False
        eval_scores = {}

        for gamma in gamma_list:
            current_utility = utility(S1, gamma_data, gamma)
            rho = laplace_mechanism(Delta, epsilon1 / 2)
            eval_scores[gamma] = current_utility + rho

        gamma_eval = min(eval_scores, key=eval_scores.get)
        current_utility_eval = utility(S1, gamma_data, gamma_eval)
        T_eval = T_list[gamma_eval]

        for key, v in A.items():
            new_S = S1.copy()
            new_S[key] = v
            new_utility = utility(new_S, gamma_data, gamma_eval)
            marginal_gain = new_utility - current_utility_eval
            nu_i = laplace_mechanism(2 * Delta, epsilon2 / 2)

            if marginal_gain + nu_i > ((m - 1) / k) * (T_eval - current_utility_eval):
                selected_from_A = True
                S1[key] = v
                break

        if not selected_from_A:
            random_key, random_value = random.choice(list(A.items()))
            S1[random_key] = random_value

    return S1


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

best_tky1 = {120: (35.685375, 139.75), 118: (35.685375, 139.7025), 137: (35.709, 139.77375), 71: (35.61450000000001, 139.72625), 150: (35.732625000000006, 139.7025), 22: (35.543625000000006, 139.7025), 96: (35.661750000000005, 139.56), 102: (35.661750000000005, 139.7025), 52: (35.590875000000004, 139.655), 105: (35.661750000000005, 139.77375)}
best_tky2 = {120: (35.685375, 139.75), 118: (35.685375, 139.7025), 137: (35.709, 139.77375), 71: (35.61450000000001, 139.72625), 150: (35.732625000000006, 139.7025), 22: (35.543625000000006, 139.7025), 96: (35.661750000000005, 139.56), 102: (35.661750000000005, 139.7025), 52: (35.590875000000004, 139.655), 105: (35.661750000000005, 139.77375)}
best_tky3 = {120: (35.685375, 139.75), 118: (35.685375, 139.7025), 137: (35.709, 139.77375), 71: (35.61450000000001, 139.72625), 150: (35.732625000000006, 139.7025), 22: (35.543625000000006, 139.7025), 96: (35.661750000000005, 139.56), 102: (35.661750000000005, 139.7025), 52: (35.590875000000004, 139.655), 105: (35.661750000000005, 139.77375)}

best_gowalla1 = {168: (40.75251025, -73.979681), 151: (40.724999125, -74.014607125), 136: (40.697488, -73.979681), 185: (40.780021375000004, -73.944754875), 110: (40.64246575, -73.77012425), 187: (40.780021375000004, -73.874902625), 130: (40.697488, -74.18923775), 152: (40.724999125, -73.979681), 184: (40.780021375000004, -73.979681), 217: (40.835043625, -73.944754875)}
best_gowalla2 = {168: (40.75251025, -73.979681), 151: (40.724999125, -74.014607125), 136: (40.697488, -73.979681), 185: (40.780021375000004, -73.944754875), 110: (40.64246575, -73.77012425), 187: (40.780021375000004, -73.874902625), 130: (40.697488, -74.18923775), 152: (40.724999125, -73.979681), 184: (40.780021375000004, -73.979681), 217: (40.835043625, -73.944754875)}
best_gowalla3 = {168: (40.75251025, -73.979681), 151: (40.724999125, -74.014607125), 136: (40.697488, -73.979681), 185: (40.780021375000004, -73.944754875), 110: (40.64246575, -73.77012425), 187: (40.780021375000004, -73.874902625), 130: (40.697488, -74.18923775), 152: (40.724999125, -73.979681), 184: (40.780021375000004, -73.979681), 217: (40.835043625, -73.944754875)}

target_dict_tky = {1: best_tky1, 2: best_tky2, 3: best_tky3}
target_dict_gowalla = {1: best_gowalla1, 2: best_gowalla2, 3: best_gowalla3}

gamma_list = [1, 2, 3]
target_dict_list = [target_dict_tky, target_dict_gowalla]

k = 5
l = len(gamma_list)

for idx, (item_path, gamma_data, target_dict) in enumerate(zip(item_path_list, gamma_data_list, target_dict_list)):
    item_data = np.load(item_path, allow_pickle=True)

    res_filename = f'DP_Multi_eps_results_{idx + 1}.txt'
    time_filename = f'DP_Multi_eps_time_{idx + 1}.txt'

    f = []
    timev = []
    paramter = {
        0: [1 / 4, 1 / 4, 1 / 4, 1 / 4],
        1: [1 / 8, 1 / 8, 3 / 8, 3 / 8],
        2: [3 / 8, 3 / 8, 1 / 8, 1 / 8],
        3: [1 / 8, 1 / 8, 2 / 8, 4 / 8],
        4: [1 / 8, 1 / 8, 4 / 8, 2 / 8]
    }
    res = defaultdict(int)
    e = 1

    with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
        for i in range(len(paramter)):
            res = defaultdict(int)
            count = 0
            print(f'Dataset {idx + 1}, e={e}')
            start_time = time.time()

            while count < 5:
                random.seed(count)
                np.random.seed(count)

                T_list = {
                    gamma: compute_target_value_DP(
                        item_data,
                        gamma_data,
                        k,
                        epsilon0=paramter[i][0] * (e / (k * l)),
                        gamma=gamma
                    ) + laplace_mechanism(1, paramter[i][1] * (e / l))
                    for gamma in gamma_list
                }

                count += 1

                S1 = dp_multi(
                    item_data,
                    T_list,
                    gamma_data,
                    gamma_list,
                    m=1.8,
                    Delta=1,
                    c=4,
                    k=5,
                    epsilon1=paramter[i][2] * e / k,
                    epsilon2=paramter[i][3] * e / k
                )

                final_utility = [utility(S1, gamma_data, gamma) for gamma in gamma_list]
                sum_u = min(final_utility)
                res[i] += sum_u
                res_file.write(f'paramter={paramter[i]},count={count},res={sum_u}\n')

            avg_result = res[i] / 5
            f.append(avg_result)
            end_time = time.time()
            elapsed_time = end_time - start_time
            timev.append(elapsed_time / 5)

        res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
        time_file.write(f'Dataset {idx + 1}, time={timev}\n')
from collections import defaultdict
import time
import numpy as np
import math
from coverage.utility import cover_u, fc
from coverage.dp_mechanism import laplace_mechanism, exponential_mechanism


fc_cache = {}


def multi_objective_greedy_selection(potential_spots, fc_cache, community, gamma_list, k, c,l, epsilon):

    selected_spots = dict()


    for i in range(k):

        best_spot = None
        current_utility = fc(selected_spots,fc_cache, community, gamma_list, c, l)

        gains = {}
        for key, spot in potential_spots.items():
            if key in selected_spots:
                continue
            new_selected_spots = selected_spots.copy()
            new_selected_spots[key] = spot

            new_utility= fc(new_selected_spots,fc_cache, community, gamma_list,c,l)
            # print('new ', new_utility)
            if current_utility == new_utility:
                continue

            marginal_gains = new_utility - current_utility
            gains[key] = marginal_gains

        if gains == {}:

            break

        best_spot = exponential_mechanism(gains, epsilon)
        # print('best spot', best_spot)
        selected_spots[best_spot] = potential_spots[best_spot]

        if best_spot is not None:
            selected_spots[best_spot] = potential_spots[best_spot]
            # print(f"Selected spot {best_spot} with combined gain {gains[best_spot]}")
        else:
            # No more spots can be selected
            # print("No more spots can be selected. Stopping early.")
            break
    return selected_spots

def saturate(potential_spots,community, gamma_list, l, cmax, cmin, k, alpha, epsilon1, epsilon2):
    Abest = dict()
    count = 0

    while (cmax - cmin) > 100:
        count += 1
        print('轮次', count)

        c = (cmin + cmax) / 2
        A_hat = multi_objective_greedy_selection(potential_spots, fc_cache, community, gamma_list,k, c, l, epsilon1)

        if fc(A_hat,fc_cache, community, gamma_list, c, l)+ laplace_mechanism(1,epsilon2) > (1-alpha/l)*c:
            cmin = c
            Abest = A_hat
            # print('Abest', len(Abest))
        else:
            cmax = c
    return Abest


def run_dp_saturate(gamma_list, item_path_list, community_path_list, cmax_list, cmin=0, l=2):
    for idx, (item_path, community_path, cmax) in enumerate(zip(item_path_list, community_path_list, cmax_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)


        res_filename = f'dp_saturate_d2_e2_001_{idx + 1}.txt'
        time_filename = f'dp_saturate_d2_e2_time_001_{idx + 1}.txt'
        f = []
        timev = []
        k = 5
        delta = 1 / cmax
        alpha = 0.05
        t = int(math.log2(cmax - cmin)) + 1
        res = defaultdict(int)
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for e in np.arange(0.1, 0.2, 0.5):
                start_time = time.time()
                count = 0
                print('e', e)
                epsilon1 = 3*e / (4 * k * t)
                epsilon2 = e / (4 * t)
                while count < 10:
                    count += 1
                    S = saturate(graph_data, community, gamma_list, l, cmax, cmin, k, alpha, epsilon1, epsilon2)
                    S_v = {i: graph_data[i] for i in S}
                    final_utility = [len(cover_u(S, community, gamma)) for gamma in gamma_list]
                    sum_u = min(final_utility)
                    print('min', sum_u)
                    res[e] = res[e] + sum_u
                    res_file.write(f'e={e},count={count} ,res={sum_u}')
                f.append(res[e] / 10)
                end_time = time.time()
                timev.append((end_time - start_time) / 10)
            res_file.write(f'Dataset {idx + 1}, avg_res={f}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

            # 输出最终结果
        print(f'Results for Dataset {idx + 1}:', f)
        print(f'Time for Dataset {idx + 1}:', timev)






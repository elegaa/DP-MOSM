import time

import numpy as np
from coverage.utility import cover_u


def select_maximum_coverage(V, community, gamma_list, k):

    S = dict()
    covered_elements = set()


    for _ in range(k):
        best_set = None
        best_gain = 0

        for key, V_prime in V.items():
            if key in S:
                continue

            current_elements = [cover_u(S, community, gamma) for gamma in gamma_list]
            new_selected_spots = S.copy()
            new_selected_spots[key] = V_prime
            new_elements = [cover_u(new_selected_spots, community, gamma) for gamma in gamma_list ]
            gain = sum(len(new_elements[i] - current_elements[i]) for i in range(len(gamma_list)))

            if gain > best_gain:
                best_gain = gain
                best_set = key


        if best_set is None:
            break


        S[best_set] = V[best_set]
        covered_elements.update(V[best_set])

    return S, covered_elements


def run_greedy(gamma_list, item_path_list, community_path_list):
    for idx, (item_path, community_path) in enumerate(zip(item_path_list, community_path_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)

        # 创建文件名，用于存储每个数据集的结果
        res_filename = f'greedy_cover_d5_{idx + 1}.txt'
        time_filename = f'greedy_cover_d5_time_{idx + 1}.txt'
        res = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in range(2,11):
                start_time = time.time()
                S, covered_elements = select_maximum_coverage(graph_data, community, gamma_list, k)
                # print("Selected sets:", S)
                print('venue',S.keys())
                # print("Covered elements:", covered_elements)
                res.append(min(len(cover_u(S, community, gamma)) for gamma in gamma_list))
                end_time = time.time()
                timev.append(end_time-start_time)

            res_file.write(f'Dataset {idx + 1}, res={res}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')


        print(f'Results for Dataset {idx + 1}:', res)
        print(f'Time for Dataset {idx + 1}:', timev)



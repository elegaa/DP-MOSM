from collections import defaultdict
from coverage.MWU import stage2,stage1
from coverage.utility import compute_target_value, cover_u
import numpy as np
import time

def run_df_mwu(item_path_list, community_list, alpha=0.5, delta=0.5, k=5):
    for idx, (item_path, community_dict) in enumerate(zip(item_path_list, community_list)):
        graph_data = np.load(item_path, allow_pickle=True)

        res_filename = f'df_mwu_cover_{idx + 1}.txt'
        time_filename = f'df_mwu_cover_time_{idx + 1}.txt'
        res = []
        timev = []
        epsilon=1
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for i in range(2, 9):
                community = np.load(community_dict[i], allow_pickle=True)
                print('l', i)
                gamma_list = list(range(i))
                l = i
                start_time = time.time()
                target_list = dict()
                for gamma in gamma_list:
                    t1 = compute_target_value(graph_data,community,  k, gamma)
                    target_list[(k, gamma)] = len(t1)
                print(target_list)
                S1 = stage1(graph_data, community, target_list, epsilon, gamma_list, k)
                print('S1', S1)
                X2 = stage2(graph_data, community, target_list, S1, alpha, gamma_list, delta, k)
                final_utility = [len(cover_u(X2, community, gamma)) for gamma in gamma_list]
                sum_u = min(final_utility)
                print('sum', sum_u)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time - start_time)
            res_file.write(f'Dataset {idx + 1}, res={res}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

        print(f'Results for Dataset {idx + 1}:', res)
        print(f'Time for Dataset {idx + 1}:', timev)


from collections import defaultdict
import numpy as np
import math
import time
from coverage.DP_Saturate import saturate
from coverage.utility import cover_u

fc_cache = {}

def run_df_dp_saturate(item_path_list, community_list, cmax_list,cmin=0, k=5, e=4, alpha=0.05):
    for idx, (item_path, community_dict, cmax) in enumerate(zip(item_path_list, community_list, cmax_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        res_filename = f'dfdp_saturate_e4_{idx}.txt'
        time_filename = f'dfdp_saturate_optimal_time_e4_{idx}.txt'
        f = []
        timev = []
        t = int(math.log2(cmax - cmin)) + 1
        res = defaultdict(int)
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for i in range(2, 9):
                start_time = time.time()
                community = np.load(community_dict[i], allow_pickle=True)
                count = 0
                print('l', i)
                gamma_list = list(range(i))
                print(gamma_list)
                epsilon1 = 3*e / (4* k * t)
                print('epsilon1', epsilon1)
                l = i
                epsilon2 = e / (4 * t)
                print('epsilon2', epsilon2)
                while count < 10:
                    count += 1
                    S = saturate(graph_data, community, gamma_list, l, cmax, cmin, k, alpha, epsilon1, epsilon2)
                    S_v = {i: graph_data[i] for i in S}
                    final_utility = [len(cover_u(S, community, gamma)) for gamma in gamma_list]
                    print(final_utility)
                    sum_u = min(final_utility)
                    print('min', sum_u)
                    res[i] = res[i] + sum_u
                    res_file.write(f'count {count},l={l}, res={sum_u}\n')
                f.append(res[i] / 10)
                end_time = time.time()
                timev.append((end_time-start_time)/10)
            res_file.write(f'Dataset {idx + 1}, avg_res={f}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

            print(f'Results for Dataset {idx + 1}:', res)
            print(f'Time for Dataset {idx + 1}:', timev)

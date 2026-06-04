import numpy as np
import math
from location.utility import utility
from location.saturate import saturate
import time

fc_cache = {}

def run_df_saturate(item_path_list,  community_dict_list, cmax_list, cmin=0, k=5):
    for idx, (item_path,community_dict, cmax) in enumerate(zip(item_path_list, community_dict_list, cmax_list)):
        item_data = np.load(item_path, allow_pickle=True)

        res_filename = f'df_saturate_results_{idx + 1}.txt'
        time_filename = f'df_saturate_time_{idx + 1}.txt'

        timev = []
        res = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for i in range(2, 9):
                start_time = time.time()
                gamma_list = list(range(i))
                gamma_data = dict()
                l = i
                for j in range(i):
                    gamma_data.update({j: community_dict[i][j]})
                print('gamma data', gamma_data)
                S = saturate(item_data, gamma_data,l, cmax, cmin, k, alpha=0.05)
                final_utility = [utility(S, gamma_data, gamma) for gamma in gamma_list]
                sum_u = min(final_utility)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time-start_time)
            res_file.write(f'Dataset {idx + 1}, avg_result={res}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')

            print(f'Results for Dataset {idx + 1}:', res)
            print(f'Time for Dataset {idx + 1}:', timev)

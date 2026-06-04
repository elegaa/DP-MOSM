import numpy as np
from coverage.utility import cover_u
from coverage.Saturate import saturate
import time


def run_df_saturate(item_path_list, community_list, cmax_list, cmin=0, k=5):
    for idx, (item_path, community_dict, cmax) in enumerate(zip(item_path_list, community_list, cmax_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        res_filename = f'df_saturate_{idx + 1}.txt'
        time_filename = f'df_saturate_time_{idx + 1}.txt'
        res = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for i in range(2, 9):
                start_time = time.time()
                community = np.load(community_dict[i], allow_pickle=True)
                print('l', i)
                gamma_list = list(range(i))
                l = len(gamma_list)
                S = saturate(graph_data, community, gamma_list, l, cmax, cmin, k, alpha=0.05)
                # print('S',S)
                final_utility = [len(cover_u(S, community, gamma)) for gamma in gamma_list]
                print(final_utility)
                sum_u = min(final_utility)
                print('sum', sum_u)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time-start_time)
            res_file.write(f'Dataset {idx + 1}, res={res}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

            print(f'Results for Dataset {idx + 1}:', res)
            print(f'Time for Dataset {idx + 1}:', timev)



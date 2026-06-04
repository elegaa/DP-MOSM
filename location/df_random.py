from collections import defaultdict
from location.utility import utility
from location.Random import multi_objective_random_selection
import numpy as np
import time

def run_df_random(item_path_list, community_dict_list, k=5):
    for idx, (item_path, community_dict) in enumerate(zip(item_path_list, community_dict_list)):
        item_data = np.load(item_path, allow_pickle=True)

        res_filename = f'df_random_results_{idx + 1}.txt'
        time_filename = f'df_random_time_{idx + 1}.txt'

        f = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for i in range(2, 9):
                start_time = time.time()
                gamma_list = list(range(i))
                gamma_data = dict()
                for j in range(i):
                    gamma_data.update({j: community_dict[i][j]})
                print('gamma data', gamma_data)
                res = defaultdict(int)
                count = 0
                while count < 100:
                    count += 1
                    S = multi_objective_random_selection(item_data, k)
                    final_utility = [utility(S, gamma_data, gamma) for gamma in gamma_list]
                    sum_u = min(final_utility)
                    res[i] = res[i] + sum_u
                f.append(res[i] / 100)
                end_time = time.time()
                timev.append((end_time-start_time)/100)
            res_file.write(f'Dataset {idx + 1}, avg_result={f}\n')
            time_file.write(f'Dataset {idx + 1}, time={timev}\n')

        print(f'Results for Dataset {idx + 1}:', f)
        print(f'Time for Dataset {idx + 1}:', timev)

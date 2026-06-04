import numpy as np
import time
from coverage.utility import cover_u
from coverage.greedy import select_maximum_coverage

def run_df_greedy(item_path_list, community_list):
    for idx, (item_path, community_dict) in enumerate(zip(item_path_list, community_list)):
        graph_data = np.load(item_path, allow_pickle=True)

        res_filename = f'df_greedy_cover_{idx + 1}.txt'
        time_filename = f'df_greedy_cover_time_{idx + 1}.txt'
        res = []
        timev = []
        k = 5
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for i in range(2, 9):
                start_time = time.time()
                community = np.load(community_dict[i], allow_pickle=True)
                gamma_list = list(range(i))
                print('gamma_list', gamma_list)
                l = len(gamma_list)
                S, covered_elements = select_maximum_coverage(graph_data, community, gamma_list, k)
                print('S', S.keys())
                final_utility = [len(cover_u(S, community, gamma)) for gamma in gamma_list]
                sum_u = min(final_utility)
                print('sum', sum_u)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time-start_time)
            res_file.write(f'Dataset {idx + 1}, res={res}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

        print(f'Results for Dataset {idx + 1}:', res)
        print(f'Time for Dataset {idx + 1}:', timev)







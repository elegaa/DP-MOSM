import numpy as np
import random
import time
from collections import defaultdict
from coverage.Random import random_maximum_coverage
from coverage.utility import cover_u

def run_df_random(item_path_list, community_list, k=5):
    for idx, (item_path, community_dict) in enumerate(zip(item_path_list, community_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        res_filename = f'df_random_{idx + 1}.txt'
        time_filename = f'df_random_time_{idx + 1}.txt'
        f = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            res = defaultdict(int)
            for i in range(2, 9):
                start_time = time.time()
                community = np.load(community_dict[i], allow_pickle=True)
                print('l', i)
                gamma_list = list(range(i))
                l = len(gamma_list)
                count = 0
                res = defaultdict(int)
                while count < 100:
                    count += 1
                    random.seed(count+40)
                    np.random.seed(count+40)
                    S, covered_elements = random_maximum_coverage(graph_data, k)
                    final_utility = [len(cover_u(S, community, gamma)) for gamma in gamma_list]
                    print(final_utility)
                    sum_u = min(final_utility)
                    res[i] = res[i] + sum_u
                f.append(res[i] / 100)
                end_time = time.time()
                timev.append((end_time-start_time)/100)
            res_file.write(f'Dataset {idx + 1}, res={f}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')


        print(f'Results for Dataset {idx + 1}:', res)
        print(f'Time for Dataset {idx + 1}:', timev)







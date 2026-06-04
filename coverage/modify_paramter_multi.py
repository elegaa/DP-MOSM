from collections import defaultdict
import numpy as np
import time
from coverage.new_multi_coverage import dp_multigreedy, compute_target_value
from coverage.dp_mechanism import laplace_mechanism
from coverage.utility import cover_u


def run_dp_multi_c(gamma_list, item_path_list, community_path_list, l=None, m=1.9, e=1):
    if l is None:
        l = len(gamma_list)

    for idx, (item_path, community_path) in enumerate(zip(item_path_list, community_path_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)

        res_filename = f'dp_multi_diff_c_{idx + 1}.txt'
        time_filename = f'dp_multi_diff_c_time_{idx + 1}.txt'
        f = []
        timev = []
        res = defaultdict(int)
        k = 5

        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for c in range(2, 11):
                start_time = time.time()
                count = 0
                res[c] = 0
                while count < 5:
                    count += 1
                    target_list = {}
                    for gamma in gamma_list:
                        t1 = compute_target_value(graph_data, community, k, gamma, epsilon=e / (8 * k * l))
                        target_list[(k, gamma)] = len(t1) + laplace_mechanism(1, e / (8 * l))
                    print('targetlist', target_list)
                    S1 = dp_multigreedy(
                        graph_data,
                        community,
                        target_list,
                        m,
                        gamma_list,
                        Delta=1,
                        c=c,
                        k=k,
                        epsilon1=3 * e / (8 * k),
                        epsilon2=3 * e / (8 * k)
                    )
                    final_utility = [len(cover_u(S1, community, gamma)) for gamma in gamma_list]
                    sum_u = min(final_utility)
                    res[c] += sum_u
                    res_file.write(f'c={c},count={count},res={sum_u}\n')
                f.append(res[c] / 5)
                end_time = time.time()
                timev.append((end_time - start_time) / 5)

            res_file.write(f'Dataset {idx + 1}, avg_res={f}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

        print(f'Results for Dataset {idx + 1}:', f)
        print(f'Time for Dataset {idx + 1}:', timev)
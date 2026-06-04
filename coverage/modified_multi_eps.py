from collections import defaultdict
import numpy as np
import time


from coverage.DP_bi import compute_target_value
from coverage.dp_mechanism import laplace_mechanism
from coverage.utility import cover_u


def run_dp_multi_eps(
    gamma_list,
    item_path_list,
    community_path_list,
    solver_func,          
    l=None,
    m=1.9,
    e=1,
    k=5,
    c=10,
    parameter_schemes=None,
    result_prefix='kdp_multi_eps_c10_m19'
):
   

    if l is None:
        l = len(gamma_list)

    if parameter_schemes is None:
        parameter_schemes = {
            0: [1/4, 1/4, 1/4, 1/4],
            1: [1/8, 1/8, 3/8, 3/8],
            2: [3/8, 3/8, 1/8, 1/8],
            3: [1/8, 1/8, 2/8, 4/8],
            4: [1/8, 1/8, 4/8, 2/8],
        }

    for idx, (item_path, community_path) in enumerate(zip(item_path_list, community_path_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)

        res_filename = f'{result_prefix}_{idx}.txt'
        time_filename = f'{result_prefix}_time_{idx}.txt'

        avg_results = []
        avg_times = []
        res = defaultdict(float)

        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for scheme_id, scheme in parameter_schemes.items():
                eps_t_compute = scheme[0]
                eps_t_noise   = scheme[1]
                eps_stage1    = scheme[2]
                eps_stage2    = scheme[3]

                start_time = time.time()
                count = 0

                while count < 5:
                    count += 1
                    target_list = {}

                    for gamma in gamma_list:
                        target_value = compute_target_value(
                            graph_data,
                            community,
                            k,
                            gamma,
                            epsilon=eps_t_compute * (e / (k * l))
                        )

                        noisy_target = len(target_value) + laplace_mechanism(
                            1,
                            eps_t_noise * (e / l)
                        )
                        target_list[(k, gamma)] = noisy_target

                    print('target_list =', target_list)

                    S = solver_func(
                        graph_data,
                        community,
                        target_list,
                        m,
                        gamma_list,
                        Delta=1,
                        c=c,
                        k=k,
                        epsilon1=eps_stage1 * e / k,
                        epsilon2=eps_stage2 * e / k
                    )

                    final_utility = [
                        len(cover_u(S, community, gamma))
                        for gamma in gamma_list
                    ]

              
                    sum_u = min(final_utility)

                    res[scheme_id] += sum_u
                    res_file.write(
                        f'parameter={scheme}, count={count}, '
                        f'final_utility={final_utility}, res={sum_u}\n'
                    )

                avg_results.append(res[scheme_id] / 5)
                end_time = time.time()
                avg_times.append((end_time - start_time) / 5)

            res_file.write(f'Dataset {idx + 1}, avg_res={avg_results}\n')
            time_file.write(f'Dataset {idx + 1}, time={avg_times}\n')

        print(f'Results for Dataset {idx + 1}:', avg_results)
        print(f'Time for Dataset {idx + 1}:', avg_times)
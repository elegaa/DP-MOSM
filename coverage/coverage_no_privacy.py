import time
from collections import defaultdict
import numpy as np

def cover_u(select_v, community, gamma):
    res = set()
    for key, vs in select_v.items():
        for v in vs:
            if community[v] == gamma:
                 res.add(v)
    return res

def greedy_algorithm(potential_spots, k, community, gamma):
    S = {}
    current_utility = cover_u(S, community, gamma)
    for i in range(1, k + 1):
        best_quality = -1
        best_v = None
        for v_key, v in potential_spots.items():
            if v_key not in S:
                new_S = S.copy()
                new_utility = cover_u({**S, v_key: v}, community, gamma)
                quality = len(new_utility.difference(current_utility))
                if quality > best_quality:
                    best_quality = quality
                    best_v = v_key
        if best_v is not None:
            S[best_v] = potential_spots[best_v]
            current_utility = current_utility.union(cover_u({best_v: potential_spots[best_v]}, community, gamma))
    return S

def non_dp_multigreedy(potential_spots, k, community, gamma_list):
    A = dict()
    l = len(gamma_list)

    base = k // l
    rem = k % l

    for idx, gamma in enumerate(gamma_list):
        ki = base + (1 if idx < rem else 0)
        if ki > 0:
            Ai = greedy_algorithm(potential_spots, ki, community, gamma)
            A.update(Ai)

    k_prime = len(A)
    current_utilities = {gamma: cover_u(A, community, gamma) for gamma in gamma_list}

    for i in range(k_prime, k):
        best_gamma = None
        best_v = None
        best_quality = -1

        for gamma in gamma_list:
            current_utility = current_utilities[gamma]
            local_best_quality = -1
            local_best_v = None

            for v_key, v in potential_spots.items():
                if v_key not in A:
                    new_A = A.copy()
                    new_A[v_key] = v
                    new_utility = cover_u(new_A, community, gamma)
                    quality = len(new_utility.difference(current_utility))
                    if quality > local_best_quality:
                        local_best_quality = quality
                        local_best_v = v_key

            if best_gamma is None or len(current_utilities[gamma]) < len(current_utilities[best_gamma]):
                best_gamma = gamma
                best_v = local_best_v
                best_quality = local_best_quality
            elif len(current_utilities[gamma]) == len(current_utilities[best_gamma]) and local_best_quality > best_quality:
                best_gamma = gamma
                best_v = local_best_v
                best_quality = local_best_quality

        if best_v is None:
            break

        A[best_v] = potential_spots[best_v]
        for gamma in gamma_list:
            current_utilities[gamma] = current_utilities[gamma].union(
                cover_u({best_v: potential_spots[best_v]}, community, gamma)
            )

    return A


data_path_list = ['../data/DBLP/CtoR.pkl', '../data/flickr/invert_users.pkl']
community_path_list = ['../data/DBLP/community2.pkl', '../data/flickr/community2.pkl']
gamma_list = [0, 1, 2]

def run_non_dp_multi(gamma_list, item_path_list, community_path_list):
    for idx, (item_path, community_path) in enumerate(zip(item_path_list, community_path_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)
        res_filename = f'non_dpmulti_k_coverage_{idx + 1}.txt'
        time_filename = f'non_dpmulti_k_coverage_time_{idx + 1}.txt'
        f = []
        timev = []
        res = defaultdict(int)

        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in np.arange(2, 11):
                start_time = time.time()
                S1 = non_dp_multigreedy(graph_data, k, community, gamma_list)
                final_utility = [len(cover_u(S1, community, gamma)) for gamma in gamma_list]
                sum_u = min(final_utility)
                res[k] += sum_u
                res_file.write(f'k={k},res={sum_u}\n')
                f.append(res[k])
                end_time = time.time()
                timev.append(end_time - start_time)

            res_file.write(f'Dataset {idx + 1}, avg_res={f}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

run_non_dp_multi(gamma_list, data_path_list, community_path_list)
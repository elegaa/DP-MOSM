import random
import time
from collections import defaultdict

import numpy as np
from dp_mechanism import exponential_mechanism, laplace_mechanism

def cover_u(select_v, community, gamma):
    res = set()
    for key, vs in select_v.items():
        for v in vs:
            if community[v] == gamma:
                res.add(v)
    return res

def greedy_algorithm_EM(potential_spots, k, community, gamma, epsilon):
    S = {}
    current_utility = cover_u(S, community, gamma)
    for i in range(1, k + 1):
        qualities = {}
        for v_key, v in potential_spots.items():
            if v_key not in S:
                new_S = S.copy()
                new_S[v_key] = v
                new_utility = cover_u(new_S, community, gamma)
                quality = len(new_utility.difference(current_utility))
                qualities[v_key] = quality
        if not qualities:
            break
        v_i = exponential_mechanism(qualities, epsilon)
        S[v_i] = potential_spots[v_i]
        current_utility = current_utility.union(cover_u({v_i: potential_spots[v_i]}, community, gamma))
    return S

def dp_multigreedy(potential_spots, k, community, epsilon, budget1, budget2, gamma_list):
    A = {}
    l = len(gamma_list)
    epsilon1 = budget1 * epsilon / k

    base = k // l
    rem = k % l

    for idx, gamma in enumerate(gamma_list):
        ki = base + (1 if idx < rem else 0)
        if ki > 0:
            Ai = greedy_algorithm_EM(potential_spots, ki, community, gamma, epsilon1)
            A.update(Ai)

    k_prime = len(A)
    if k_prime >= k:
        return A

    epsilon2_1 = (1 - budget1) * budget2 * epsilon / (l * k_prime)
    epsilon2_2 = (1 - budget1) * (1 - budget2) * epsilon / k_prime

    current_utility = {gamma: cover_u(A, community, gamma) for gamma in gamma_list}

    for i in range(k_prime, k):
        qualities_all = {}
        noisy_scores = {}

        for gamma in gamma_list:
            qualities = {}
            for v_key, v in potential_spots.items():
                if v_key not in A:
                    new_A = A.copy()
                    new_A[v_key] = v
                    new_utility = cover_u(new_A, community, gamma)
                    quality = len(new_utility.difference(current_utility[gamma]))
                    qualities[v_key] = quality
            qualities_all[gamma] = qualities
            noisy_scores[gamma] = len(current_utility[gamma]) + laplace_mechanism(1, epsilon2_1)

        worst_gamma = min(noisy_scores, key=noisy_scores.get)
        if not qualities_all[worst_gamma]:
            break

        v = exponential_mechanism(qualities_all[worst_gamma], epsilon2_2)
        A[v] = potential_spots[v]

        for gamma in gamma_list:
            current_utility[gamma] = current_utility[gamma].union(
                cover_u({v: potential_spots[v]}, community, gamma)
            )

    return A

data_path_list = ['../data/DBLP/CtoR.pkl', '../data/flickr/invert_users.pkl']
community_path_list = ['../data/DBLP/community2.pkl', '../data/flickr/community2.pkl']
gamma_list = [0, 1, 2]
k = 5
l = len(gamma_list)

def run_dp_multi(gamma_list, item_path_list, community_path_list):
    for idx, (item_path, community_path) in enumerate(zip(item_path_list, community_path_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)

        res_filename = f'dpmulti_optimal_coverage01_{idx + 1}.txt'
        time_filename = f'dpmulti_optimal_coverage01_time_{idx + 1}.txt'
        f = []
        timev = []
        k = 5
        res = defaultdict(int)
        budget1 = 0.9
        budget2 = 0.1

        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for e in np.arange(0.1, 0.2, 0.1):
                start_time = time.time()
                count = 0
                print('epsilon', e)
                while count < 10:
                    count += 1
                    S1 = dp_multigreedy(graph_data, k, community, e, budget1, budget2, gamma_list)
                    final_utility = [len(cover_u(S1, community, gamma)) for gamma in gamma_list]
                    sum_u = min(final_utility)
                    res[e] = res[e] + sum_u
                    res_file.write(f'e={e},count={count},res={sum_u}\n')
                f.append(res[e] / 10)
                end_time = time.time()
                timev.append((end_time - start_time) / 10)

            res_file.write(f'Dataset {idx + 1}, avg_res={f}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

        print(f'Results for Dataset {idx + 1}:', f)
        print(f'Time for Dataset {idx + 1}:', timev)

run_dp_multi(gamma_list, data_path_list, community_path_list)
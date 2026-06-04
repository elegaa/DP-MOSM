from collections import defaultdict
import random
import numpy as np
import time
from coverage.utility import cover_u, compute_target_value


def stage1(potential_spots, community, target_list, epsilon, gamma_list, k):
    S1 = dict()
    for key, v in potential_spots.items():
        if v not in S1.values():
            all_satisfied = True
            for gamma in gamma_list:
                T = target_list[(k, gamma)]
                # print("T",T)
                current_utility = cover_u(S1,community,  gamma)
                new_key = key
                new_S1 = S1.copy()
                new_S1[new_key] = v
                new_utility = cover_u(new_S1, community, gamma)
                # marginal_gain = len(new_utility) - len(current_utility)
                marginal_gain = len(new_utility-current_utility)
                # print('marginal gain', marginal_gain)

                if marginal_gain < (epsilon ** 3) * (T - len(current_utility)):
                    all_satisfied = False
                    break
            if all_satisfied:
                S1.update({key: v})
            if len(S1)>=k:
                break
    return S1

def greedy_algorithm(gt, k):
    sorted_gt = sorted(gt.items(), key=lambda item: item[1], reverse=True)
    # print(sorted_gt)
    return {key: value for key, value in sorted_gt[:k]}

def convert_to_binary_list(Xt, num_locations):
    binary_list = defaultdict(int)
    for location in Xt:
        binary_list[location] = 1
    return binary_list

def stage2(potential_spots, community, target_list, S1, alpha, gamma_list, delta, k):
    num_locations = len(potential_spots)
    T = int(2 * np.log(len(gamma_list)) / (delta ** 2))  # Number of iterations
    lambdas = np.ones(len(gamma_list)) / len(gamma_list)
    X2 = defaultdict(int)
    # print("T",T)
    X = [None] * T
    for t in range(T):
        print('t',t)
        gt = {}
        for key, v in potential_spots.items():
            e_fi = [len(cover_u({**S1, key: v},community, gamma)) / (
                        target_list[(k,gamma)] -len(cover_u(S1, community, gamma))) for gamma in gamma_list]
            gt[key] = sum(lambdas[i] * e_fi[i] for i in range(len(gamma_list)))
        # print('t',t)
        X[t] = greedy_algorithm(gt, k - len(S1))
        res = set()
        for key in X[t].keys():
            res.add(key)
        binary = convert_to_binary_list(res, num_locations)
        for i in binary.keys():
            X2[i] +=1
        X_new = {key: potential_spots[key] for key in X[t].keys()}

        for i in range(len(gamma_list)):
            mt_i = len(cover_u(X_new, community, gamma_list[i])) / (
                        target_list[(k,gamma_list[i])] -len(cover_u(S1, community,  gamma_list[i]))) - alpha
            lambdas[i] *= (1 - delta * mt_i)
        print('lambada', lambdas)
    print('X', X)
    X2 = {key: X2[key]/T for key in X2.keys()}
    selected_keys = swap_rounding(X, k)
    final_solution = {key: potential_spots[key] for key in selected_keys}
    return final_solution

def swap_rounding(X, k):
    """
    Swap Rounding algorithm to obtain a final feasible set from a sequence of probabilistic sets.

    :param X: List of dictionaries, where each dictionary represents a set of location probabilities for each iteration.
    :param k: Target size for the final selected set.
    :return: Final selected set S_T with exactly k elements.
    """

    # Step 1: Initialize S1' by using the first set of probabilities
    initial_probs = X[0]
    S_t_prime = set()

    # Convert the probabilities to a list of (location, probability) pairs, sorted by probability
    fractional_solution = sorted(initial_probs.items(), key=lambda x: -x[1])

    # Randomly select elements based on their probability
    for location, prob in fractional_solution:
        if random.random() < prob:
            S_t_prime.add(location)
        if len(S_t_prime) >= k:
            print(f"Reached target size {k} during initial selection")
            break

    # Step 2: Iteratively apply swap rounding for each subsequent probability distribution
    for t in range(1, len(X)):
        # Get the next set of probabilities
        next_probs = X[t]

        # Get the differences between S_t_prime and the locations in the current iteration
        current_set = set(next_probs.keys())
        diff_t_prime = S_t_prime - current_set  # Elements in S_t_prime not in next_probs
        diff_t = current_set - S_t_prime  # Elements in next_probs not in S_t_prime

        # Convert differences to lists for easier manipulation
        diff_t_prime = list(diff_t_prime)
        diff_t = list(diff_t)

        # Perform swaps based on probabilities
        for i in range(min(len(diff_t_prime), len(diff_t))):
            p_prime = diff_t_prime[i]
            p_double_prime = diff_t[i]

            # Determine the swap probability
            prob = t / (t + 1)

            # Swap elements based on probability
            if random.random() < prob:
                # Add p_prime to S_t+1'
                S_t_prime.add(p_prime)
            else:
                # Remove p_prime from S_t_prime and add p_double_prime
                S_t_prime.discard(p_prime)
                S_t_prime.add(p_double_prime)

    # Step 3: Ensure that the final set size is exactly k
    while len(S_t_prime) > k:
        S_t_prime.remove(random.choice(list(S_t_prime)))
    while len(S_t_prime) < k:
        remaining_elements = set().union(*[set(d.keys()) for d in X]) - S_t_prime
        if remaining_elements:
            S_t_prime.add(random.choice(list(remaining_elements)))

    return S_t_prime

def run_mwu(gamma_list, item_path_list, community_path_list, alpha=0.5, delta=0.5):
    for idx, (item_path, community_path) in enumerate(zip(item_path_list, community_path_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)

        # 创建文件名，用于存储每个数据集的结果
        res_filename = f'mwu_cover_d5_{idx + 1}.txt'
        time_filename = f'mwu_cover_d5_time_{idx + 1}.txt'
        res = []
        timev = []
        epsilon =2
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in range(2, 11):
                print('k', k)
                start_time = time.time()
                target = dict()
                for gamma in gamma_list:
                    t1 = compute_target_value(graph_data, community, k, gamma)
                    target[(k, gamma)] = len(t1)
                print('targetlist', target)
                S1 = stage1(graph_data, community, target,epsilon, gamma_list, k)
                X2 = stage2(graph_data, community,target, S1, alpha, gamma_list, delta, k)
                print('X2', X2.keys())
                final_utility = [len(cover_u(X2, community, gamma)) for gamma in gamma_list]
                print(final_utility)
                sum_u = min(final_utility)
                print('sum', sum_u)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time - start_time)
            res_file.write(f'Dataset {idx + 1}, res={res}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

            # 输出最终结果
        print(f'Results for Dataset {idx + 1}:', res)
        print(f'Time for Dataset {idx + 1}:', timev)


# data_path_list = ['../data/DBLP/CtoR.pkl', '../data/flickr/invert_users.pkl']
# community_path_list = ['../data/DBLP/community5.pkl', '../data/flickr/community5.pkl']
# community_dict_dblp = {2:'../data/DBLP/community2.pkl', 3: '../data/DBLP/community3.pkl', 4: '../data/DBLP/community4.pkl', 5: '../data/DBLP/community5.pkl', 6: '../data/DBLP/community6.pkl', 7: '../data/DBLP/community7.pkl', 8: '../data/DBLP/community8.pkl'}
# community_dict_flickr = {2:'../data/flickr/community2.pkl', 3: '../data/flickr/community3.pkl', 4: '../data/flickr/community4.pkl', 5: '../data/flickr/community5.pkl', 6: '../data/flickr/community6.pkl', 7: '../data/flickr/community7.pkl', 8: '../data/flickr/community8.pkl'}
# community_list = [community_dict_dblp, community_dict_flickr]
# gamma_list = [0,1,2,3,4]
# for idx, (item_path, community_path) in enumerate(zip(data_path_list, community_path_list)):
#     print('item_path',item_path)
#     item_data = np.load(item_path, allow_pickle=True)
#     community = np.load(community_path, allow_pickle=True)
#     k=10
#     for gamma in gamma_list:
#         res = compute_target_value(item_data,community, k, gamma)
#         print(res)

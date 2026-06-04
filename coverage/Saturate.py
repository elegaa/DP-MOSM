import numpy as np
import time
import math
from coverage.utility import cover_u, fc

# 缓存字典，存储已经计算过的 fc 值
fc_cache = {}
def multi_objective_greedy_selection(potential_spots, community, gamma_list, k, c,l):
    # Initialize the set of selected spots
    selected_spots = dict()

    # Run the greedy algorithm k times
    for i in range(k):
        best_spot = None
        best_combined_gain = float('-inf')  # Initialize with a very small number
        current_utility = fc(selected_spots,fc_cache, community, gamma_list, c, l)
        print('current', current_utility)
        # Iterate over all potential spots
        for key, spot in potential_spots.items():
            if key in selected_spots:
                continue  # Skip spots that are already selected
            # Copy the current selected spots and add the current spot
            new_selected_spots = selected_spots.copy()
            new_selected_spots[key] = spot
            new_utility= fc(new_selected_spots, fc_cache, community, gamma_list, c, l)
            if current_utility == new_utility:
                continue
            # Calculate the combined marginal gain using the weighted sum of all objectives
            marginal_gains = new_utility - current_utility
            # Update if this spot has a better combined marginal gain
            if marginal_gains > best_combined_gain:
                best_combined_gain = marginal_gains
                best_spot = key

        if best_spot is not None:
            selected_spots[best_spot] = potential_spots[best_spot]
            print(f"Selected spot {best_spot} with combined gain {best_combined_gain}")
        else:
            # No more spots can be selected
            print("No more spots can be selected. Stopping early.")
            break
    return selected_spots

def saturate(potential_spots,community, gamma_list, l, cmax, cmin, k, alpha):
    Abest = dict()

    while (cmax - cmin) >= 100: #设施一个合适的固定值
        # Step 3: Compute the middle point of cmin and cmax
        c = (cmin + cmax) / 2
        print('c',c)

        A_hat = multi_objective_greedy_selection(potential_spots, community, gamma_list, k, c, l)

        if fc(A_hat, fc_cache, community, gamma_list, c, l) > (1-alpha/l)*c:
            cmin = c
            Abest = A_hat
            print('Abest', len(Abest))
        else:
            cmax = c
    return Abest

def run_saturate(gamma_list, item_path_list, community_path_list, cmax_list, cmin=0,l=2):
    for idx, (item_path, community_path, cmax) in enumerate(zip(item_path_list, community_path_list, cmax_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)

        # 创建文件名，用于存储每个数据集的结果
        res_filename = f'saturate_cover_d5_{idx + 1}.txt'
        time_filename = f'saturate_cover_d5_time_{idx + 1}.txt'
        res = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            for k in range(2,11):
                start_time = time.time()
                S = saturate(graph_data, community, gamma_list, l, cmax, cmin, k, alpha=0.05)
                print('S',S.keys())
                final_utility = [len(cover_u(S,community, gamma)) for gamma in gamma_list]
                print(final_utility)
                sum_u = min(final_utility)
                res.append(sum_u)
                end_time = time.time()
                timev.append(end_time-start_time)
                print('sum',sum_u)
            res_file.write(f'Dataset {idx + 1}, res={res}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

                # 输出最终结果
        print(f'Results for Dataset {idx + 1}:', res)
        print(f'Time for Dataset {idx + 1}:', timev)

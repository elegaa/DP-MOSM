import numpy as np
import random
from collections import defaultdict
import time
from utility import cover_u



def random_maximum_coverage(V,k):
    S = dict()  # 最终选出的集合索引
    covered_elements = set() # 被覆盖的元素集合
    potential_keys = list(V.keys())
    # 贪心地选择 k 个集合
    for _ in range(k):
        # print('k',k)
        random_spot = random.choice(potential_keys)
        S[random_spot] = V[random_spot]
        potential_keys.remove(random_spot)
        covered_elements.update(V[random_spot])

    return S, covered_elements

def run_random(item_path_list, community_path_list, gamma_list):
    for idx, (item_path, community_path) in enumerate(zip(item_path_list, community_path_list)):
        graph_data = np.load(item_path, allow_pickle=True)
        community = np.load(community_path, allow_pickle=True)
        # 创建文件名，用于存储每个数据集的结果
        res_filename = f'random_cover_d5_{idx + 1}.txt'
        time_filename = f'random_cover_d5_time_{idx + 1}.txt'
        f = []
        timev = []
        with open(res_filename, 'w') as res_file, open(time_filename, 'w') as time_file:
            res = defaultdict(int)
            for k in range(2,11):
                count = 0
                start_time = time.time()
                while count <100:
                    count += 1
                    random.seed(count)
                    np.random.seed(count)
                    S, covered_elements = random_maximum_coverage(graph_data, k)
                    final_utility = [len(cover_u(S, community, gamma)) for gamma in gamma_list]
                    sum_u = min(final_utility)
                    res[k] += sum_u
                # print("Covered elements:", covered_elements)
                f.append(int(res[k]/100))
                end_time = time.time()
                timev.append((end_time - start_time)/100)
            res_file.write(f'Dataset {idx + 1}, res={f}\n')
            time_file.write(f'Dataset {idx + 1},time={timev}\n')

                # 输出最终结果
        print(f'Results for Dataset {idx + 1}:', res)
        print(f'Time for Dataset {idx + 1}:', timev)

data_path_list = ['../data/DBLP/CtoR.pkl', '../data/flickr/invert_users.pkl']
community_path_list = ['../data/DBLP/community5.pkl', '../data/flickr/community5.pkl']
gamma_list = [0,1,2,3,4]
run_random(data_path_list, community_path_list, gamma_list)
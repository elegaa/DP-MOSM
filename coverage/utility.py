import numpy as np

def cover_u(select_v, community, gamma):
    res = set()
    for key, vs in select_v.items():
        for v in vs:
            if community[v] == gamma:
                 res.add(v)
    return res

def fc(selected_spots, fc_cache, community, gamma_list, c, l):

    spots_key = tuple(sorted(selected_spots.keys()))


    if (spots_key, c, l) in fc_cache:
        return fc_cache[(spots_key, c, l)]


    result = sum(min(len(cover_u(selected_spots, community, gamma)), c) for gamma in gamma_list) / l
    fc_cache[(spots_key, c, l)] = result
    return result

def compute_target_value(potential_spots, community, k, gamma):
    S = dict()
    current_utility = set()

    for _ in range(k):
        best_spot = None
        best_gain = -np.inf
        key_to_add = None

        for key, v in potential_spots.items():
            if key in S:
                continue
            new_S = S.copy()
            new_S[key] = v
            new_utility = cover_u(new_S, community, gamma)

            gain = max(0, len(new_utility - current_utility))

            if gain > best_gain:
                best_gain = gain
                best_spot = v
                key_to_add = key


        if key_to_add is not None:
            S[key_to_add] = best_spot
            current_utility = S[key_to_add]  # 增量更新效用值

    return cover_u(S, community, gamma)

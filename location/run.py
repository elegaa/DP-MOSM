
# from saturate import run_saturate
from df_mwu import run_df_mwu

item_path_list = ['../data/Gowalla/ny_grid_points16.pkl']
gamma_data_list = [
    {1: './df_tky_data/tky_group2_0.npy', 2: './df_tky_data/tky_group2_1.npy'},
    {1: './df_gowalla_data/gowalla_group2_0.npy', 2: './df_gowalla_data/gowalla_group2_1.npy'}
]
community_dict_gowalla = {2: ['./df_gowalla_data/gowalla_group2_0.npy', './df_gowalla_data/gowalla_group2_1.npy'],
                  3: ['./df_gowalla_data/gowalla_group3_0.npy', './df_gowalla_data/gowalla_group3_1.npy', './df_gowalla_data/gowalla_group3_2.npy'],
                  4: ['./df_gowalla_data/gowalla_group4_0.npy', './df_gowalla_data/gowalla_group4_1.npy', './df_gowalla_data/gowalla_group4_2.npy', './df_gowalla_data/gowalla_group4_3.npy'],
                  5: ['./df_gowalla_data/gowalla_group5_0.npy', './df_gowalla_data/gowalla_group5_1.npy', './df_gowalla_data/gowalla_group5_2.npy', './df_gowalla_data/gowalla_group5_3.npy', './df_gowalla_data/gowalla_group5_4.npy'],
                  6: ['./df_gowalla_data/gowalla_group6_0.npy', './df_gowalla_data/gowalla_group6_1.npy', './df_gowalla_data/gowalla_group6_2.npy', './df_gowalla_data/gowalla_group6_3.npy', './df_gowalla_data/gowalla_group6_4.npy', './df_gowalla_data/gowalla_group6_5.npy'],
                  7: ['./df_gowalla_data/gowalla_group7_0.npy', './df_gowalla_data/gowalla_group7_1.npy', './df_gowalla_data/gowalla_group7_2.npy', './df_gowalla_data/gowalla_group7_3.npy', './df_gowalla_data/gowalla_group7_4.npy', './df_gowalla_data/gowalla_group7_5.npy', './df_gowalla_data/gowalla_group7_6.npy'],
                  8: ['./df_gowalla_data/gowalla_group8_0.npy', './df_gowalla_data/gowalla_group8_1.npy', './df_gowalla_data/gowalla_group8_2.npy', './df_gowalla_data/gowalla_group8_3.npy', './df_gowalla_data/gowalla_group8_4.npy', './df_gowalla_data/gowalla_group8_5.npy' ,'./df_gowalla_data/gowalla_group8_6.npy' ,'./df_gowalla_data/gowalla_group8_7.npy']}
community_dict_tky = {2: ['./df_tky_data/tky_group2_0.npy', './df_tky_data/tky_group2_1.npy'],
                  3: ['./df_tky_data/tky_group3_0.npy', './df_tky_data/tky_group3_1.npy', './df_tky_data/tky_group3_2.npy'],
                  4: ['./df_tky_data/tky_group4_0.npy', './df_tky_data/tky_group4_1.npy', './df_tky_data/tky_group4_2.npy', './df_tky_data/tky_group4_3.npy'],
                  5: ['./df_tky_data/tky_group5_0.npy', './df_tky_data/tky_group5_1.npy', './df_tky_data/tky_group5_2.npy', './df_tky_data/tky_group5_3.npy', './df_tky_data/tky_group5_4.npy'],
                  6: ['./df_tky_data/tky_group6_0.npy', './df_tky_data/tky_group6_1.npy', './df_tky_data/tky_group6_2.npy', './df_tky_data/tky_group6_3.npy', './df_tky_data/tky_group6_4.npy', './df_tky_data/tky_group6_5.npy'],
                  7: ['./df_tky_data/tky_group7_0.npy', './df_tky_data/tky_group7_1.npy', './df_tky_data/tky_group7_2.npy', './df_tky_data/tky_group7_3.npy', './df_tky_data/tky_group7_4.npy', './df_tky_data/tky_group7_5.npy', './df_tky_data/tky_group7_6.npy'],
                  8: ['./df_tky_data/tky_group8_0.npy', './df_tky_data/tky_group8_1.npy', './df_tky_data/tky_group8_2.npy', './df_tky_data/tky_group8_3.npy', './df_tky_data/tky_group8_4.npy', './df_tky_data/tky_group8_5.npy' ,'./df_tky_data/tky_group8_6.npy' ,'./df_tky_data/tky_group8_7.npy']}
community_dict_list = [community_dict_gowalla]
gamma_list = [1, 2]
cmax_gowalla =138954
cmax_tky = 100000
cmax_list = [cmax_tky, cmax_gowalla]

# run_greedy(gamma_list,item_path_list,gamma_data_list)
# run_saturate(gamma_list, item_path_list, gamma_data_list, cmax_list, cmin=0, l=2)
run_df_mwu(item_path_list, community_dict_list, alpha=0.5, k=5)

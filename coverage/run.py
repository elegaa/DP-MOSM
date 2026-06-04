# from coverage.greedy import run_greedy
# from coverage.df.df_greedy import run_df_greedy
from Random import run_random
# data_path_list = ['../data/DBLP/CtoR.pkl', '../data/flickr/invert_users.pkl']
# community_path_list = ['../data/DBLP/community2.pkl', '../data/flickr/community2.pkl']
# gamma_list = [0,1]
# cmax_flickr = 138954
# cmax_dblp = 704738
data_path_list = ['../data/DBLP/CtoR.pkl', '../data/flickr/invert_users.pkl']
community_path_list = ['../data/DBLP/community2.pkl', '../data/flickr/community2.pkl']
gamma_list = [0,1,2,3,4]
cmax_flickr = 138954
cmax_dblp = 704738
cmax_list = [cmax_dblp, cmax_flickr]
community_dict_dblp = {2:'../data/DBLP/community2.pkl', 3: '../data/DBLP/community3.pkl', 4: '../data/DBLP/community4.pkl', 5: '../data/DBLP/community5.pkl', 6: '../data/DBLP/community6.pkl', 7: '../data/DBLP/community7.pkl', 8: '../data/DBLP/community8.pkl'}
community_dict_flickr = {2:'../data/flickr/community2.pkl', 3: '../data/flickr/community3.pkl', 4: '../data/flickr/community4.pkl', 5: '../data/flickr/community5.pkl', 6: '../data/flickr/community6.pkl', 7: '../data/flickr/community7.pkl', 8: '../data/flickr/community8.pkl'}
community_list = [community_dict_dblp, community_dict_flickr]
# run_greedy(gamma_list, data_path_list, community_path_list)
# run_multi(gamma_list, data_path_list, community_path_list)
run_random(data_path_list, community_path_list)
# run_saturate(gamma_list, data_path_list, community_path_list, cmax_list, cmin=0,l=2)

# run_mwu(gamma_list, data_path_list, community_path_list, alpha=0.5, delta=0.5)
# run_df_mwu(data_path_list, community_list, alpha=0.5, delta=0.5, k=5)
# run_dp_multi_eps(gamma_list, data_path_list, community_path_list, l=2, m=1.9, e=1)
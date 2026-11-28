from __future__ import division
import numpy as np
# import tensorflow as tf
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import multiprocessing
import threading
import os
from random import choice
from time import sleep
from time import time
import tf_slim as slim
import scipy.signal
import struct
from collections import defaultdict
from AC_Net import AC_Net
# from DeepRMCSA_Agent import DeepRMCSA_Agent
from DeepRMCSA_Agent_modified import DeepRMCSA_Agent
import sys
from tensorflow.python.client import device_lib  # 导入device_lib用于获取设备信息

# author Xiaoliang Chen, xlichen@ucdavis.edu
# copyright NGNS lab @ucdavis

# key features: uniform/nonuniform traffic distribution; window-based training; policy embedded with epsilon-greedy approach

# Set random seed for reproducibility
SEED = 42
np.random.seed(SEED)
tf.set_random_seed(SEED)
import random
random.seed(SEED)

# -----------------------------------------------------------
def get_available_cpus():
	local_device_protos = device_lib.list_local_devices()  # 获取本地设备列表
	return len([x for x in local_device_protos if x.device_type == 'CPU'])  # 统计CPU数量

print("Num CPUs Available: ", get_available_cpus())
print("Python version: ", sys.version)

linkmap_1 = defaultdict(lambda:defaultdict(lambda:None)) # Topology: NSFNet
linkmap_1[1][2] = (0, 1050)
linkmap_1[2][1] = (3, 1050)
linkmap_1[1][3] = (1, 1500)
linkmap_1[3][1] = (6, 1500)
linkmap_1[1][8] = (2, 2400)
linkmap_1[8][1] = (22, 2400)

linkmap_1[2][3] = (4, 600)
linkmap_1[3][2] = (7, 600)
linkmap_1[2][4] = (5, 750)
linkmap_1[4][2] = (9, 750)
linkmap_1[3][6] = (8, 1800)
linkmap_1[6][3] = (15, 1800)

linkmap_1[4][5] = (10, 600)
linkmap_1[5][4] = (12, 600)
linkmap_1[4][11] = (11, 1950)
linkmap_1[11][4] = (32, 1950)
linkmap_1[5][6] = (13, 1200)
linkmap_1[6][5] = (16, 1200)
linkmap_1[5][7] = (14, 600)
linkmap_1[7][5] = (19, 600)

linkmap_1[6][10] = (17, 1050)
linkmap_1[10][6] = (29, 1050)
linkmap_1[6][14] = (18, 1800)
linkmap_1[14][6] = (41, 1800)
linkmap_1[7][8] = (20, 750)
linkmap_1[8][7] = (23, 750)
linkmap_1[7][10] = (21, 1350)
linkmap_1[10][7] = (30, 1350)

linkmap_1[8][9] = (24, 750)
linkmap_1[9][8] = (25, 750)
linkmap_1[9][10] = (26, 750)
linkmap_1[10][9] = (31, 750)
linkmap_1[9][12] = (27, 300)
linkmap_1[12][9] = (35, 300)
linkmap_1[9][13] = (28, 300)
linkmap_1[13][9] = (38, 300)

linkmap_1[11][12] = (33, 600)
linkmap_1[12][11] = (36, 600)
linkmap_1[11][13] = (34, 750)
linkmap_1[13][11] = (39, 750)
linkmap_1[12][14] = (37, 300)
linkmap_1[14][12] = (42, 300)
linkmap_1[13][14] = (40, 150)
linkmap_1[14][13] = (43, 150)

nonuniform = False #True
# traffic distrition, when non-uniform traffic is considered
trafic_dis = [[0, 2, 1, 1, 1, 4, 1, 1, 2, 1, 1, 1, 1, 1],
					  [2, 0, 2, 1, 8, 2, 1, 5, 3, 5, 1, 5, 1, 4],
					  [1, 2, 0, 2, 3, 2, 11, 20, 5, 2, 1, 1, 1, 2],
					  [1, 1, 2, 0, 1, 1, 2, 1, 2, 2, 1, 2, 1, 2],
					  [1, 8, 3, 1, 0, 3, 3, 7, 3, 3, 1, 5, 2, 5],
					  [4, 2, 2, 1, 3, 0, 2, 1, 2, 2, 1, 1, 1, 2],
					  [1, 1, 11, 2, 3, 2, 0, 9, 4, 20, 1, 8, 1, 4],
					  [1, 5, 20, 1, 7, 1, 9, 0, 27, 7, 2, 3, 2, 4],
					  [2, 3, 5, 2, 3, 2, 4, 27, 0, 75, 2, 9, 3, 1],
					  [1, 5, 2, 2, 3, 2, 20, 7, 75, 0, 1, 1, 2, 1],
					  [1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 0, 2, 1, 61],
					  [1, 5, 1, 2, 5, 1, 8, 3, 9, 1, 2, 0, 1, 81],
					  [1, 1, 1, 1, 2, 1, 1, 2, 3, 2, 1, 1, 0, 2],
					  [1, 4, 2, 2, 5, 2, 4, 4, 0, 1, 61, 81, 2, 0]]

prob = np.array(trafic_dis)/np.sum(trafic_dis)

LINK_NUM_1 = 44
NODE_NUM_1 = 14

# linkmap_2 = defaultdict(lambda: defaultdict(lambda: None)) # Topology: COST239
#
# link_id = 0  # 编号从0开始
# edges = [
#     (1,2,900),(1,3,780),(1,4,1100),(1,8,2620),
#     (2,3,600),(2,5,800),(2,6,1200),(2,7,1640),(2,9,2180),
#     (3,4,420),(3,5,440),(3,7,1860),
#     (4,5,780),(4,8,1520),(4,9,1320),
#     (5,6,700),(5,10,1460),
#     (6,7,640),(6,10,1130),(6,11,1460),
#     (7,11,1640),
#     (8,9,780),(8,10,1480),
#     (9,10,680),(9,11,1320)
#     (10,11,640)
# ]
#
# for u,v,length in edges:
#     # u -> v
#     linkmap_2[u][v] = (link_id, length)
#     link_id += 1
#     # v -> u
#     linkmap_2[v][u] = (link_id, length)
#     link_id += 1
#
# LINK_NUM_2 = 52   # 总链路数（双向链路数量，每个方向算一条，共30条单向链路）
# NODE_NUM_2 = 11

linkmap = linkmap_1
LINK_NUM = LINK_NUM_1
NODE_NUM = NODE_NUM_1

model2_flag = 0 # number of future time slots to look into

N = 10 # number of paths each src-dest pair
M = 1 # first M starting FS allocation positions are considered
k_path = 5
C = 7  # 纤芯数量
n_actions = k_path * M * C

# we do not input ttl
x_dim_p = NODE_NUM*2 + k_path * (1 + C * (2*M + 2) + model2_flag*3)
x_dim_v = x_dim_p   # 价值网络输入一致
num_layers = 5
layer_size = 128
regu_scalar = 1e-4

max_cpu = 16

lambda_req = 40
lambda_time = [25]
SLOT_TOTAL = 100

len_lambda_time = len(lambda_time)

gamma = 0.95 # penalty on future reward
episode_size = 1000 # number of requests in each episode
batch_size = 400  # probably smaller value, e.g., 50, would be better for higher blocking probability (see JLT)

# generate source and destination pairs
Src_Dest_Pair = []
prob_arr = []
for ii in range(NODE_NUM):
	for jj in range(NODE_NUM):
		if ii != jj:
			prob_arr.append(prob[ii][jj])
			temp = []
			temp.append(ii+1)
			temp.append(jj+1)
			Src_Dest_Pair.append(temp)
num_src_dest_pair = len(Src_Dest_Pair)
prob_arr[-1] += 1 - sum(prob_arr)

Candidate_Paths = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:None)))       #Candidate_Paths[i][j][k]:the k-th path from i to j
fp = open('Src_Dst_Paths.dat','rb')
for ii in range(1,NODE_NUM*NODE_NUM+1):#NODE_NUM*NODE_NUM import precalculated paths (in terms of path_links)
#    temp_path = []
	if ii%NODE_NUM == 0:
		i = ii//NODE_NUM
		j = (ii%NODE_NUM) + NODE_NUM
	else:
		i = (ii//NODE_NUM) + 1
		j = ii%NODE_NUM

	temp_num = []
	for tt in range(N):
		temp_num += list (struct.unpack("i"*1,fp.read(4*1)))# temp_num[0]: the node-num of path k

	if i != j:
		for k in range(N):
			temp_path = list(struct.unpack("i"*temp_num[k],fp.read(4*temp_num[k])))
			Candidate_Paths[i][j][k] = temp_path # note, if there are less than N paths for certain src-dest pairs, then the last a few values of temp_num equate to '0'
fp.close()
# -----------------------------------------------------------

load_model = False#True
model_path = 'model-0.1'

tf.reset_default_graph()
gpu_options=tf.GPUOptions(allow_growth = True)

with tf.device("/cpu:0"):
	# global_episodes = tf.Variable(0, dtype = tf.int32, name = 'global_episodes', trainable = False)
	global_episodes = tf.Variable(0, dtype= tf.int32 , name='global_episodes', trainable=False)
	trainer = tf.train.AdamOptimizer(learning_rate = 1e-5)
	#trainer = tf.train.RMSPropOptimizer(learning_rate = 1e-5, decay = 0.99, epsilon = 0.0001)
	master_network = AC_Net(scope = 'global',
							trainer = None,
							x_dim_p = x_dim_p,
							x_dim_v = x_dim_v,
							n_actions = n_actions,
							num_layers = num_layers,
							layer_size = layer_size,
							regu_scalar = regu_scalar) # Generate global network
	num_agents = 16 #multiprocessing.cpu_count() # Set workers to number of available CPU threads
	if num_agents > max_cpu:
		num_agents = max_cpu # as most assign max_cpu CPUs
	agents = []
	# Create worker classes
	for i in range(num_agents):
		agents.append(DeepRMCSA_Agent(i, trainer, linkmap, LINK_NUM, NODE_NUM, SLOT_TOTAL, k_path, M, C, lambda_req, lambda_time, len_lambda_time, gamma, episode_size, batch_size, Src_Dest_Pair, Candidate_Paths, num_src_dest_pair, model_path, global_episodes, regu_scalar, x_dim_p, x_dim_v, n_actions, num_layers, layer_size, model2_flag, nonuniform, prob_arr))
	saver = tf.train.Saver(max_to_keep = 5)

#with tf.Session(config=tf.ConfigProto(allow_soft_placement = True, gpu_options=gpu_options,)) as sess:
with tf.Session(config=tf.ConfigProto(device_count={"CPU": 16}, inter_op_parallelism_threads=1,\
									  intra_op_parallelism_threads=1,)) as sess:
#with tf.Session() as sess:
	coord = tf.train.Coordinator()
	if load_model == True:
		ckpt = tf.train.get_checkpoint_state(model_path)
		saver.restore(sess,ckpt.model_checkpoint_path)
	else:
		sess.run(tf.global_variables_initializer())

	# Start the "rmsa" process for each agent in a separate threat.
	agent_threads = []
	for agent in agents:
		agent_rmsa = lambda: agent.rmsa(sess, coord, saver)
		t = threading.Thread(target=(agent_rmsa))
		t.start()
		sleep(0.5)
		agent_threads.append(t)
	coord.join(agent_threads)
	import time
	time.sleep(0.5)
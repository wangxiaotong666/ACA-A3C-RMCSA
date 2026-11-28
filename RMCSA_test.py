"""
独立验证脚本：测试已训练的7芯RMCSA模型
- 不进行任何训练（无梯度更新）
- 可自由设置业务到达率 (lambda_req)
- 持续模拟指定数量的请求，输出阻塞率、串扰、利用率等统计指标
- 需要与训练时相同的 AC_Net.py, DeepRMCSA_Agent.py 以及候选路径文件 Src_Dst_Paths.dat
"""

from __future__ import division
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import random
import math
from collections import defaultdict
from time import time
import struct
import os

# 导入自定义网络和智能体类（需要与训练代码在同一目录）
from AC_Net import AC_Net
from DeepRMCSA_Agent import DeepRMCSA_Agent

# -----------------------------------------------------------
# 1. 随机种子（可固定，方便复现）
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.set_random_seed(SEED)

# -----------------------------------------------------------
# 2. 拓扑定义（必须与训练一致）
linkmap = defaultdict(lambda: defaultdict(lambda: None))
# NSFNet
linkmap[1][2] = (0, 1050)
linkmap[2][1] = (3, 1050)
linkmap[1][3] = (1, 1500)
linkmap[3][1] = (6, 1500)
linkmap[1][8] = (2, 2400)
linkmap[8][1] = (22, 2400)
linkmap[2][3] = (4, 600)
linkmap[3][2] = (7, 600)
linkmap[2][4] = (5, 750)
linkmap[4][2] = (9, 750)
linkmap[3][6] = (8, 1800)
linkmap[6][3] = (15, 1800)
linkmap[4][5] = (10, 600)
linkmap[5][4] = (12, 600)
linkmap[4][11] = (11, 1950)
linkmap[11][4] = (32, 1950)
linkmap[5][6] = (13, 1200)
linkmap[6][5] = (16, 1200)
linkmap[5][7] = (14, 600)
linkmap[7][5] = (19, 600)
linkmap[6][10] = (17, 1050)
linkmap[10][6] = (29, 1050)
linkmap[6][14] = (18, 1800)
linkmap[14][6] = (41, 1800)
linkmap[7][8] = (20, 750)
linkmap[8][7] = (23, 750)
linkmap[7][10] = (21, 1350)
linkmap[10][7] = (30, 1350)
linkmap[8][9] = (24, 750)
linkmap[9][8] = (25, 750)
linkmap[9][10] = (26, 750)
linkmap[10][9] = (31, 750)
linkmap[9][12] = (27, 300)
linkmap[12][9] = (35, 300)
linkmap[9][13] = (28, 300)
linkmap[13][9] = (38, 300)
linkmap[11][12] = (33, 600)
linkmap[12][11] = (36, 600)
linkmap[11][13] = (34, 750)
linkmap[13][11] = (39, 750)
linkmap[12][14] = (37, 300)
linkmap[14][12] = (42, 300)
linkmap[13][14] = (40, 150)
linkmap[14][13] = (43, 150)

LINK_NUM = 44
NODE_NUM = 14

# 流量分布（非均匀时使用，此处仅作占位，可设为 None 使用均匀分布）
nonuniform = False
traffic_dis = [[0, 2, 1, 1, 1, 4, 1, 1, 2, 1, 1, 1, 1, 1],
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
prob = np.array(traffic_dis) / np.sum(traffic_dis)

# 源-目的对列表
Src_Dest_Pair = []
prob_arr = []
for i in range(NODE_NUM):
    for j in range(NODE_NUM):
        if i != j:
            prob_arr.append(prob[i][j])
            Src_Dest_Pair.append([i + 1, j + 1])
num_src_dest_pair = len(Src_Dest_Pair)
prob_arr[-1] += 1 - sum(prob_arr)  # 浮点修正

# 加载候选路径
Candidate_Paths = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: None)))
fp = open('Src_Dst_Paths.dat', 'rb')
for ii in range(1, NODE_NUM * NODE_NUM + 1):
    if ii % NODE_NUM == 0:
        i = ii // NODE_NUM
        j = (ii % NODE_NUM) + NODE_NUM
    else:
        i = (ii // NODE_NUM) + 1
        j = ii % NODE_NUM
    temp_num = []
    for tt in range(10):  # 最大路径数 N=10
        temp_num += list(struct.unpack("i" * 1, fp.read(4 * 1)))
    if i != j:
        for k in range(10):
            temp_path = list(struct.unpack("i" * temp_num[k], fp.read(4 * temp_num[k])))
            Candidate_Paths[i][j][k] = temp_path
fp.close()

# -----------------------------------------------------------
# 3. 超参数（必须与训练时完全一致）
model2_flag = 0
N = 10          # 候选路径总数（实际用 k_path 条）
M = 1           # 频谱块选择参数
k_path = 5      # 智能体使用的候选路径数
n_actions = k_path * M * 7   # 路径 × 块序号 × 芯数 (7芯)
C = 7

# 状态维度计算（无对向链路特征）
per_path_feat = 1 + C * (2 * M + 2)   # FS数 + 7芯*(2*M个块特征 + 总可用 + 平均块大小)
x_dim_p = NODE_NUM * 2 + k_path * per_path_feat
x_dim_v = x_dim_p

num_layers = 5
layer_size = 128
regu_scalar = 1e-4

# 业务参数（可修改）
lambda_req = 6          # 请求到达率（泊松），越大负载越高
lambda_time = [25]      # 服务时间均值列表
SLOT_TOTAL = 100
len_lambda_time = len(lambda_time)

gamma = 0.95
episode_size = 1000    # 此处仅用于模型保存间隔，测试时不用

batch_size = 400

# 模型路径
model_path = 'model-0.0'
load_model = True
dummy_trainer = tf.train.AdamOptimizer(0.0)  # 虚拟优化器，不实际更新

# -----------------------------------------------------------
# 4. 构建计算图，仅用于推理
tf.reset_default_graph()
with tf.device("/cpu:0"):
    global_episodes = tf.Variable(0, dtype=tf.int32, name='global_episodes', trainable=False)
    # 创建全局网络（训练时不使用，仅为了变量命名空间）
    master_network = AC_Net(scope='global',
                            trainer=dummy_trainer,
                            x_dim_p=x_dim_p,
                            x_dim_v=x_dim_v,
                            n_actions=n_actions,
                            num_layers=num_layers,
                            layer_size=layer_size,
                            regu_scalar=regu_scalar)
    # 创建一个本地网络（用于推理，参数将从保存的模型中恢复）
    local_network = AC_Net(scope='test_agent',
                           trainer=dummy_trainer,
                           x_dim_p=x_dim_p,
                           x_dim_v=x_dim_v,
                           n_actions=n_actions,
                           num_layers=num_layers,
                           layer_size=layer_size,
                           regu_scalar=regu_scalar)
    # 建立从 global 到 local 的参数复制操作
    update_local_ops = []
    for v_global, v_local in zip(tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, 'global'),
                                 tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, 'test_agent')):
        update_local_ops.append(v_local.assign(v_global))

saver = tf.train.Saver(tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, 'global'))

# -----------------------------------------------------------
# 5. 辅助类：复用 DeepRMSA_Agent 的资源管理功能，但去掉训练逻辑
class TestAgent(DeepRMCSA_Agent):
    """继承原有Agent，仅保留推理和资源管理功能，移除训练相关方法"""
    def __init__(self, *args, **kwargs):
        super(TestAgent, self).__init__(*args, **kwargs)
        # 覆盖训练相关属性，避免不必要的操作
        self.episode_buffer = []
        self.episode_rewards = []
        self.episode_blocking = []
        self.episode_mean_values = []

    def update_target_graph(self, *args):
        return []   # 测试时不需要

    def discount(self, x):
        return x    # 不会被调用

    def train(self, *args):
        pass        # 不会被调用

# -----------------------------------------------------------
# 6. 主测试循环
# 批量模式复用的测试智能体缓存：TF图在模块加载时只建一次，
# TestAgent构造时会向图里添加 agent_0 作用域的网络变量，
# 若每次 run_test 都新建智能体，第二次就会报
# "ValueError: Variable agent_0/... already exists"，故只在首次创建并复用
_cached_test_agent = None

def run_test(total_requests=100000, lambda_req=40.0, warmup_requests=3000, greedy=False):
    """
    运行测试并支持预热请求
    :param total_requests: 模拟的总请求数（用于统计）
    :param lambda_req: 请求到达率（平均每秒到达的请求数）
    :param warmup_requests: 预热请求数（在统计开始前运行，用于让资源状态达到稳态）
    :param greedy: True=纯贪心argmax；False=按策略概率采样（与训练时行为一致，训练中epsilon≈1几乎总是采样）
    """
    print(f"开始验证：总请求数={total_requests}, 到达率={lambda_req}, 预热请求={warmup_requests}")
    start_time = time()

    with tf.Session() as sess:
        # 恢复模型参数
        ckpt = tf.train.get_checkpoint_state(model_path)
        if not ckpt or not ckpt.model_checkpoint_path:
            raise FileNotFoundError("未找到模型检查点文件，请确认 model-0.0/ 目录下有训练好的模型")
        saver.restore(sess, ckpt.model_checkpoint_path)
        print(f"成功加载模型：{ckpt.model_checkpoint_path}")

        # 将全局参数复制到本地网络
        sess.run(update_local_ops)

        # 创建测试智能体实例（传入 trainer=None，因为我们不更新）；批量模式下复用同一个实例
        global _cached_test_agent
        if _cached_test_agent is None:
            _cached_test_agent = TestAgent(0, dummy_trainer, linkmap, LINK_NUM, NODE_NUM, SLOT_TOTAL,
                                           k_path, M, C, lambda_req, lambda_time, len_lambda_time,
                                           gamma, episode_size, batch_size, Src_Dest_Pair,
                                           Candidate_Paths, num_src_dest_pair, model_path,
                                           global_episodes, regu_scalar, x_dim_p, x_dim_v, n_actions,
                                           num_layers, layer_size, model2_flag, nonuniform, prob_arr)
            # 将本地网络替换为刚创建的推理网络
            _cached_test_agent.local_network = local_network
        test_agent = _cached_test_agent
        # 初始化资源表
        test_agent.slot_map = [[[1 for _ in range(SLOT_TOTAL)] for _ in range(C)] for _ in range(LINK_NUM)]
        test_agent.slot_map_t = [[[0 for _ in range(SLOT_TOTAL)] for _ in range(C)] for _ in range(LINK_NUM)]
        test_agent.request_set = {}
        test_agent.crosstalk_history = []

        # 统计变量（仅用于正式测量）
        num_blocked = 0
        total_reward = 0
        resource_util_samples = []
        crosstalk_samples = []
        req_id = 0
        time_to = 0

        # 内部函数：运行若干请求，可选择是否收集统计数据（用于预热）
        def process_requests(n_requests, collect_stats=True, progress_label="处理"):
            nonlocal num_blocked, total_reward, resource_util_samples, crosstalk_samples, req_id, time_to
            for step in range(n_requests):
                # 释放过期请求
                (test_agent.slot_map, test_agent.request_set, test_agent.slot_map_t) = \
                    test_agent.release(test_agent.slot_map, test_agent.request_set, test_agent.slot_map_t, time_to)

                # 生成下一个请求的到达间隔
                time_to = 0
                while time_to == 0:
                    time_to = np.random.exponential(1.0 / lambda_req)

                # 生成请求属性
                if test_agent.nonuniform:
                    sd_id = np.random.choice(num_src_dest_pair, p=test_agent.prob_arr)
                    src, dst = Src_Dest_Pair[sd_id]
                else:
                    idx = np.random.randint(0, num_src_dest_pair)
                    src, dst = Src_Dest_Pair[idx]

                bandwidth = np.random.randint(25, 101)
                service_time = np.random.choice(test_agent.lambda_time)
                ttl = 0
                while ttl == 0 or ttl >= service_time * 2:
                    ttl = np.random.exponential(service_time)

                # ---------- 构建状态特征 ----------
                src_onehot = node_onehot[src - 1]
                dst_onehot = node_onehot[dst - 1]
                input_feature = src_onehot + dst_onehot

                for x in range(k_path):
                    path = test_agent._get_path(src, dst, Candidate_Paths, x)
                    if not path or len(path) == 0:
                        input_feature.extend(all_nega_ones)
                        continue

                    path_len = test_agent.cal_len(path)
                    num_FS = test_agent.cal_FS(bandwidth, path_len)
                    # 所需FS数归一化
                    input_feature.append((num_FS - 5.5) / 3.5)

                    path_links = test_agent.calclink(path)

                    # 每个纤芯的特征
                    for core in range(C):
                        slot_temp = test_agent.get_core_slot_temp(path_links, core)
                        (flag, slotflag, slotscontinue) = test_agent.mark_vector(slot_temp, 1)
                        if not slotscontinue:
                            slotscontinue = [0]
                        if flag == 0 or np.max(slotscontinue) < num_FS:
                            # 不可用
                            input_feature.extend([-1.0] * (2 * M + 2))
                        else:
                            idx = np.where(np.array(slotscontinue) >= num_FS)[0]
                            for jj in range(M):
                                if len(idx) > jj:
                                    input_feature.append(2 * (slotflag[idx[jj]] - 0.5 * SLOT_TOTAL) / SLOT_TOTAL)
                                    input_feature.append((slotscontinue[idx[jj]] - 8) / 8)
                                else:
                                    input_feature.extend([-1.0, -1.0])
                            input_feature.append(2 * (sum(slotscontinue) - 0.5 * SLOT_TOTAL) / SLOT_TOTAL)
                            input_feature.append((np.mean(slotscontinue) - 4) / 4)

                # 转换为 numpy
                input_array = np.reshape(np.array(input_feature, dtype=np.float32), (1, x_dim_p))

                # ---------- 前向传播，获取动作概率 ----------
                prob_dist = sess.run(local_network.policy,
                                     feed_dict={local_network.Input_p: input_array})
                # 与训练时一致：按策略概率采样（训练中epsilon≈1，几乎总是采样而非argmax）
                if greedy:
                    action_id = int(np.argmax(prob_dist[0]))
                else:
                    action_id = int(np.random.choice(len(prob_dist[0]), p=prob_dist[0]))

                # ---------- 动作解码 ----------
                path_id = action_id // (M * C)
                remainder = action_id % (M * C)
                FS_id = remainder // C
                core_id = remainder % C

                # 执行分配
                path = test_agent._get_path(src, dst, Candidate_Paths, path_id)
                if not path or len(path) == 0:
                    blocking = 1
                else:
                    path_len = test_agent.cal_len(path)
                    num_FS = test_agent.cal_FS(bandwidth, path_len)
                    path_links = test_agent.calclink(path)
                    slot_temp = test_agent.get_core_slot_temp(path_links, core_id)
                    (flag, fs_start, fs_end) = test_agent.judge_availability(slot_temp, num_FS, FS_id)
                    if flag == 1:
                        # 占用频谱
                        for link in path_links:
                            for s in range(fs_start, fs_end + 1):
                                test_agent.slot_map[link][core_id][s] = 0
                        # 记录请求（TTL, 路径, 频谱, 芯）
                        test_agent.request_set[req_id] = [list(path_links), fs_start, fs_end, ttl, path_len, core_id]
                        blocking = 0
                    else:
                        blocking = 1

                # ---------- 计算奖励（用于统计，不影响决策） ----------
                if blocking == 1:
                    reward = -1.0
                else:
                    crosstalk_risk = test_agent.calculate_crosstalk_risk(
                        path_links, fs_start, fs_end, path_len, core_id)
                    frag_penalty = test_agent.calculate_fragmentation_penalty(path_links, core_id)
                    reward = test_agent.calculate_modulation_based_reward(path_links, path_len, 0)
                    reward -= 1.5 * crosstalk_risk
                    reward -= 1.0 * frag_penalty
                    # 记录串扰
                    if collect_stats:
                        test_agent.crosstalk_history.append(crosstalk_risk)
                        crosstalk_samples.append(crosstalk_risk)

                if collect_stats:
                    if blocking:
                        num_blocked += 1
                    total_reward += reward

                    # 记录资源利用率（占用率）
                    total_slots = LINK_NUM * C * SLOT_TOTAL
                    util = 1.0 - np.sum(test_agent.slot_map) / total_slots
                    resource_util_samples.append(util)

                req_id += 1

                # 进度提示
                if (step + 1) % 10000 == 0 and collect_stats:
                    elapsed = time() - start_time
                    cur_bp = num_blocked / (req_id if req_id else 1)
                    print(f"{progress_label} {step+1}/{n_requests} 请求, 当前阻塞率: {cur_bp:.4f}, 耗时: {elapsed:.1f}s")

        # 动作与源目 one-hot 编码
        node_onehot = np.diag([1.0] * NODE_NUM).tolist()
        # 无效路径占位符
        all_nega_ones = [-1.0] * per_path_feat

        # 动作分布统计（诊断用：观察策略是否塌缩到少数动作）
        action_hist = {}

        # 正式统计前先跑预热请求（不计入统计，让资源占用达到稳态）
        if warmup_requests > 0:
            process_requests(warmup_requests, collect_stats=False, progress_label="预热")
            print(f"预热完成（{warmup_requests} 个请求），开始正式统计...")

        # 模拟循环
        for step in range(total_requests):
            # 释放过期请求
            (test_agent.slot_map, test_agent.request_set, test_agent.slot_map_t) = \
                test_agent.release(test_agent.slot_map, test_agent.request_set, test_agent.slot_map_t, time_to)

            # 生成下一个请求的到达间隔
            time_to = 0
            while time_to == 0:
                time_to = np.random.exponential(1.0 / lambda_req)

            # 生成请求属性
            if test_agent.nonuniform:
                sd_id = np.random.choice(num_src_dest_pair, p=test_agent.prob_arr)
                src, dst = Src_Dest_Pair[sd_id]
            else:
                idx = np.random.randint(0, num_src_dest_pair)
                src, dst = Src_Dest_Pair[idx]

            bandwidth = np.random.randint(25, 101)
            service_time = np.random.choice(test_agent.lambda_time)
            ttl = 0
            while ttl == 0 or ttl >= service_time * 2:
                ttl = np.random.exponential(service_time)

            # ---------- 构建状态特征 ----------
            src_onehot = node_onehot[src - 1]
            dst_onehot = node_onehot[dst - 1]
            input_feature = src_onehot + dst_onehot

            for x in range(k_path):
                path = test_agent._get_path(src, dst, Candidate_Paths, x)
                if not path or len(path) == 0:
                    input_feature.extend(all_nega_ones)
                    continue

                path_len = test_agent.cal_len(path)
                num_FS = test_agent.cal_FS(bandwidth, path_len)
                # 所需FS数归一化
                input_feature.append((num_FS - 5.5) / 3.5)

                path_links = test_agent.calclink(path)

                # 每个纤芯的特征
                for core in range(C):
                    slot_temp = test_agent.get_core_slot_temp(path_links, core)
                    (flag, slotflag, slotscontinue) = test_agent.mark_vector(slot_temp, 1)
                    if not slotscontinue:
                        slotscontinue = [0]
                    if flag == 0 or np.max(slotscontinue) < num_FS:
                        # 不可用
                        input_feature.extend([-1.0] * (2 * M + 2))
                    else:
                        idx = np.where(np.array(slotscontinue) >= num_FS)[0]
                        for jj in range(M):
                            if len(idx) > jj:
                                input_feature.append(2 * (slotflag[idx[jj]] - 0.5 * SLOT_TOTAL) / SLOT_TOTAL)
                                input_feature.append((slotscontinue[idx[jj]] - 8) / 8)
                            else:
                                input_feature.extend([-1.0, -1.0])
                        input_feature.append(2 * (sum(slotscontinue) - 0.5 * SLOT_TOTAL) / SLOT_TOTAL)
                        input_feature.append((np.mean(slotscontinue) - 4) / 4)

            # 转换为 numpy
            input_array = np.reshape(np.array(input_feature, dtype=np.float32), (1, x_dim_p))

            # ---------- 前向传播，获取动作概率 ----------
            prob_dist = sess.run(local_network.policy,
                                 feed_dict={local_network.Input_p: input_array})
            # 与训练时一致：按策略概率采样（训练中epsilon≈1，几乎总是采样而非argmax）
            if greedy:
                action_id = int(np.argmax(prob_dist[0]))
            else:
                action_id = int(np.random.choice(len(prob_dist[0]), p=prob_dist[0]))
            action_hist[action_id] = action_hist.get(action_id, 0) + 1

            # ---------- 动作解码 ----------
            path_id = action_id // (M * C)
            remainder = action_id % (M * C)
            FS_id = remainder // C
            core_id = remainder % C

            # 执行分配
            path = test_agent._get_path(src, dst, Candidate_Paths, path_id)
            if not path or len(path) == 0:
                blocking = 1
            else:
                path_len = test_agent.cal_len(path)
                num_FS = test_agent.cal_FS(bandwidth, path_len)
                path_links = test_agent.calclink(path)
                slot_temp = test_agent.get_core_slot_temp(path_links, core_id)
                (flag, fs_start, fs_end) = test_agent.judge_availability(slot_temp, num_FS, FS_id)
                if flag == 1:
                    # 占用频谱
                    for link in path_links:
                        for s in range(fs_start, fs_end + 1):
                            test_agent.slot_map[link][core_id][s] = 0
                    # 记录请求（TTL, 路径, 频谱, 芯）
                    test_agent.request_set[req_id] = [list(path_links), fs_start, fs_end, ttl, path_len, core_id]
                    blocking = 0
                else:
                    blocking = 1

            # ---------- 计算奖励（用于统计，不影响决策） ----------
            if blocking == 1:
                reward = -1.0
            else:
                crosstalk_risk = test_agent.calculate_crosstalk_risk(
                    path_links, fs_start, fs_end, path_len, core_id)
                frag_penalty = test_agent.calculate_fragmentation_penalty(path_links, core_id)
                reward = test_agent.calculate_modulation_based_reward(path_links, path_len, 0)
                reward -= 1.5 * crosstalk_risk
                reward -= 1.0 * frag_penalty
                # 记录串扰
                test_agent.crosstalk_history.append(crosstalk_risk)
                crosstalk_samples.append(crosstalk_risk)

            if blocking:
                num_blocked += 1
            total_reward += reward

            # 记录资源利用率（占用率）
            total_slots = LINK_NUM * C * SLOT_TOTAL
            util = 1.0 - np.sum(test_agent.slot_map) / total_slots
            resource_util_samples.append(util)

            req_id += 1

            # 进度提示
            if (step + 1) % 10000 == 0:
                elapsed = time() - start_time
                cur_bp = num_blocked / (step + 1)
                print(f"已处理 {step+1}/{total_requests} 请求, 当前阻塞率: {cur_bp:.4f}, 耗时: {elapsed:.1f}s")

        # ---------- 最终统计 ----------
        total_elapsed = time() - start_time
        final_bp = num_blocked / total_requests
        avg_reward = total_reward / total_requests
        avg_util = np.mean(resource_util_samples)
        avg_crosstalk = np.mean(crosstalk_samples) if crosstalk_samples else 0.0
        max_util = np.max(resource_util_samples)
        min_util = np.min(resource_util_samples)

        print("\n========== 验证结果 ==========")
        print(f"总请求数:        {total_requests}")
        print(f"到达率 λ:        {lambda_req}")
        print(f"阻塞率:          {final_bp:.6f}")
        print(f"平均奖励:        {avg_reward:.6f}")
        print(f"平均串扰风险:    {avg_crosstalk:.6f}")
        print(f"平均资源利用率:  {avg_util:.6f}  (占用率)")
        print(f"利用率范围:      [{min_util:.6f}, {max_util:.6f}]")
        print(f"总耗时:          {total_elapsed:.2f} 秒")
        # 动作分布（若只用了极少数动作，说明策略塌缩/欠训练）
        top_actions = sorted(action_hist.items(), key=lambda kv: -kv[1])[:10]
        print(f"动作分布 top10:  {[(int(a), c) for a, c in top_actions]}")
        print(f"使用动作种类数:  {len(action_hist)} / {n_actions}")
        print("==============================")

        # 可选：将详细数据保存到文件
        with open('test_results.txt', 'w') as f:
            f.write(f"lambda_req: {lambda_req}\n")
            f.write(f"blocking_prob: {final_bp}\n")
            f.write(f"avg_crosstalk: {avg_crosstalk}\n")
            f.write(f"avg_utilization: {avg_util}\n")
            f.write(f"avg_reward: {avg_reward}\n")

        # 返回本轮结果，供多到达率批量实验汇总
        return {
            'lambda_req': lambda_req,
            'blocking_prob': final_bp,
            'avg_crosstalk': avg_crosstalk,
            'avg_utilization': avg_util,
            'avg_reward': avg_reward,
        }

# -----------------------------------------------------------
# 7. 入口：可修改 total_requests 和 lambda_req 的值
if __name__ == "__main__":
    # 支持从命令行传入参数：total_requests, lambda_req, warmup_requests
    import argparse

    parser = argparse.ArgumentParser(description='Run RMCSA test with optional warmup requests')
    parser.add_argument('--total_requests', type=int, default=100000,
                        help='Number of requests to simulate for statistics (default: 100000)')
    parser.add_argument('--lambda_req', type=float, default=60.0,
                        help='Request arrival rate (default: 60.0)')
    parser.add_argument('--lambdas', type=str, nargs='+', default='40,44,48,52,56,60',
                        help='多个到达率，两种写法均可：--lambdas 40,44,48,52,56,60 或 --lambdas 40 44 48 52 56 60'
                             '（PowerShell 会把裸逗号列表拆成多个参数，nargs="+" 两种格式都能接收）')
    parser.add_argument('--warmup_requests', type=int, default=3000,
                        help='Number of warmup requests to run before collecting stats (default: 3000)')
    parser.add_argument('--greedy', action='store_true',
                        help='Use pure greedy argmax action selection (default: sample from policy like training)')
    parser.add_argument('--model_path', type=str, default='model-self_adaptive(0.01)',
                        help='模型目录（默认 model-self_adaptive）；训练若在同时进行，建议指定固定快照目录以保证各组实验用同一模型')

    args = parser.parse_args()
    # 覆盖模块级 model_path，run_test 引用的是模块级变量
    model_path = args.model_path
    if args.lambdas:
        # 批量模式：依次运行多个到达率实验，最后汇总对比
        # args.lambdas 可能是字符串（默认值或引号包裹）也可能是列表（nargs='+' 收集的多个参数），统一处理
        raw_lambdas = args.lambdas if isinstance(args.lambdas, (list, tuple)) else [args.lambdas]
        lambda_list = []
        for token in raw_lambdas:
            lambda_list.extend(float(x) for x in str(token).split(',') if x.strip())
        print(f"批量实验计划：lambda_req = {lambda_list}，共 {len(lambda_list)} 次\n")
        results = []
        for lam in lambda_list:
            res = run_test(total_requests=args.total_requests, lambda_req=lam,
                           warmup_requests=args.warmup_requests, greedy=args.greedy)
            results.append(res)
        # 汇总表
        print("\n========== 多到达率实验汇总 ==========")
        print(f"{'lambda':>8}\t{'阻塞率':>12}\t{'平均串扰':>12}\t{'平均利用率':>12}\t{'平均奖励':>12}")
        for r in results:
            print(f"{r['lambda_req']:>8.0f}\t{r['blocking_prob']:>12.6f}\t"
                  f"{r['avg_crosstalk']:>12.6f}\t{r['avg_utilization']:>12.6f}\t{r['avg_reward']:>12.6f}")
        with open('test_results_sweep.txt', 'w') as f:
            f.write("lambda_req\tblocking_prob\tavg_crosstalk\tavg_utilization\tavg_reward\n")
            for r in results:
                f.write(f"{r['lambda_req']:.0f}\t{r['blocking_prob']:.6f}\t{r['avg_crosstalk']:.6f}\t"
                        f"{r['avg_utilization']:.6f}\t{r['avg_reward']:.6f}\n")
        print("汇总已保存到 test_results_sweep.txt")
    else:
        run_test(total_requests=args.total_requests, lambda_req=args.lambda_req,
                 warmup_requests=args.warmup_requests, greedy=args.greedy)

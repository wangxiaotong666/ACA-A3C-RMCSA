from __future__ import division
from collections import defaultdict
import struct
import types
import string

import json
import numpy as np
import math
import copy
import random
import datetime
import tf_slim as slim
from AC_Net import AC_Net
import threading
import multiprocessing
# import tensorflow as tf
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import tf_slim as slim
import scipy.signal
from random import choice
from time import sleep
from time import time
from collections import defaultdict
from collections import deque

class DeepRMCSA_Agent():

    def __init__(self,
                 id,
                 trainer,
                 linkmap,
                 LINK_NUM,
                 NODE_NUM,
                 SLOT_TOTAL,
                 k_path,
                 M,
                 C,
                 lambda_req,
                 lambda_time,
                 len_lambda_time,
                 gamma,
                 episode_size,
                 batch_size,
                 Src_Dest_Pair,
                 Candidate_Paths,
                 num_src_dest_pair,
                 model_path,
                 global_episodes,
                 regu_scalar,
                 x_dim_p,
                 x_dim_v,
                 n_actions,
                 num_layers,
                 layer_size,
                 model2_flag,
                 nonuniform,
                 prob_arr,
                 ref_blocking_rate=0.0377,
                 ref_crosstalk_risk=0.180375319,
                 initial_crosstalk_penalty= 0,
                 adaptive_adjustment_rate=0.01):
        # Set random seed for reproducibility in each agent
        SEED = 42 + id  # Use different seed for each agent to avoid synchronization
        np.random.seed(SEED)
        random.seed(SEED)
        # Note: TensorFlow seed is set globally in the main file

        self.name = 'agent_' + str(id)
        self.trainer = trainer
        self.linkmap = linkmap
        self.LINK_NUM = LINK_NUM
        self.NODE_NUM = NODE_NUM
        self.SLOT_TOTAL = SLOT_TOTAL
        self.k_path = k_path
        self.M = M
        self.C = C
        self.lambda_req = lambda_req
        self.lambda_time = lambda_time
        self.len_lambda_time = len_lambda_time
        self.gamma = gamma
        self.episode_size = episode_size
        self.batch_size = batch_size
        self.Src_Dest_Pair = Src_Dest_Pair
        self.Candidate_Paths = Candidate_Paths
        self.num_src_dest_pair = num_src_dest_pair
        self.model_path = model_path
        self.model2_flag = model2_flag
        self.nonuniform = nonuniform
        self.prob_arr = prob_arr
        self.global_episodes = global_episodes #
        self.increment = self.global_episodes.assign_add(1)
        self.episode_rewards = []
        self.episode_blocking = []
        self.episode_mean_values = []
        self.summary_writer = tf.summary.FileWriter("train_" + self.name)
        #
        self.x_dim_p = x_dim_p
        self.x_dim_v = x_dim_v
        self.n_actions = n_actions

        # 串扰风险自适应调整参数
        self.ref_blocking_rate = ref_blocking_rate
        self.ref_crosstalk_risk = ref_crosstalk_risk
        self.crosstalk_penalty = initial_crosstalk_penalty
        self.adaptive_adjustment_rate = adaptive_adjustment_rate
        self.adaptive_adjustment_history = deque(maxlen=1000)  # 记录最近1000次调整历史
        self.performance_history = deque(maxlen=1000)  # 记录最近1000次性能数据
        self.penalty_history = []  # 记录惩罚系数变化历史
        self.episode_history = []  # 记录对应的episode编号

        self.local_network = AC_Net(scope = self.name,
                                    trainer = self.trainer,
                                    x_dim_p = self.x_dim_p,
                                    x_dim_v = self.x_dim_v,
                                    n_actions = self.n_actions,
                                    num_layers = num_layers,
                                    layer_size = layer_size,
                                    regu_scalar = regu_scalar)
        self.update_local_ops = self.update_target_graph('global',self.name)
        # 定义七芯六边形相邻关系（0:中心，1~6:周围顺时针）
        self.num_cores = C
        self.core_neighbors = {
            0: [1, 2, 3, 4, 5, 6],
            1: [0, 2, 6],
            2: [0, 1, 3],
            3: [0, 2, 4],
            4: [0, 3, 5],
            5: [0, 4, 6],
            6: [0, 5, 1]
        }
        self.link_length = {}
        for src in self.linkmap:
            for dst in self.linkmap[src]:
                lid, length = self.linkmap[src][dst]
                self.link_length[lid] = length
        # 三维频谱映射：link -> core -> slot
        self.slot_map = [[[1 for _ in range(self.SLOT_TOTAL)]
                          for _ in range(self.num_cores)]
                         for _ in range(self.LINK_NUM)]
        self.slot_map_t = [[[0 for _ in range(self.SLOT_TOTAL)]
                            for _ in range(self.num_cores)]
                           for _ in range(self.LINK_NUM)]
        self.service_time = self.lambda_time[np.random.randint(0, self.len_lambda_time)]
        self.lambda_intervals = 1/self.lambda_req # average time interval between request
        self.request_set = {}
        self.his_slotmap = []
        self.crosstalk_history = []
        # self.all_ones = [[1 for x in range(self.LINK_NUM)] for y in range(self.LINK_NUM)] # (flag-slicing)
        # self.all_negones = [[0 for x in range(self.LINK_NUM)] for y in range(self.LINK_NUM)] # (flag-slicing)
        # 新增：帕累托前沿记录
        self.pareto_points = []  # 存储 (blocking_rate, crosstalk_risk, episode)
        self.pareto_frontier = []  # 存储帕累托最优点的索引
        self.best_tradeoff_points = []  # 存储最佳权衡点

    def update_target_graph(self, from_scope, to_scope):
        from_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, from_scope)
        to_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, to_scope)

        op_holder = []
        for from_var,to_var in zip(from_vars,to_vars):
            op_holder.append(to_var.assign(from_var))
        return op_holder

    def _get_path (self, src,dst,Candidate_Paths,k): # get path k of from src->dst
        if src == dst:
            print('error: _get_path()')
            path = []
        else:
            path = Candidate_Paths[src][dst][k]
            if path is None:
                return None
        return path
	
    def calclink(self, p):  # map path to links
        path_link = []
        for a,b in zip(p[:-1],p[1:]):
            k = self.linkmap[a][b][0]
            path_link.append(k)
        return path_link

    def get_core_slot_temp(self, path_links, core):
        """返回路径上指定纤芯的频谱可用性向量（AND操作）"""
        slot_temp = [1] * self.SLOT_TOTAL
        for link in path_links:
            for s in range(self.SLOT_TOTAL):
                slot_temp[s] &= self.slot_map[link][core][s]
        return slot_temp

    def mark_vector(self, vector,default):
        le = len(vector)
        flag = 0
        slotscontinue = []
        slotflag = []

        ii = 0
        while ii <= le-1: 
            tempvector = vector[ii:le]
            default_counts = tempvector.count(default)
            if default_counts == 0:
                break
            else:
                a = tempvector.index(default)
                ii += a
                flag += 1
                slotflag.append(ii)
                m = vector[ii+1:le]
                m_counts = m.count(1-default)
                if m_counts != 0:
                    n = m.index(1-default)
                    slotcontinue = n+1
                    slotscontinue.append(slotcontinue)
                    ii += slotcontinue
                else:
                    slotscontinue.append(le-ii)
                    break
        return flag, slotflag, slotscontinue
	
    def judge_availability(self, slot_temp,current_slots,FS_id):
        (flag, slotflag, slotscontinue) = self.mark_vector(slot_temp,1)
        fs = -1
        fe = -1
        if flag>0:
            n = len(slotscontinue)
            flag_availability = 0 # Initialized to be unavailable
            t = 0
            for i in range(n):
                if slotscontinue[i] >= current_slots:
                    if t == FS_id:
                        fs = slotflag[i]
                        fe = slotflag[i] + current_slots - 1
                        flag_availability = 1
                        return flag_availability, fs, fe
                    t += 1
            return flag_availability, fs, fe
        else:
            flag_availability = 0
        return flag_availability, fs, fe
	
    def update_slot_map_for_committing_wp(self, slot_map, current_wp_link, current_fs, current_fe, slot_map_t, current_TTL): # update slotmap, mark allocated FS' as occupied
        for ll in current_wp_link:
            for s in range(current_fs,current_fe + 1):
                assert slot_map[ll][s] == 1
                '''assert slot_map_t[ll][s] == 0'''
                slot_map[ll][s] = 0
                '''slot_map_t[ll][s] = current_TTL'''
        return slot_map, slot_map_t

    def update_slot_map_for_releasing_wp(self, path_links, fs_start, fs_end, core):
        for link in path_links:
            for s in range(fs_start, fs_end + 1):
                assert self.slot_map[link][core][s] == 0
                self.slot_map[link][core][s] = 1
	
    def release(self, slot_map, request_set, slot_map_t, time_to):  # update slotmap to release FS' occupied by expired requests
        if request_set:
            # update slot_map_t
            '''for ii in range(self.LINK_NUM):
                for jj in range(self.SLOT_TOTAL):
                    if slot_map_t[ii][jj] > time_to:
                        slot_map_t[ii][jj] -= time_to
                    elif slot_map_t[ii][jj] > 0:
                        slot_map_t[ii][jj] = 0'''           
            #
            del_id = []
            for rr in request_set:
                request_set[rr][3] -= time_to # request_set[rr][3] is TTL
                if request_set[rr][3] <= 0:
                    current_wp_link = request_set[rr][0]
                    fs_wp = request_set[rr][1]
                    fe_wp = request_set[rr][2]
                    # release slots on the working path of the request
                    core_wp = request_set[rr][5]
                    self.update_slot_map_for_releasing_wp(current_wp_link, fs_wp, fe_wp, core_wp)
                    del_id.append(rr)
            for ii in del_id:
                del request_set[ii]
        return  slot_map, request_set, slot_map_t

    def cal_len(self, path):
        path_len = 0
        for a,b in zip(path[:-1],path[1:]):
            path_len += self.linkmap[a][b][1]
        return path_len
	
    def cal_FS(self, bandwidth, path_len):
        if path_len <= 625:
            num_FS = math.ceil(bandwidth/(4*12.5))+1 # 1 as guard band FS
        elif path_len <= 1250:
            num_FS = math.ceil(bandwidth/(3*12.5))+1
        elif path_len <= 2500:
            num_FS = math.ceil(bandwidth/(2*12.5))+1
        else:
            num_FS = math.ceil(bandwidth/(1*12.5))+1
        return int(num_FS)

    def modulation_level_factor(self, modulation_order):
        """根据调制等级计算调制等级因子"""
        return math.log2(modulation_order) if modulation_order > 0 else 0

    def get_modulation_order_by_distance(self, distance):
        """根据传输距离确定调制等级"""
        if distance <= 625:
            return 16  # 16-QAM, 因子 = 4
        elif distance <= 1250:
            return 8  # 8-QAM, 因子 = 3
        elif distance <= 2500:
            return 4  # QPSK, 因子 = 2
        else:
            return 2  # BPSK, 因子 = 1

    def calculate_crosstalk_risk(self, path_links, fs_start, fs_end, path_len, core_used):
        total_risk = 0.0
        new_mod_order = self.get_modulation_order_by_distance(path_len)
        new_mod_factor = self.modulation_level_factor(new_mod_order)

        # 预先计算新光路的频谱槽数（用于归一化）
        new_num_slots = fs_end - fs_start + 1

        # 计算路径总长度（用于最后归一化）
        total_path_length = sum(self.link_length[link] for link in path_links)

        for link in path_links:
            link_len = self.link_length[link]  # 当前链路长度
            for neighbor_core in self.core_neighbors[core_used]:
                for req_id, req_info in self.request_set.items():
                    req_links = req_info[0]
                    req_fs = req_info[1]
                    req_fe = req_info[2]
                    req_core = req_info[5]
                    if link in req_links and req_core == neighbor_core:
                        overlap_start = max(fs_start, req_fs)
                        overlap_end = min(fs_end, req_fe)
                        if overlap_start <= overlap_end:
                            overlap_slots = overlap_end - overlap_start + 1
                            if overlap_slots == 1:
                                if fs_end == req_fs or req_fe == fs_start:
                                    effective_overlap = 0.5
                                else:
                                    effective_overlap = overlap_slots - 1
                            else:
                                effective_overlap = overlap_slots - 1

                            req_path_len = req_info[4]
                            req_mod_order = self.get_modulation_order_by_distance(req_path_len)
                            req_mod_factor = self.modulation_level_factor(req_mod_order)

                            # 累加时乘上链路长度
                            total_risk += (effective_overlap *
                                           new_mod_factor * req_mod_factor *
                                           link_len)

        # 归一化：分母 = (频谱槽数-1) * (最大调制因子^2) * 路径总长度
        if total_path_length > 0 and new_num_slots > 1:
            norm_factor = (new_num_slots - 1) * (4 ** 2)
            avg_risk = total_risk / norm_factor / total_path_length
        else:
            avg_risk = 0.0

        return avg_risk

    def update_pareto_frontier(self):
        """更新帕累托前沿（最小化阻塞率和串扰风险）"""
        if not self.pareto_points:
            return

        # 提取数据点
        points = [(p['blocking_rate'], p['crosstalk_risk'], idx)
                  for idx, p in enumerate(self.pareto_points)]

        # 找出帕累托最优点（两个目标都最小化）
        pareto_indices = []
        for i, (b1, c1, idx1) in enumerate(points):
            is_pareto = True
            for b2, c2, idx2 in points:
                # 如果存在另一个点两个目标都更优，则当前点不是帕累托最优
                if b2 <= b1 and c2 < c1:
                    is_pareto = False
                    break
                if b2 < b1 and c2 <= c1:
                    is_pareto = False
                    break
            if is_pareto:
                pareto_indices.append(idx1)

        # 按阻塞率排序
        self.pareto_frontier = sorted([self.pareto_points[i] for i in pareto_indices],
                                      key=lambda x: x['blocking_rate'])

        # 计算最佳权衡点（离原点最近的点）
        # if self.pareto_frontier:
        #     distances = []
        #     for point in self.pareto_frontier:
        #         # 归一化距离
        #         norm_b = point['blocking_rate'] / max(1, max(p['blocking_rate'] for p in self.pareto_points))
        #         norm_c = point['crosstalk_risk'] / max(1, max(p['crosstalk_risk'] for p in self.pareto_points))
        #         distance = np.sqrt(norm_b ** 2 + norm_c ** 2)
        #         distances.append(distance)
        #
        #     best_idx = np.argmin(distances)
        #     self.best_tradeoff_points.append({
        #         'episode': self.pareto_frontier[best_idx]['episode'],
        #         'blocking_rate': self.pareto_frontier[best_idx]['blocking_rate'],
        #         'crosstalk_risk': self.pareto_frontier[best_idx]['crosstalk_risk'],
        #         'distance': distances[best_idx]
        #     })

    def adjust_crosstalk_penalty(self, current_blocking_rate, current_crosstalk_risk, episode_count=None):
        """
        根据当前性能自适应调整串扰风险惩罚系数（每个episode结束时调用一次）

        参数:
            current_blocking_rate: 当前episode的阻塞率
            current_crosstalk_risk: 当前episode的平均串扰风险
            episode_count: 当前episode编号（用于历史记录）

        返回:
            调整后的惩罚系数
        """
        # 记录性能数据
        self.performance_history.append({
            'blocking_rate': current_blocking_rate,
            'crosstalk_risk': current_crosstalk_risk
        })

        # 使用真实episode编号记录（必须转为Python int，np.int32无法被json序列化）
        ep_id = int(episode_count) if episode_count is not None else len(self.performance_history)

        # 如果性能数据不足，不调整，但仍记录当前惩罚系数（保证每个episode都有一条记录）
        if len(self.performance_history) < 10:
            self.penalty_history.append(self.crosstalk_penalty)
            self.episode_history.append(ep_id)
            return self.crosstalk_penalty

        # 计算最近性能的平均值
        recent_performance = list(self.performance_history)[-10:]
        avg_blocking = np.mean([p['blocking_rate'] for p in recent_performance])
        avg_crosstalk = np.mean([p['crosstalk_risk'] for p in recent_performance])

        # 计算与参考值的相对偏差（百分比）
        blocking_deviation = (avg_blocking - self.ref_blocking_rate) / self.ref_blocking_rate
        crosstalk_deviation = (avg_crosstalk - self.ref_crosstalk_risk) / self.ref_crosstalk_risk

        # 自适应调整逻辑
        adjustment = 0.0

        # 如果阻塞率高于参考值，降低串扰惩罚权重（但不小于0）
        if blocking_deviation > 0:
            adjustment -= self.adaptive_adjustment_rate * blocking_deviation

        # 只有串扰风险高于参考值才增加串扰惩罚权重
        if crosstalk_deviation > 0:
            adjustment += self.adaptive_adjustment_rate * crosstalk_deviation

        # 当两个指标均小于参考值后，根据相对值调整，使两个目标得到同等程度的优化
        if blocking_deviation < 0 and crosstalk_deviation < 0:
            # 计算两个指标的相对优化程度
            blocking_improvement = abs(blocking_deviation)
            crosstalk_improvement = abs(crosstalk_deviation)

            # 如果串扰优化程度更好，适当降低惩罚系数
            if crosstalk_improvement > blocking_improvement:
                adjustment -= self.adaptive_adjustment_rate * 0.3 * (crosstalk_improvement - blocking_improvement) / max(blocking_improvement, 0.01)
            # 如果阻塞优化程度更好，适当增加惩罚系数
            else:
                adjustment += self.adaptive_adjustment_rate * 0.3 * (blocking_improvement - crosstalk_improvement) / max(crosstalk_improvement, 0.01)

        # 确保调整在合理范围内
        adjustment = max(-0.5, min(0.5, adjustment))

        # 更新惩罚系数
        new_penalty = self.crosstalk_penalty + adjustment

        # 确保惩罚系数在合理范围内
        new_penalty = max(0.0, min(5.0, new_penalty))

        # 记录调整历史
        self.adaptive_adjustment_history.append({
            'old_penalty': self.crosstalk_penalty,
            'new_penalty': new_penalty,
            'adjustment': adjustment,
            'blocking_deviation': blocking_deviation,
            'crosstalk_deviation': crosstalk_deviation,
            'episode': ep_id
        })

        # 记录惩罚系数历史
        self.penalty_history.append(new_penalty)
        self.episode_history.append(ep_id)

        self.crosstalk_penalty = new_penalty
        return new_penalty

    def get_performance_status(self):
        """
        获取当前性能状态

        返回:
            dict: 包含性能状态的信息
        """
        if not self.performance_history:
            return {
                'blocking_status': 'unknown',
                'crosstalk_status': 'unknown',
                'both_below_reference': False
            }

        recent_performance = list(self.performance_history)[-10:]
        avg_blocking = np.mean([p['blocking_rate'] for p in recent_performance])
        avg_crosstalk = np.mean([p['crosstalk_risk'] for p in recent_performance])

        blocking_status = 'below' if avg_blocking < self.ref_blocking_rate else 'above'
        crosstalk_status = 'below' if avg_crosstalk < self.ref_crosstalk_risk else 'above'
        both_below_reference = avg_blocking < self.ref_blocking_rate and avg_crosstalk < self.ref_crosstalk_risk

        return {
            'blocking_status': blocking_status,
            'crosstalk_status': crosstalk_status,
            'both_below_reference': both_below_reference,
            'current_blocking': avg_blocking,
            'current_crosstalk': avg_crosstalk,
            'reference_blocking': self.ref_blocking_rate,
            'reference_crosstalk': self.ref_crosstalk_risk,
            'current_penalty': self.crosstalk_penalty
        }

    def plot_penalty_history(self, save_path='penalty_history.png'):
        """
        绘制惩罚系数变化历史

        参数:
            save_path: 保存路径
        """
        import matplotlib
        matplotlib.use('Agg')  # 本函数在子线程中运行，必须用Agg后端（TkAgg在非主线程会抛RuntimeError）
        import matplotlib.pyplot as plt
        import numpy as np

        if not self.penalty_history:
            print("No penalty history available to plot")
            return

        plt.figure(figsize=(12, 6))
        plt.plot(self.episode_history, self.penalty_history, 'b-', linewidth=2)
        plt.title('Crosstalk Penalty Coefficient History', fontsize=14)
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Penalty Coefficient', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.legend()
        plt.tight_layout()

        # 保存图像
        plt.savefig(save_path)
        plt.close()
        print(f"Penalty history plot saved to {save_path}")

    def save_penalty_history(self, file_path='penalty_history.json'):
        """
        保存惩罚系数历史到文件

        参数:
            file_path: 保存路径
        """
        import json

        # 将数据转换为可序列化的格式（numpy类型必须显式转换，否则json.dump会抛TypeError）
        penalty_data = {
            'penalty_history': [float(p) for p in self.penalty_history],
            'episode_history': [int(e) for e in self.episode_history],
            'ref_blocking_rate': float(self.ref_blocking_rate),
            'ref_crosstalk_risk': float(self.ref_crosstalk_risk),
            'adaptive_adjustment_rate': float(self.adaptive_adjustment_rate)
        }

        with open(file_path, 'w') as f:
            json.dump(penalty_data, f, indent=2)

        print(f"Penalty history saved to {file_path}")

    def save_pareto_data(self):
        """保存帕累托数据到文件"""

        # 将 int32 转换为普通 int 类型以支持 JSON 序列化
        def convert_int32_to_int(d):
            if isinstance(d, dict):
                for k, v in d.items():
                    if isinstance(v, np.int32):
                        d[k] = int(v)
                    elif isinstance(v, (dict, list)):
                        convert_int32_to_int(v)
            elif isinstance(d, list):
                for i, item in enumerate(d):
                    if isinstance(item, np.int32):
                        d[i] = int(item)
                    elif isinstance(item, (dict, list)):
                        convert_int32_to_int(item)

        # 对 self.pareto_points 中的每个点进行转换
        for point in self.pareto_points:
            convert_int32_to_int(point)
        # 对 self.best_tradeoff_points 进行转换
        convert_int32_to_int(self.best_tradeoff_points)

        # 保存所有点
        with open('pareto_points.json', 'w') as f:
            json.dump(self.pareto_points, f, indent=2)

        # 保存帕累托前沿
        with open('pareto_frontier.json', 'w') as f:
            json.dump(self.pareto_frontier, f, indent=2)

        # 保存最佳权衡点
        # with open('best_tradeoff.json', 'w') as f:
        #     json.dump(self.best_tradeoff_points, f, indent=2)

        # # 保存为CSV格式（便于Excel查看）
        # import csv
        # with open('pareto_data.csv', 'w', newline='') as f:
        #     writer = csv.writer(f)
        #     writer.writerow(['episode', 'blocking_rate', 'crosstalk_risk', 'resource_util', 'fragmentation'])
        #     for point in self.pareto_points:
        #         writer.writerow([point['episode'], point['blocking_rate'],
        #                          point['crosstalk_risk'], point['resource_util'],
        #                          point.get('fragmentation', 0)])

    # Discounting function used to calculate discounted returns.
    def discount(self, x):
        return scipy.signal.lfilter([1], [1, -self.gamma], x[::-1], axis=0)[::-1]
    
    def train(self, espisode_buff, sess, value_est):
        espisode_buff = np.array(espisode_buff)
        input_p = espisode_buff[:self.batch_size,0]
        input_v = espisode_buff[:self.batch_size,1]
        actions = espisode_buff[:self.batch_size,2]
        rewards = espisode_buff[:,3]
        values = espisode_buff[:,4]
        
        self.rewards_plus = np.asarray(rewards.tolist() + [value_est])
        discounted_rewards = self.discount(self.rewards_plus)[:-1]
        discounted_rewards = np.append(discounted_rewards, 0) # --
        discounted_rewards_batch = discounted_rewards[:self.batch_size] - (self.gamma**self.batch_size)*discounted_rewards[self.batch_size:] # --
        self.value_plus = np.asarray(values.tolist() + [value_est])
        '''advantages = rewards + self.gamma * self.value_plus[1:] - self.value_plus[:-1]
        advantages = self.discount(advantages)
        advantages = np.append(advantages, 0) # --
        advantages = advantages[:self.batch_size] - (self.gamma**self.batch_size)*advantages[self.batch_size:] # --'''
        advantages = discounted_rewards_batch - self.value_plus[:self.batch_size]
        
        # a filtering scheme, filter out 20% largest and smallest elements from 'discounted_rewards_batch'
        '''sorted_reward = np.argsort(discounted_rewards_batch)
        input_p = input_p[sorted_reward[10:-10]]
        input_v = input_v[sorted_reward[10:-10]]
        discounted_rewards_batch = discounted_rewards_batch[sorted_reward[10:-10]]
        actions = actions[sorted_reward[10:-10]]
        advantages = advantages[sorted_reward[10:-10]]'''

        # Update the global network using gradients from loss
        # Generate network statistics to periodically save
        feed_dict = {self.local_network.target_v: discounted_rewards_batch,
            self.local_network.Input_p: np.vstack(input_p),
            self.local_network.Input_v: np.vstack(input_v),
            self.local_network.actions: actions,
            self.local_network.advantages: advantages}
        sum_value_losss, sum_policy_loss, sum_entropy, grad_norms_policy, grad_norms_value, var_norms_policy, var_norms_value, _, _, regu_loss_policy, regu_loss_value = sess.run([self.local_network.loss_value,
            self.local_network.loss_policy,
            self.local_network.entropy,
            self.local_network.grad_norms_policy,
            self.local_network.grad_norms_value,
            self.local_network.var_norms_policy,
            self.local_network.var_norms_value,
            self.local_network.apply_grads_policy,
            self.local_network.apply_grads_value,
            self.local_network.regu_loss_policy,
            self.local_network.regu_loss_value],
            feed_dict = feed_dict)
        return sum_value_losss / self.batch_size, sum_policy_loss / self.batch_size, sum_entropy / self.batch_size, grad_norms_policy, grad_norms_value, var_norms_policy, var_norms_value, regu_loss_policy / self.batch_size, regu_loss_value / self.batch_size

    def calculate_modulation_based_reward(self, path_links, path_len, blocking):
        """
        基于调制等级因子和链路数的奖励函数

        设计思路：
        - 奖励 ∝ 调制等级因子（频谱效率高 → 奖励高）
        - 奖励 ∝ 1/链路数（路径越短 → 奖励高）
        - 归一化到 [0, 1] 范围

        参数:
            path_links: 路径的链路列表
            path_len: 路径物理长度
            blocking: 是否阻塞 (1=阻塞, 0=成功)
            current_bandwidth: 请求带宽 (Gbps)
            num_FS: 分配的频谱槽数
            crosstalk_risk: 串扰风险（可选惩罚项）
        """

        if blocking:
            return -1.0  # 阻塞给予固定负奖励

        # ========== 1. 计算调制等级因子 ==========
        modulation_order = self.get_modulation_order_by_distance(path_len)
        modulation_factor = self.modulation_level_factor(modulation_order)

        # 理论最大调制等级因子（64-QAM: log2(64)=6）
        max_modulation_factor = 4
        # 归一化调制等级因子 [0, 1]
        norm_modulation = modulation_factor / max_modulation_factor

        # ========== 2. 计算链路数因子 ==========
        num_hops = len(path_links)  # 路径的跳数
        norm_hops = 1 / num_hops # 归一化跳数 [0, 1]，避免除以0

        # 基础奖励 [0, 1]
        base_reward =  norm_modulation * norm_hops
        # 确保奖励在合理范围
        base_reward = max(0, min(base_reward, 1.0))
        return base_reward

    def calculate_fragmentation_penalty(self, path_links, core_id):
        """计算路径在指定纤芯上的碎片化惩罚（0~1）"""
        if not path_links:
            return 0.0

        avg_block_sizes = []
        for link_id in path_links:
            # 只取该芯的频谱占用情况
            slot_vec = self.slot_map[link_id][core_id]
            # 找出连续空闲块长度
            block_lengths = []
            current_len = 0
            for slot in slot_vec:
                if slot == 1:  # 1 表示空闲
                    current_len += 1
                else:
                    if current_len > 0:
                        block_lengths.append(current_len)
                        current_len = 0
            if current_len > 0:
                block_lengths.append(current_len)

            if block_lengths:
                avg_block = sum(block_lengths) / len(block_lengths)
            else:
                avg_block = 0.0  # 完全无空闲，极度碎片
            avg_block_sizes.append(avg_block)

        path_avg_block = sum(avg_block_sizes) / len(avg_block_sizes)
        if path_avg_block <= 0:
            return 1.0  # 最大惩罚
        else:
            raw_penalty = 1.0 / path_avg_block
            # 可选：将惩罚映射到 [0, 1] 范围，此处假设路径平均块大小在 [1, 100] 之间
            # 简单截断
            return min(raw_penalty, 1.0)

    def rmsa(self, sess, coord, saver):
        time_to = 0
        req_id = 0
        
        episode_count = sess.run(self.global_episodes)
        total_steps = 0
        episode_buffer = []
        
        action_onehot = [x for x in range(self.n_actions)]
        sd_onehot = [x for x in range(self.num_src_dest_pair)]
        
        node_onehot = np.diag([1 for x in range(self.NODE_NUM)]).tolist()
        
        all_zeros = [0 for ii in range(3 + 2*self.M)]
        new_len = 1 + self.num_cores * (2 * self.M + 2)
        all_nega_ones = [-1] * new_len

        # update local dnn with the global one
        sess.run(self.update_local_ops)
        
        epsilon = 1
        bp_matrix = []
        episode_values_matrix = []
        mean_value_losses_matrix = []
        mean_policy_loss_matrix = []
        mean_entropy_matrix = []
        rewards_matrix = []
        # fragmentation_matrix = []
        # fragmentation_max_matrix = []
        # fragmentation_average_matrix = deque(maxlen=100)
        # spare_slot_cnt = 0
        # global_cnt = 0
        # slot_cnt = 0
        # global_max = 0
        # fragmentation_temp = 0
        # fragmentation_sum = 0
        # num_cnt = 0


        # 每次运行开始时清空上次的输出数据文件，实现每次运行覆盖式写入（仅由 agent_0 执行一次）
        if self.name == 'agent_0':
            for out_file in ['AXTR.dat', 'BP.dat', 'value.dat', 'value_loss.dat',
                             'policy_loss.dat', 'entropy.dat', 'rewards.dat']:
                open(out_file, 'w').close()

        print('Starting ' + self.name)
        with sess.as_default(), sess.graph.as_default():
            while not coord.should_stop():
           
                episode_values = []
                episode_reward = 0
                episode_step_count = 0
                actionss = []
                global flag
                      
                num_blocks = 0
                
                # adaptive learning rate
                if episode_count % 10 == 0 and episode_count != 0:
                    self.local_network.trainer._lr = np.max([1e-6, self.local_network.trainer._lr - 1e-6])

                # begin an episode
                resource_util = []
                while episode_step_count < self.episode_size:
                
                    req_id += 1
                    
                    (self.slot_map, self.request_set, self.slot_map_t) = self.release(self.slot_map, self.request_set, self.slot_map_t, time_to)
                    
                    time_to = 0        
                    while time_to == 0:
                        time_to = np.random.exponential(self.lambda_intervals)

                    # generate current request
                    if self.nonuniform is True:
                        sd_id = np.random.choice(sd_onehot, p = self.prob_arr)
                        temp = self.Src_Dest_Pair[sd_id]
                    else:
                        temp = self.Src_Dest_Pair[np.random.randint(0, self.num_src_dest_pair)]
                    current_src = temp[0]
                    current_dst = temp[1]
                    current_bandwidth = np.random.randint(25, 101)
                    current_TTL = 0
                    while current_TTL == 0 or current_TTL >= self.service_time*2:
                        current_TTL = np.random.exponential(self.service_time)
                        
                    # generate features
                    '''TTL_norm = current_TTL/(2*self.service_time)'''
                    src_onehot = node_onehot[current_src-1]
                    dst_onehot = node_onehot[current_dst-1]
                    Input_feature = []
                    Input_feature += src_onehot # s
                    Input_feature += dst_onehot # d
                    '''Input_feature.append(TTL_norm)'''
                    # include features from each path
                    if self.model2_flag > 0:
                        slot_map_fur = []
                        slot_map_tmp = copy.deepcopy(self.slot_map)
                        request_set_tmp = copy.deepcopy(self.request_set)
                        slot_map_t_tmp = copy.deepcopy(self.slot_map_t)
                        for ii in range(self.model2_flag):
                            (slot_map_tmp, request_set_tmp, slot_map_t_tmp) = self.release(slot_map_tmp, request_set_tmp, slot_map_t_tmp, 5*self.lambda_intervals)
                            slot_map_fur.append(slot_map_tmp)
                    
                    for x in range(self.k_path):
                        # 对于路径 x
                        path = self._get_path(current_src, current_dst, self.Candidate_Paths, x)
                        if len(path) == 0:
                            # 无效路径：填充 all_nega_ones，长度 = 1 + C*(2M+2) + 2
                            Input_feature += all_nega_ones  # 需重新定义 all_nega_ones 长度
                        else:
                            path_len = self.cal_len(path)
                            num_FS = self.cal_FS(current_bandwidth, path_len)
                            # 所需FS数归一化
                            Input_feature.append((num_FS - 5.5) / 3.5)

                            path_links = self.calclink(path)
                            # 每个纤芯的特征
                            for core in range(self.num_cores):
                                slot_temp = self.get_core_slot_temp(path_links, core)
                                (flag, slotflag, slotscontinue) = self.mark_vector(slot_temp, 1)
                                if not slotscontinue:
                                    slotscontinue = [0]
                                if flag == 0 or np.max(slotscontinue) < num_FS:
                                    # 该纤芯不可用
                                    for _ in range(2 * self.M + 2):
                                        Input_feature.append(-1)
                                else:
                                    # 可用：M个块的起始和大小
                                    slotscontinue_array = np.array(slotscontinue)
                                    idx = np.where(slotscontinue_array >= num_FS)[0]
                                    for jj in range(self.M):
                                        if len(idx) > jj:
                                            Input_feature.append(
                                                2 * (slotflag[idx[jj]] - 0.5 * self.SLOT_TOTAL) / self.SLOT_TOTAL)
                                            Input_feature.append((slotscontinue[idx[jj]] - 8) / 8)
                                        else:
                                            Input_feature += [-1, -1]
                                    # 总可用FS数和平均块大小
                                    Input_feature.append(
                                        2 * (sum(slotscontinue) - 0.5 * self.SLOT_TOTAL) / self.SLOT_TOTAL)
                                    Input_feature.append((np.mean(slotscontinue) - 4) / 4)
                            #--------------------------------------------------
                            for ii in range(self.model2_flag):
                                slot_temp = [1] * self.SLOT_TOTAL
                                slot_temp = self.get_new_slot_temp(slot_temp, path_links, slot_map_fur[ii])
                                (flag, slotflag, slotscontinue) = self.mark_vector(slot_temp, 1)
                                if flag == 0:
                                    Input_feature += [0, 0, 0]
                                else:
                                    Input_feature.append(sum(slotscontinue)/self.SLOT_TOTAL)
                                    Input_feature.append(np.mean(slotscontinue)/8)
                                    Input_feature.append(np.max(slotscontinue)/8)
                            #--------------------------------------------------

                    Input_feature = np.array(Input_feature)
                    Input_feature = np.reshape(np.array(Input_feature), (1, self.x_dim_p))
                    
                    blocking = 0

                    #Take an action using probabilities from policy network output.
                    prob_dist, value, entro = sess.run([self.local_network.policy, self.local_network.value, self.local_network.entropy],
                        feed_dict = {self.local_network.Input_p: Input_feature,
                        self.local_network.Input_v: Input_feature})
                    pp = prob_dist[0]
                    assert not np.isnan(entro)
                    '''if self.name == 'agent_0':
                        print(pp, '--')'''
                    
                    if random.random() < epsilon:
                        action_id = np.random.choice(action_onehot, p = pp)
                    else:
                        action_id = np.argmax(pp)
                    
                    # shift action id to avoid that in most cases, action_id = 0 is the best
                    '''if current_src <= 2:
                        action_id_transf = action_id
                    elif current_src <= 4:
                        action_id_transf = (action_id + 1) % self.n_actions # cyclic right move, step 1
                    else:
                        action_id_transf = (action_id + 2) % self.n_actions # cyclic right move, step 2
                    path_id = action_id_transf // self.M  # path to use
                    FS_id = math.fmod(action_id_transf, self.M)'''

                    path_id = action_id // (self.M * self.C)
                    remainder = action_id % (self.M * self.C)
                    FS_id = remainder // self.C
                    core_id = remainder % self.C

                    actionss.append(action_id)

                    # apply the selected action
                    path = self._get_path(current_src, current_dst, self.Candidate_Paths, path_id)
                    if len(path) == 0:
                        blocking = 1
                    else:
                        path_len = self.cal_len(path)
                        num_FS = self.cal_FS(current_bandwidth, path_len)
                        path_links = self.calclink(path)
                        # 检查所选纤芯的频谱可用性
                        slot_temp = self.get_core_slot_temp(path_links, core_id)
                        (flag, fs_start, fs_end) = self.judge_availability(slot_temp, num_FS, FS_id)
                        if flag == 1:
                            # 占用所选纤芯频谱
                            for link in path_links:
                                for s in range(fs_start, fs_end + 1):
                                    self.slot_map[link][core_id][s] = 0
                            # 记录请求（增加 core 字段）
                            self.request_set[req_id] = [list(path_links), fs_start, fs_end, current_TTL, path_len,
                                                        core_id]
                        else:
                            blocking = 1

                    #奖励函数
                    r_t = 1 - 2*blocking # successful, 1, blocked, -1
                    # 如果请求成功分配，计算串扰惩罚
                    if blocking == 0:
                        # 计算串扰风险
                        crosstalk_risk = self.calculate_crosstalk_risk(path_links, fs_start, fs_end, path_len, core_id)
                        self.crosstalk_history.append(crosstalk_risk)

                        # 将串扰风险作为惩罚项加入奖励
                        crosstalk_penalty = self.crosstalk_penalty * crosstalk_risk
                        frag_penalty = self.calculate_fragmentation_penalty(path_links, core_id)

                        # 基于调制等级的奖励
                        modulation_reward = self.calculate_modulation_based_reward(
                            path_links, path_len, blocking=0)

                        # 综合奖励函数
                        r_t = modulation_reward - crosstalk_penalty - frag_penalty

                    # 计算碎片化惩罚
                    # print(self.slot_map)
                    '''for i in range(0, self.LINK_NUM):
                        for j in range(0, self.SLOT_TOTAL):
                            if self.slot_map[i][j] == 1:
                                spare_slot_cnt += 1
                                num_cnt += 1
                                if j == 99:
                                    global_cnt = spare_slot_cnt
                            if self.slot_map[i][j] == 0:
                                global_cnt = spare_slot_cnt
                                if global_max < global_cnt:
                                    global_max = global_cnt
                                spare_slot_cnt = 0
                            fragmentation_sum += global_cnt
                            # print("i = " + str(i) + "\n")
                            # print(fragmentation_sum)
                        fragmentation_matrix.append(num_cnt)
                        fragmentation_max_matrix.append(global_max)
                        global_cnt = 0
                        global_max = 0
                        num_cnt = 0

                    #print("fragmentation_matrix is \n")
                    #print(fragmentation_matrix)
                    #print("\n")
                    #print("fragmentation_max_matrix is \n")
                    #print(fragmentation_max_matrix)
                    #print("\n")
                    #utilization_num = float(spare_slot_cnt/100)
                    for i in range(0, self.LINK_NUM):
                        if fragmentation_matrix[i] == 0:
                            fragmentation_temp += 1
                        else:
                            fragmentation_temp += float(fragmentation_max_matrix[i]/fragmentation_matrix[i])
                    # print("fragmentation_temp is " + str(fragmentation_temp) + "\n")
                    fragmentation_cal = 1-((1/self.LINK_NUM) * fragmentation_temp)
                    fragmentation_average_matrix.append(fragmentation_cal)

                    fragmentation_temp = 0
                    # print("fragmentation_cal is " + str(fragmentation_cal) + "\n")
                    fragmentation_matrix.clear()
                    fragmentation_max_matrix.clear()
                    # print(slot_temp)
                    # print("\n")
                    # print("temp is " + str(utilization_num) + "and cnt is " + str(utilization_cnt) + "\n")'''

                    #r_t = 1 - blocking
                    num_blocks += blocking

                    total_steps += 1
                    episode_step_count += 1

                    total_slots = self.LINK_NUM * self.num_cores * self.SLOT_TOTAL
                    resource_util.append(1.0 - np.sum(self.slot_map) / total_slots)
                    # if np.mean(resource_util) < 0.52 and r_t == 1:
                        # if np.mean(fragmentation_average_matrix) < 0.45:
                            # r_t = 2.8
                        # else:
                        #     r_t = 1.9
                    # r_t -= 0.5 * crosstalk_penalty
                    # r_t -= 1 * frag_penalty
                    episode_reward += r_t
                    #奖励函数结束

                    if episode_count < (3000/self.episode_size): # for warm-up
                        continue
                    
                    # store experience
                    episode_buffer.append([Input_feature, Input_feature, action_id, r_t, value[0,0]]) # add the rewards into the feed_dict
                    episode_values.append(value[0,0])
                    
                    if len(episode_buffer) == 2*self.batch_size-1:
                        mean_value_losss, mean_policy_loss, mean_entropy, grad_norms_policy, grad_norms_value, var_norms_policy, var_norms_value, regu_loss_policy, regu_loss_value = self.train(episode_buffer, sess, 0.0)
                        del(episode_buffer[:self.batch_size])
                        sess.run(self.update_local_ops) # if we want to synchronize local with global every a training is performed
                        epsilon = np.max([epsilon - 1e-5, 0.05])
                        
                # end of an episode
                episode_count += 1
                if self.name == 'agent_0':
                    print("episode is " + str(episode_count) + " local time is ")
                    time1 = datetime.datetime.now()
                    print(time1)
                    print("\n")

                #sess.run(self.update_local_ops) # if we want to synchronize local with global every episode is finished
                
                if episode_count <= (3000/self.episode_size):# for warm-up
                    continue
                bp = num_blocks/self.episode_size
                # 每个episode结束后统一调整一次串扰惩罚系数（用本episode的阻塞率与平均串扰风险）
                avg_crosstalk_episode = np.mean(self.crosstalk_history) if self.crosstalk_history else 0.0
                self.adjust_crosstalk_penalty(bp, avg_crosstalk_episode, episode_count)
                self.crosstalk_history = []  # 清空本episode的串扰记录，供下一episode统计
                bp_matrix.append(str(bp))
                episode_values_matrix.append(str(np.mean(episode_values)))
                mean_value_losses_matrix.append(str(float(mean_value_losss)))
                mean_policy_loss_matrix.append(str(float(mean_policy_loss)))
                mean_entropy_matrix.append(str(float(mean_entropy)))
                rewards_matrix.append(str(float(episode_reward)))
                str_next = '\n'
                if self.name == 'agent_0' and episode_count > 3 and (episode_count-3) % 1 == 0:
                    print('Blocking Probability = ', bp)
                    # print('Action Distribution', actionss.count(0)/len(actionss))
                    print('Mean Resource Utilization =', np.mean(resource_util))
                    # store blocking probability

                    # 定期输出串扰统计
                    avg_crosstalk = avg_crosstalk_episode
                    print(f"Average crosstalk risk (last 1000): {avg_crosstalk:.4f}")

                    # 获取性能状态
                    performance_status = self.get_performance_status()

                    # 每10个episode输出一次性能状态和调整信息
                    if (episode_count-3) % 10 == 0 and episode_count > 3:
                        print(f"Performance Status - Blocking: {performance_status['blocking_status']}, "
                              f"Crosstalk: {performance_status['crosstalk_status']}")
                        print(f"Current Penalty: {performance_status['current_penalty']:.2f}")
                        if performance_status['both_below_reference']:
                            print("✓ Both metrics below reference values!")
                        else:
                            print("⚠ One or both metrics above reference values")

                    # 每100个episode保存一次惩罚系数历史
                    if (episode_count-3) % 100 == 0 and episode_count > 3:
                        self.save_penalty_history()
                        self.plot_penalty_history()

                    # 记录帕累托点
                    self.pareto_points.append({
                        'episode': episode_count,
                        'blocking_rate': bp,
                        'crosstalk_risk': avg_crosstalk
                    })
                    # 更新帕累托前沿
                    self.update_pareto_frontier()
                    # 定期保存帕累托数据
                    if (episode_count-3) % 1 == 0:
                        self.save_pareto_data()

                    fp = open('AXTR.dat', 'a')
                    # fp.write('%f\n' % bp)
                    fp.write(str(avg_crosstalk))
                    fp.write('\n')
                    fp.close()

                    fp = open('BP.dat', 'a')
                    # fp.write('%f\n' % bp)
                    fp.write(str_next.join(bp_matrix))
                    fp.write('\n')
                    fp.close()
                    # store value prediction
                    fp = open('value.dat', 'a')
                    # fp.write('%f\n' % np.mean(episode_values))
                    fp.write(str_next.join(episode_values_matrix))
                    fp.write('\n')
                    fp.close()
                    # store value loss
                    fp = open('value_loss.dat', 'a')
                    # fp.write('%f\n' % float(mean_value_losss))
                    fp.write(str_next.join(mean_value_losses_matrix))
                    fp.write('\n')
                    fp.close()
                    # store policy loss
                    fp = open('policy_loss.dat', 'a')
                    # fp.write('%f\n' % float(mean_policy_loss))
                    fp.write(str_next.join(mean_policy_loss_matrix))
                    fp.write('\n')
                    fp.close()
                    # store entroy
                    fp = open('entropy.dat', 'a')
                    # fp.write('%f\n' % float(mean_entropy))
                    fp.write(str_next.join(mean_entropy_matrix))
                    fp.write('\n')
                    fp.close()
                    # record the rewards into one file
                    fp = open('rewards.dat', 'a')
                    fp.write(str_next.join(rewards_matrix))
                    fp.write('\n')
                    fp.close()
                    # then clear the list and rewrite the next 100 data in the next cycle.
                    bp_matrix.clear()
                    episode_values_matrix.clear()
                    mean_value_losses_matrix.clear()
                    mean_policy_loss_matrix.clear()
                    mean_entropy_matrix.clear()
                    rewards_matrix.clear()

                
                self.episode_blocking.append(bp)
                self.episode_rewards.append(episode_reward)
                self.episode_mean_values.append(np.mean(episode_values))
                
                # Periodically save model-0.0 parameters, and summary statistics.
                sample_step = int(1000/self.episode_size)
                if episode_count % sample_step == 0 and episode_count != 0:
                    # 保存模型
                    if episode_count % (100*sample_step) == 0 and self.name == 'agent_0':
                        saver.save(sess, self.model_path+'/model.cptk') #保存模型
                        print ("Model Saved")

                    '''if self.name == 'agent_0':
                        mean_reward = np.mean(self.episode_rewards[-sample_step:])
                        mean_value = np.mean(self.episode_mean_values[-sample_step:])
                        mean_blocking = np.mean(self.episode_blocking[-sample_step:])
                        summary = tf.Summary()
                        summary.value.add(tag='Perf/Reward', simple_value=float(mean_reward))
                        summary.value.add(tag='Perf/Value', simple_value=float(mean_value))
                        summary.value.add(tag='Perf/Blocking', simple_value=float(mean_blocking))
                        summary.value.add(tag='Losses/Value Loss', simple_value=float(mean_value_losss))
                        summary.value.add(tag='Losses/Policy Loss', simple_value=float(mean_policy_loss))
                        summary.value.add(tag='Losses/Entropy', simple_value=float(mean_entropy))
                        summary.value.add(tag='Losses/Grad Norm Policy', simple_value=float(grad_norms_policy))
                        summary.value.add(tag='Losses/Grad Norm Value', simple_value=float(grad_norms_value))
                        summary.value.add(tag='Losses/Var Norm Policy', simple_value=float(var_norms_policy))
                        summary.value.add(tag='Losses/Var Norm Value', simple_value=float(var_norms_value))
                        summary.value.add(tag='Losses/Regu Loss Policy', simple_value=float(regu_loss_policy))
                        summary.value.add(tag='Losses/Regu Loss Value', simple_value=float(regu_loss_value))
                        self.summary_writer.add_summary(summary, episode_count)

                        self.summary_writer.flush()'''
                if ((episode_count-3) / sample_step) == 1000 and episode_count > 3 and self.name == 'agent_0':
                    saver.save(sess, self.model_path+'/model.cptk')
                    print("Model Saved")
                    coord.request_stop()
                    print("All threads stop \n")

                if self.name == 'agent_0':
                    sess.run(self.increment)


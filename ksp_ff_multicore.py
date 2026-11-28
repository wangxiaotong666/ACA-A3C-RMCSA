"""ksp_ff_multicore.py

Implements a multi-core K-Shortest-Paths First-Fit (KSP-FF) benchmark with
core-selection (core-order) coupled with first-fit spectrum assignment.

This script is based on the benchmarking logic in XTR_benchmark.py but
extended to multi-core fibers (NUM_CORES) and to perform core-selection
following a random or outer-first order. It measures blocking probability,
resource utilization and crosstalk risk.

Crosstalk risk is computed by reusing DeepRMCSA_Agent.calculate_crosstalk_risk
(through a lightweight adapter, see CrosstalkContext below), so the benchmark
and the DRL agent share the same metric definition.

Usage: run from repository root where Src_Dst_Paths.dat exists:
    python ksp_ff_multicore.py

Configurable parameters are at the top of the file.
"""
from collections import defaultdict
import struct
import math
import random
import numpy as np
import copy
import csv
import argparse
# 复用 DeepRMCSA_Agent 中的串扰风险实现（导入链包含 TensorFlow，启动稍慢）
from DeepRMCSA_Agent import DeepRMCSA_Agent

# ------------------ configuration ------------------
NODE_NUM = 14
LINK_NUM = 44
SLOT_TOTAL = 100
NUM_CORES = 7

# KSP / candidate paths
KPATH = 5
M = 1  # first M candidate FS positions considered

# simulation parameters
LAMBDA_REQ = 40  # arrival rate (requests per time unit)
SERVICE_TIME_MEAN = 25.0
# Reduced counts for faster test runs (adjust back for full experiments)
NUM_REQUESTS_MEASURE = 10000
WARMUP = 3000

# core selection order: 'random' or 'outer_first'
CORE_ORDER = 'random'

# random seed
SEED = 42


# ------------------ topology and candidate paths ------------------
# We reuse the topology description from the original benchmark (NSFnet mapping)
linkmap = defaultdict(lambda: defaultdict(lambda: None))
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


# load candidate paths from Src_Dst_Paths.dat (same format as XTR_benchmark)
Candidate_Paths = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: None)))
with open('Src_Dst_Paths.dat', 'rb') as fp:
    N = KPATH if KPATH > 0 else 5
    for ii in range(1, NODE_NUM * NODE_NUM + 1):
        if ii % NODE_NUM == 0:
            i = ii // NODE_NUM
            j = (ii % NODE_NUM) + NODE_NUM
        else:
            i = (ii // NODE_NUM) + 1
            j = ii % NODE_NUM

        temp_num = []
        for tt in range(N):
            raw = fp.read(4)
            if not raw:
                raise EOFError('Unexpected EOF reading Src_Dst_Paths.dat')
            temp_num += list(struct.unpack('i'*1, raw))

        if i != j:
            for k in range(N):
                num_nodes = temp_num[k]
                if num_nodes <= 0:
                    Candidate_Paths[i][j][k] = []
                    continue
                raw = fp.read(4 * num_nodes)
                nodes = list(struct.unpack('i'*num_nodes, raw))
                Candidate_Paths[i][j][k] = nodes


# ------------------ helpers ------------------
def calclink(path):
    links = []
    if not path:
        return links
    try:
        for a,b in zip(path[:-1], path[1:]):
            if a in linkmap and b in linkmap[a] and linkmap[a][b] is not None:
                links.append(linkmap[a][b][0])
            else:
                # invalid path (missing link), return empty to skip
                return []
    except Exception:
        return []
    return links


def get_core_order(mode='random'):
    # NOTE: 'sequential' mode has been changed to return a random core order
    # (random selection of cores per request) as requested.
    if mode == 'random':
        # return a random permutation of cores
        return random.sample(list(range(NUM_CORES)), k=NUM_CORES)
    # outer-first for 7-core layout: center 0, surround 1..6
    if mode == 'outer_first' and NUM_CORES == 7:
        return [1,2,3,4,5,6,0]
    # default
    return list(range(NUM_CORES))


def mark_vector(vector, default):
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


def judge_availability(slot_temp, current_slots):
    flag, slotflag, slotscontinue = mark_vector(slot_temp, 1)
    if flag <= 0:
        return False, -1, -1
    # first-fit: find first block with size >= current_slots
    for idx, size in enumerate(slotscontinue):
        if size >= current_slots:
            fs = slotflag[idx]
            fe = fs + current_slots - 1
            return True, fs, fe
    return False, -1, -1


def update_slot_map_commit(slot_map, slot_map_t, path_links, core, fs, fe, ttl):
    for ll in path_links:
        for s in range(fs, fe+1):
            slot_map[ll][core][s] = 0
            slot_map_t[ll][core][s] = ttl
    return slot_map, slot_map_t


def release(slot_map, request_set, slot_map_t, dt):
    # decrement slot_map_t by dt across all entries and release expired slots
    for i in range(LINK_NUM):
        for c in range(NUM_CORES):
            for j in range(SLOT_TOTAL):
                if slot_map_t[i][c][j] > dt:
                    slot_map_t[i][c][j] -= dt
                elif slot_map_t[i][c][j] > 0:
                    slot_map_t[i][c][j] = 0

    del_ids = []
    for rid, info in list(request_set.items()):
        info[3] -= dt  # TTL（条目格式: [links, fs, fe, ttl, path_len, core]）
        if info[3] <= 0:
            path_links, fs, fe, ttl, path_len, core = info
            for ll in path_links:
                for s in range(fs, fe+1):
                    slot_map[ll][core][s] = 1
                    slot_map_t[ll][core][s] = 0
            del_ids.append(rid)
    for rid in del_ids:
        del request_set[rid]
    return slot_map, request_set, slot_map_t


def cal_len(path):
    l = 0
    for a,b in zip(path[:-1], path[1:]):
        if a in linkmap and b in linkmap[a]:
            l += linkmap[a][b][1]
    return l


def cal_FS(bandwidth, path_len):
    if path_len <= 625:
        num_FS = math.ceil(bandwidth/(4*12.5))+1
    elif path_len <= 1250:
        num_FS = math.ceil(bandwidth/(3*12.5))+1
    elif path_len <= 2500:
        num_FS = math.ceil(bandwidth/(2*12.5))+1
    else:
        num_FS = math.ceil(bandwidth/(1*12.5))+1
    return int(num_FS)


def build_core_neighbors(num_cores):
    # 7 芯六边形布局，与 DeepRMCSA_Agent.__init__ 中的 core_neighbors 完全一致
    if num_cores == 7:
        return {0: [1, 2, 3, 4, 5, 6],
                1: [0, 2, 6],
                2: [0, 1, 3],
                3: [0, 2, 4],
                4: [0, 3, 5],
                5: [0, 4, 6],
                6: [0, 5, 1]}
    # 非 7 芯时的退化处理：所有其它纤芯视为相邻
    return {c: [d for d in range(num_cores) if d != c] for c in range(num_cores)}


# link_id -> 链路长度(km)，构建方式与 DeepRMCSA_Agent.__init__ 中 self.link_length 相同
link_length = {}
for _src in linkmap:
    for _dst in linkmap[_src]:
        _lid, _length = linkmap[_src][_dst]
        link_length[_lid] = _length


class CrosstalkContext:
    """轻量适配器：提供 DeepRMCSA_Agent.calculate_crosstalk_risk 所需的实例接口
    （link_length / core_neighbors / request_set 以及调制等级辅助函数），
    从而以未绑定方式复用 agent 的串扰实现，避免构建完整的 TensorFlow agent。
    注意：request_set 必须传入仿真过程中持续更新的同一个 dict 对象。"""

    # 复用 agent 的调制等级辅助函数
    get_modulation_order_by_distance = DeepRMCSA_Agent.get_modulation_order_by_distance
    modulation_level_factor = DeepRMCSA_Agent.modulation_level_factor

    def __init__(self, link_length, core_neighbors, request_set):
        self.link_length = link_length
        self.core_neighbors = core_neighbors
        self.request_set = request_set


def calculate_fragmentation_penalty(path_links, slot_map):
    # similar to DeepRMSA_Agent: compute average contiguous free block size across links and cores
    avg_block_sizes = []
    for link_id in path_links:
        per_core_avgs = []
        for core in range(NUM_CORES):
            slot_vec = slot_map[link_id][core]
            block_lengths = []
            cur = 0
            for v in slot_vec:
                if v == 1:
                    cur += 1
                else:
                    if cur > 0:
                        block_lengths.append(cur)
                        cur = 0
            if cur > 0:
                block_lengths.append(cur)
            if block_lengths:
                per_core_avgs.append(sum(block_lengths)/len(block_lengths))
            else:
                per_core_avgs.append(0.0)
        link_avg = sum(per_core_avgs)/len(per_core_avgs) if per_core_avgs else 0.0
        avg_block_sizes.append(link_avg)
    path_avg = sum(avg_block_sizes)/len(avg_block_sizes) if avg_block_sizes else 0.0
    if path_avg <= 0:
        return 1.0
    return 1.0 / path_avg


# ------------------ simulation ------------------
def run_experiment(core_order_mode='sequential'):
    random.seed(SEED)
    np.random.seed(SEED)

    # initialize multi-core slot map: [LINK_NUM][NUM_CORES][SLOT_TOTAL]
    slot_map = [[[1 for _ in range(SLOT_TOTAL)] for _ in range(NUM_CORES)] for _ in range(LINK_NUM)]
    slot_map_t = [[[0.0 for _ in range(SLOT_TOTAL)] for _ in range(NUM_CORES)] for _ in range(LINK_NUM)]
    request_set = {}
    # 串扰计算上下文（持有对 request_set 的引用，随仿真实时更新）
    crosstalk_ctx = CrosstalkContext(link_length, build_core_neighbors(NUM_CORES), request_set)
    req_id = 0
    num_blocks = 0
    crosstalk_history = []
    resource_util = []

    # core order will be determined per request (get_core_order may return
    # a randomized order for 'random' mode as configured)
    core_order = get_core_order(core_order_mode)

    # precompute Src-Dst pairs from Candidate_Paths keys
    src_dst_pairs = []
    for i in range(1, NODE_NUM+1):
        for j in range(1, NODE_NUM+1):
            if i != j:
                src_dst_pairs.append((i,j))

    while req_id < NUM_REQUESTS_MEASURE + WARMUP:
        # release according to exponential inter-arrival
        # sample inter-arrival
        interval = float(np.random.exponential(1.0 / LAMBDA_REQ))
        slot_map, request_set, slot_map_t = release(slot_map, request_set, slot_map_t, interval)

        req_id += 1
        # pick src/dst uniformly from available pairs (or could use traffic distribution)
        current_src, current_dst = random.choice(src_dst_pairs)
        current_bandwidth = np.random.randint(25, 101)
        ttl = float(max(1.0, np.random.exponential(SERVICE_TIME_MEAN)))

        blocking = 0

        # iterate candidate paths (shortest first)
        for pid in range(KPATH):
            path = Candidate_Paths[current_src][current_dst].get(pid, [])
            if not path:
                continue
            path_len = cal_len(path)
            num_FS = cal_FS(current_bandwidth, path_len)
            path_links = calclink(path)
            # skip candidate paths that do not map to valid links (calclink returns [])
            if not path_links:
                # invalid or incomplete path (missing link mapping), try next candidate
                continue

            # core selection with first-fit inside each core
            allocated = False
            for core in core_order:
                # build slot_temp for this core across path links
                slot_temp = [1] * SLOT_TOTAL
                for ll in path_links:
                    for s in range(SLOT_TOTAL):
                        slot_temp[s] = slot_temp[s] & slot_map[ll][core][s]

                ok, fs, fe = judge_availability(slot_temp, num_FS)
                if ok:
                    # allocate
                    # 条目格式与 DeepRMCSA_Agent.request_set 一致: [links, fs, fe, ttl, path_len, core]
                    req_entry = [list(path_links), fs, fe, ttl, path_len, core]
                    request_set[req_id] = req_entry
                    slot_map, slot_map_t = update_slot_map_commit(slot_map, slot_map_t, path_links, core, fs, fe, ttl)

                    # crosstalk risk via the DRL agent's implementation
                    ct = DeepRMCSA_Agent.calculate_crosstalk_risk(
                        crosstalk_ctx, path_links, fs, fe, path_len, core)
                    crosstalk_history.append(ct) if req_id > WARMUP else None

                    # fragmentation penalty
                    frag = calculate_fragmentation_penalty(path_links, slot_map)

                    allocated = True
                    break
            if allocated:
                break
        if not allocated:
            blocking = 1

        if req_id > WARMUP:
            num_blocks += blocking
            # compute utilization: fraction of occupied slots
            total_free = 0
            for ll in range(LINK_NUM):
                for core in range(NUM_CORES):
                    total_free += sum(slot_map[ll][core])
            total_slots = LINK_NUM * NUM_CORES * SLOT_TOTAL
            util = 1.0 - float(total_free) / float(total_slots)
            resource_util.append(util)

    bp = num_blocks / NUM_REQUESTS_MEASURE
    mean_util = np.mean(resource_util) if resource_util else 0.0
    mean_ct = np.mean(crosstalk_history) if crosstalk_history else 0.0
    return bp, mean_util, mean_ct


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run multi-core KSP-FF benchmark')
    parser.add_argument('--num_requests', type=int, default=NUM_REQUESTS_MEASURE, help='Number of measured requests')
    parser.add_argument('--warmup', type=int, default=WARMUP, help='Number of warmup requests')
    parser.add_argument('--lambda_req', type=float, default=LAMBDA_REQ, help='Arrival rate')
    parser.add_argument('--slot_total', type=int, default=SLOT_TOTAL, help='Slots per core')
    parser.add_argument('--num_cores', type=int, default=NUM_CORES, help='Number of cores')
    parser.add_argument('--test_heavy', action='store_true', help='Enable a heavier test load (higher arrival rate / fewer slots)')
    args = parser.parse_args()

    # allow overriding globals for quick experiments/tests
    NUM_REQUESTS_MEASURE = args.num_requests
    WARMUP = args.warmup
    LAMBDA_REQ = args.lambda_req
    SLOT_TOTAL = args.slot_total
    NUM_CORES = args.num_cores

    if args.test_heavy:
        # provoke blocking by increasing load and reducing spectrum
        LAMBDA_REQ = max(LAMBDA_REQ, 200.0)
        SLOT_TOTAL = min(SLOT_TOTAL, 20)

    print('Running multi-core KSP-FF benchmark...')
    results = []
    for mode in ['random', 'outer_first']:
        bp, util, ct = run_experiment(core_order_mode=mode)
        print(f'Core order={mode}: Blocking={bp:.6f}, Util={util:.6f}, Mean CT={ct:.6f}')
        results.append((mode,bp,util,ct))

    # write results to CSV
    with open('ksp_ff_multicore_results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['core_order','blocking','utilization','mean_crosstalk'])
        for r in results:
            w.writerow(r)

    print('Done. Results saved to ksp_ff_multicore_results.csv')





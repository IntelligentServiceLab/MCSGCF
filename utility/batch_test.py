import utility.metrics as metrics
from utility.load_data import *
import threading
from concurrent.futures import ThreadPoolExecutor
import heapq
import torch
import pickle

cores = 8  # 线程数量

# 注意: args和相关变量将在main.py导入时通过全局变量传递
# 这些变量会在模块导入后由main.py设置
args = None
Ks = None
data_generator = None
USR_NUM, ITEM_NUM = None, None
N_TRAIN, N_TEST = None, None
BATCH_SIZE = None

# 堆排
def ranklist_by_heapq(u, user_pos_test, test_items, rating, Ks):
    item_score = {}
    for i in test_items:
        item_score[i] = rating[i]

    K_max = max(Ks)
    # the K_max_item_score is the ids(subscripts)
    K_max_item_score = heapq.nlargest(K_max, item_score, key=item_score.get)  # 返回k个最高分的物品id,不包括训练集

    # output the recommendation result, size of Ks.
    # print("%s, %s\n" %(u,K_max_item_score))
    # data_generator.recommendResult[u] = K_max_item_score

    r = []
    for i in K_max_item_score:
        if i in user_pos_test:
            r.append(1)
        else:
            r.append(0)
    auc = 0.
    return r, auc, K_max_item_score

def get_auc(item_score, user_pos_test):
    item_score = sorted(item_score.items(), key=lambda kv: kv[1])
    item_score.reverse()
    item_sort = [x[0] for x in item_score]
    posterior = [x[1] for x in item_score]
    r = []
    for i in item_sort:
        if i in user_pos_test:
            r.append(1)
        else:
            r.append(0)
    auc = metrics.auc(ground_truth=r, prediction=posterior)
    return auc

def ranklist_by_sorted(u, user_pos_test, test_items, rating, Ks):
    item_score = {}
    for i in test_items:
        item_score[i] = rating[i]

    K_max = max(Ks)
    K_max_item_score = heapq.nlargest(K_max, item_score, key=item_score.get)

    # output the recommendation result, size of Ks.
    # print("%s, %s\n" %(u,K_max_item_score))
    # data_generator.recommendResult[u] = K_max_item_score

    r = []
    for i in K_max_item_score:
        if i in user_pos_test:
            r.append(1)
        else:
            r.append(0)
    auc = get_auc(item_score, user_pos_test)
    return r, auc


def get_performance(user_pos_test, r, auc, Ks, rec_items=None):
    recall, ndcg, map = [], [], []
    # MAP,F1,   MRR：一种衡量推荐结果排序
    for K in Ks:
        recall.append(metrics.recall_at_k(r, K, len(user_pos_test)))
        ndcg.append(metrics.ndcg_at_k(r, K))
        map.append(metrics.average_precision(r, K))
    return {'recall': np.array(recall), 'ndcg': np.array(ndcg), 'map': np.array(map)}
def test_one_user(x):
    # user u's ratings for user u
    rating = x[0]
    # uid
    u = x[1]
    # user u's items in the training set
    try:
        training_items = data_generator.train_items[u]
    except Exception:
        training_items = []
    # user u's items in the test set
    user_pos_test = data_generator.test_set[u]  # 测试集物品id

    all_items = set(range(ITEM_NUM))

    # the recommendation result (recommendation list with UN-sorted items)
    test_items = list(all_items - set(training_items))

    # r (result) is a vector, where r[i]==0 means the corresponding item recomended is wrong, while r[i]==1 means the corresponding item is correct.
    if args.test_flag == 'part':
        r, auc, rec_items = ranklist_by_heapq(u, user_pos_test, test_items, rating, Ks)
        # 堆排后返回推荐结果的正确性
    else:
        r, auc = ranklist_by_sorted(u, user_pos_test, test_items, rating, Ks)
        rec_items = None

    # given the result r, we can easily calculate the performance metrics.
    # function get_performance will return several vector, each vector is a metric with different results (as we have different list lengths in KS).
    return get_performance(user_pos_test, r, auc, Ks, rec_items)  # r：前k个推荐结果，正确则为1，不正确为0

def test_one_user_topk(x):
    """优化版：直接接收GPU过滤后的TopK结果"""
    topk_indices = x[0]  # TopK物品ID（已过滤训练集）
    u = x[1]  # 用户ID

    # 测试集物品
    user_pos_test = data_generator.test_set[u]

    # TopK推荐列表（已经排好序，且不包含训练集物品）
    K_max = max(Ks)
    K_max_item_score = topk_indices[:K_max]  # 直接取前K个

    # 检查命中情况
    r = []
    for i in K_max_item_score:
        if i in user_pos_test:
            r.append(1)
        else:
            r.append(0)

    auc = 0.

    # 计算指标（支持tail_ratio）
    if args.test_flag == 'part':
        rec_items = K_max_item_score
    else:
        rec_items = None

    return get_performance(user_pos_test, r, auc, Ks, rec_items)

def test_batch_users(user_batch_data):
    """批量处理多个用户，减少线程调度开销"""
    results = []
    for x in user_batch_data:
        results.append(test_one_user(x))
    return results

def test_batch_users_topk(user_batch_data):
    """批量处理多个用户（TopK优化版）"""
    results = []
    for x in user_batch_data:
        results.append(test_one_user_topk(x))
    return results


def test_torch(ua_embeddings, ia_embeddings, users_to_test, train_mask_gpu, drop_flag=False, batch_test_flag=False):
    """优化版测试函数：使用预构建的GPU mask（无CPU循环构建）"""
    result = {'recall': np.zeros(len(Ks)), 'ndcg': np.zeros(len(Ks)), 'map': np.zeros(len(Ks))}

    # ========== Step 1: 从预构建的GPU mask中切片测试用户的mask ==========
    n_test_users = len(users_to_test)

    # 转换test_users为tensor（GPU）
    test_users_tensor = torch.LongTensor(users_to_test).to(ua_embeddings.device)

    # ✅ 直接从预构建的mask中切片（GPU操作，无CPU循环）
    train_mask = train_mask_gpu[test_users_tensor]  # [n_test_users, ITEM_NUM]

    # ========== Step 2: 批量计算并TopK ==========
    u_batch_size = BATCH_SIZE * 4  # 增大batch size，减少GPU-CPU传输次数
    n_user_batchs = n_test_users // u_batch_size + 1
    count = 0

    K_max = max(Ks)

    for u_batch_id in range(n_user_batchs):
        start = u_batch_id * u_batch_size
        end = min((u_batch_id + 1) * u_batch_size, n_test_users)

        if start >= n_test_users:
            break

        # GPU上的用户batch
        user_batch_tensor = test_users_tensor[start:end]
        batch_size_actual = end - start

        # GPU计算评分矩阵
        u_g_embeddings = ua_embeddings[user_batch_tensor]
        i_g_embeddings = ia_embeddings[range(ITEM_NUM)]
        rate_batch = torch.matmul(u_g_embeddings, torch.transpose(i_g_embeddings, 0, 1))  # [batch, ITEM_NUM]

        # ✅ 在GPU上mask掉训练集物品（设为-inf，TopK时不会被选中）
        rate_batch[train_mask[start:end]] = float('-inf')

        # ✅ GPU TopK（只取Top-K，数据量大幅减少）
        topk_scores, topk_indices = torch.topk(rate_batch, K_max, dim=1)  # [batch, K_max]

        # 转到CPU（数据量很小：batch × K_max）
        topk_indices = topk_indices.detach().cpu().numpy()
        user_batch = user_batch_tensor.cpu().numpy()

        # 准备数据给多线程处理
        user_batch_topk_data = list(zip(topk_indices, user_batch))

        # 使用线程池批量计算指标
        chunk_size = max(1, len(user_batch_topk_data) // (cores * 4))
        user_chunks = [user_batch_topk_data[i:i+chunk_size] for i in range(0, len(user_batch_topk_data), chunk_size)]

        with ThreadPoolExecutor(max_workers=cores) as executor:
            chunk_results = list(executor.map(test_batch_users_topk, user_chunks))

        # 展平结果
        batch_result = [res for chunk in chunk_results for res in chunk]

        count += len(batch_result)
        for re in batch_result:
            result['recall'] += re['recall'] / n_test_users
            result['ndcg'] += re['ndcg'] / n_test_users
            result['map'] += re['map'] / n_test_users

    assert count == n_test_users, f"Expected {n_test_users} users, got {count}"
    return result



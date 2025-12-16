import numpy as np
import random as rd
import scipy.sparse as sp
from time import time
import sys
import os

# 全局C++采样器单例
_cpp_sampler = None
_cpp_sampler_loaded = False

class Data:
    def __init__(self, path, batch_size):
        self.path = path
        self.batch_size = batch_size

        # 使用全局C++采样器单例
        self._init_cpp_sampler()

        train_file = path + '/TE.csv'
        test_file = path + '/RS.csv'
        #get number of users and items
        self.n_users, self.n_items = 0, 0
        self.n_train, self.n_test = 0, 0

        self.exist_users = []#去重后的用户，每个用户只在列表出现一次

        with open(train_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    items = [int(i) for i in l[1:]]
                    uid = int(l[0])
                    self.exist_users.append(uid)
                    self.n_items = max(self.n_items, max(items))
                    self.n_users = max(self.n_users, uid)
                    self.n_train += len(items)

        with open(test_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n')
                    try:
                        items = [int(i) for i in l.split(' ')[1:]]
                    except Exception:
                        continue
                    self.n_items = max(self.n_items, max(items))
                    self.n_test += len(items)
        self.n_items += 1
        self.n_users += 1
        #上面的一段代码：统计训练集中user，item的数量，下面一段代码就是创建相关矩阵，填好

        self.R = sp.dok_matrix((self.n_users, self.n_items), dtype=np.float32)

        self.train_items, self.test_set = {}, {}#添加训练集、测试集

        with open(train_file) as f_train:
            with open(test_file) as f_test:
                for l in f_train.readlines():
                    if len(l) == 0: break
                    l = l.strip('\n')
                    items = [int(i) for i in l.split(' ')]
                    uid, train_items = items[0], items[1:]

                    for idx, i in enumerate(train_items):
                        self.R[uid, i] = 1.

                    self.train_items[uid] = train_items

                for l in f_test.readlines():
                    if len(l) == 0: break
                    l = l.strip('\n')
                    try:
                        items = [int(i) for i in l.split(' ')]
                    except Exception:
                        continue

                    uid, test_items = items[0], items[1:]
                    self.test_set[uid] = test_items

    def _init_cpp_sampler(self):
        """初始化全局C++采样器单例"""
        global _cpp_sampler, _cpp_sampler_loaded

        if not _cpp_sampler_loaded:
            try:
                current_dir = os.path.dirname(os.path.abspath(__file__))
                parent_dir = os.path.dirname(current_dir)
                sys.path.insert(0, parent_dir)
                import cppimport
                if hasattr(sys.modules.get('__main__'), 'args'):
                    seed = sys.modules['__main__'].args.seed
                else:
                    seed = 2025  # 默认种子
                sample_module = cppimport.imp("source.sample")
                _cpp_sampler = sample_module.FastSampler(seed)
                print("C++扩展加载成功")
            except Exception as e:
                print(f"C++采样扩展加载失败: {e}")
                print("将使用原始Python采样")
                _cpp_sampler = None
            finally:
                _cpp_sampler_loaded = True

        # 设置实例的采样器引用
        self.cpp_sampler = _cpp_sampler

    def get_adj_mat(self):
        try:
            t1 = time()
            adj_mat = sp.load_npz(self.path + '/s_adj_mat.npz')
            norm_adj_mat = sp.load_npz(self.path + '/s_norm_adj_mat.npz')  #加入了度的邻接矩阵
            mean_adj_mat = sp.load_npz(self.path + '/s_mean_adj_mat.npz')
            print('already load adj matrix', adj_mat.shape, time() - t1)

        except Exception:
            adj_mat, norm_adj_mat, mean_adj_mat = self.create_adj_mat()
            sp.save_npz(self.path + '/s_adj_mat.npz', adj_mat)
            sp.save_npz(self.path + '/s_norm_adj_mat.npz', norm_adj_mat)
            sp.save_npz(self.path + '/s_mean_adj_mat.npz', mean_adj_mat)
        return adj_mat, norm_adj_mat, mean_adj_mat

    def create_adj_mat(self):
        t1 = time()
        adj_mat = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
        adj_mat = adj_mat.tolil()
        R = self.R.tolil()

        adj_mat[:self.n_users, self.n_users:] = R
        adj_mat[self.n_users:, :self.n_users] = R.T
        adj_mat = adj_mat.todok()
        print('already create adjacency matrix', adj_mat.shape, time() - t1)

        t2 = time()

        def normalized_adj_single(adj):
            rowsum = np.array(adj.sum(1))

            d_inv = np.power(rowsum, -1).flatten()
            d_inv[np.isinf(d_inv)] = 0.
            d_mat_inv = sp.diags(d_inv)

            norm_adj = d_mat_inv.dot(adj)
            return norm_adj.tocoo()

        norm_adj_mat = normalized_adj_single(adj_mat)
        mean_adj_mat = normalized_adj_single(adj_mat)

        print('already normalize adjacency matrix', time() - t2)
        return adj_mat.tocsr(), norm_adj_mat.tocsr(), mean_adj_mat.tocsr()

    #用于每个batch的训练
    def sample(self):
        return self._sample_original()

    def _sample_original(self):
        """原始BPR采样"""
        # 如果C++扩展可用，使用高性能原始采样
        if self.cpp_sampler is not None:
            try:
                # 准备train_items_dict，确保所有用户都有条目
                train_items_dict = []
                for u in range(self.n_users):
                    if u in self.train_items and len(self.train_items[u]) > 0:
                        train_items_dict.append(self.train_items[u])
                    else:
                        train_items_dict.append([])  # 空列表表示该用户没有训练数据

                return self.cpp_sampler.batch_sample(
                    self.exist_users,
                    train_items_dict,
                    self.batch_size,
                    self.n_items,
                    pos_samples_per_user=1,
                    neg_samples_per_user=1
                )
            except Exception as e:
                print(f"C++扩展加载失败，回退到Python实现: {e}")
                # 继续使用Python实现

        # Python原始采样实
        if self.batch_size <= self.n_users:
            users = rd.sample(self.exist_users, self.batch_size)
        else:
            users = [rd.choice(self.exist_users) for _ in range(self.batch_size)]

        def sample_pos_items_for_u(u, num):
            pos_items = self.train_items[u]
            n_pos_items = len(pos_items)
            pos_batch = []
            while True:
                if len(pos_batch) == num: break
                pos_id = np.random.randint(low=0, high=n_pos_items, size=1)[0]
                pos_i_id = pos_items[pos_id]
                if pos_i_id not in pos_batch:
                    pos_batch.append(pos_i_id)
            return pos_batch

        def sample_neg_items_for_u(u, num):
            neg_items = []
            while True:
                if len(neg_items) == num: break
                neg_id = np.random.randint(low=0, high=self.n_items, size=1)[0]
                if neg_id not in self.train_items[u] and neg_id not in neg_items:
                    neg_items.append(neg_id)
            return neg_items

        pos_items, neg_items = [], []
        for u in users:
            pos_items += sample_pos_items_for_u(u, 1)
            neg_items += sample_neg_items_for_u(u, 1)

        return users, pos_items, neg_items

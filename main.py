import numpy as np
import torch
import torch.nn as nn
import torch.sparse as sparse  # 稀疏
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import csv
import os
import time as tttt
import sys
import datetime
import math
from MODELs import *
from utility.helper import *
from utility.batch_test import *
from utility.parser import parse_args
from utility.load_data import Data
from utility.helper import set_random_seed

# 解析命令行参数并设置随机种子
args = parse_args()

# 打印运行命令
print("=" * 80)
print("运行命令:")
print(f"python {' '.join(sys.argv)}")
print("=" * 80)
print()

set_random_seed(args.seed)

# 创建数据生成器
data_generator = Data(path=args.data_path + args.dataset, batch_size=args.batch_size)

# 定义全局变量
USR_NUM, ITEM_NUM = data_generator.n_users, data_generator.n_items
N_TRAIN, N_TEST = data_generator.n_train, data_generator.n_test
BATCH_SIZE = args.batch_size
Ks = eval(args.Ks)

# 设置batch_test模块的全局变量
import utility.batch_test as batch_test_module
batch_test_module.args = args
batch_test_module.Ks = Ks
batch_test_module.data_generator = data_generator  # 复用同一个实例
batch_test_module.USR_NUM, batch_test_module.ITEM_NUM = USR_NUM, ITEM_NUM
batch_test_module.N_TRAIN, batch_test_module.N_TEST = N_TRAIN, N_TEST
batch_test_module.BATCH_SIZE = BATCH_SIZE

def lamb(epoch):
    epoch += 0
    return 0.95 ** (epoch / 14)

result = []
alpha11=args.alpha1
alpha12=args.alpha2
Lambda=args.Lambda
beta=0.0
type=f"3_4_MCSGCF_lambda_{Lambda}"
name=f"{type}_lr_{args.lr}__alpha_{alpha11}_ssl_reg_{args.ssl_reg}_dataset_{args.dataset}_emb_size_{args.embed_size}{args.layer_size}"

# 创建带时间戳的TensorBoard日志目录（如果启用）
writer = None
test_writers = {}  # 用于存储不同指标和K值的writer
if args.tensorboard:
    import datetime
    timestamp = datetime.datetime.now().strftime("%y-%m-%d-%H-%M-%S")
    base_tb_log_dir = f"runs/{timestamp}-{name}"

    # 创建主训练日志目录
    os.makedirs(base_tb_log_dir, exist_ok=True)
    writer = SummaryWriter(base_tb_log_dir)

    # 为每个测试指标和K值创建独立的writer
    k_list_str = ','.join(map(str, Ks))  # 生成如 "3,5,10" 的字符串
    for metric in ['Recall', 'NDCG', 'MAP']:
        for k in Ks:
            test_log_dir = f"{base_tb_log_dir}/Test/{metric}@[{k_list_str}]/{k}"
            os.makedirs(test_log_dir, exist_ok=True)
            test_writers[f'{metric}@{k}'] = SummaryWriter(test_log_dir)

    print(f"TensorBoard日志已启用: {base_tb_log_dir}")
else:
    print("TensorBoard日志已关闭")

txt = open(f"./{name}.txt", "a")
txt.write(name + "\n")

def jaccard_similarity(matrix):
    intersection = np.dot(matrix, matrix.T)
    square_sum = np.diag(intersection)  # 获取对角线上的元素
    union = square_sum[:, None] + square_sum - intersection
    return np.divide(intersection, union)
def quan_jac(new_matrix,matrix):
    intersection = np.dot(new_matrix, matrix.T)
    D = np.diag(intersection)
    U=D[:, None]+D.T
    fenmu=U-intersection
    sim=intersection/fenmu
    return sim
def new_inter_matrix(inter):#user_inter
    item_sum=np.sum(inter,axis=0)+ Lambda
    user_sum=np.sum(inter,axis=1)+ Lambda
    item_fenmu=np.log(item_sum)
    user_fenmu=np.log(user_sum)
    item_fenzi=np.ones_like(item_fenmu)
    user_fenzi=np.ones_like(user_fenmu)
    item_pop=item_fenzi/item_fenmu
    user_pop=user_fenzi/user_fenmu
    new_user_inter=inter*item_pop
    new_item_inter=inter.T*user_pop
    return new_user_inter,new_item_inter

class Model_Wrapper(object):
    def __init__(self, data_config, pretrain_data):
        # argument settings
        self.model_type = args.model_type
        self.adj_type = args.adj_type
        self.alg_type = args.alg_type
        # eval()去掉字符串两边的引号
        self.mess_dropout = eval(args.mess_dropout)

        self.pretrain_data = pretrain_data

        self.n_users = data_config['n_users']
        self.n_items = data_config['n_items']
        self.norm_adj = data_config['norm_adj']
        self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).cuda()

        self.record_alphas = False
        self.lr = args.lr
        self.emb_dim = args.embed_size
        self.batch_size = args.batch_size
        self.weight_size = eval(args.layer_size)
        self.n_layers = len(self.weight_size)

        self.model_type += '_%s_%s_layers%d' % (self.adj_type, self.alg_type, self.n_layers)

        self.regs = eval(args.regs)
        self.decay = self.regs[0]

        self.verbose = args.verbose

        print('model_type is {}'.format(self.model_type))

        self.weights_save_path = f"w/{args.dataset}"
        self.result_message = []
        """
        *********************************************************
        Compute Graph-based Representations of all users & items via Message-Passing Mechanism of Graph Neural Networks.
        """

        print('----self.alg_type is {}----'.format(self.alg_type))

        # SSL loss exponent parameters
        self.ssl_sim_power = args.ssl_sim_power
        self.ssl_coeff_power = args.ssl_coeff_power

        if self.alg_type in ['lgcn']:
            self.model = LGCN(self.n_users, self.n_items, self.emb_dim, self.weight_size, self.mess_dropout)
        else:
            raise Exception('Dont know which model to train')

        self.adj_user_norm, self.adj_item_norm, self.norm_interact_adj = self.build_adj(args.data_path + args.dataset + '/TE.csv')

        self.model = self.model.cuda()
        self.adj_user_norm = self.adj_user_norm.cuda()
        self.adj_item_norm = self.adj_item_norm.cuda()
        # norm_interact_adj已经在build_adj中移到GPU
        self.cl_temp = args.cl_temp

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        self.lr_scheduler = self.set_lr_scheduler()

        # ========== 缓存测试用户列表（避免每轮重复创建）==========
        self.users_to_test = list(data_generator.test_set.keys())
        print(f"✓ Cached {len(self.users_to_test)} test users")

        # ========== 预构建训练集GPU mask（避免测试时CPU循环）==========
        self.train_mask_gpu = self._build_train_mask_gpu()
        print(f"✓ Built train mask on GPU: {self.train_mask_gpu.shape}, sparsity={self.train_mask_gpu.sum().item() / self.train_mask_gpu.numel():.4f}")


    def _build_train_mask_gpu(self):
        """
        预构建训练集mask
        """
        print("Building train mask on GPU...")
        train_mask = torch.zeros(self.n_users, self.n_items, dtype=torch.bool)

        # 向量化构建：收集所有(user, item)索引对
        user_indices = []
        item_indices = []

        for u, items in data_generator.train_items.items():
            if len(items) > 0:
                user_indices.extend([u] * len(items))
                item_indices.extend(items)

        # 批量设置mask
        if len(user_indices) > 0:
            user_indices = torch.LongTensor(user_indices)
            item_indices = torch.LongTensor(item_indices)
            train_mask[user_indices, item_indices] = True

        # 移到GPU
        return train_mask.cuda()

    def contrastive_loss(self, homo_emb, hetero_emb, coeff_matrix, temperature=0.2):
        batch_size = homo_emb.shape[0]

        # 归一化embedding（确保余弦相似度在[-1,1]范围）
        homo_emb = F.normalize(homo_emb, dim=1)
        hetero_emb = F.normalize(hetero_emb, dim=1)

        # === 关键：hetero作为query，homo作为candidates ===

        # 相似度矩阵：hetero → homo（跨图）
        # sim_e2h[i,j] = cos_sim(hetero[i], homo[j]) / temperature
        sim_e2h = torch.matmul(hetero_emb, homo_emb.T) / temperature

        # 构建权重矩阵（只用于负样本）
        diagonal_mask = torch.eye(batch_size, device=coeff_matrix.device)

        # 负样本权重：对角线=0（正样本不参与权重加成）
        # weights[i,i] = 0（正样本）
        # weights[i,k≠i] = coeff_matrix[i,k]（负样本，根据Jaccard过滤）
        weights = coeff_matrix * (1 - diagonal_mask)

        # 计算exp（在ReLU之后）
        exp_e2h = torch.exp(sim_e2h)  # hetero → homo

        # 正样本的exp值（对角线元素）
        exp_pos = torch.diagonal(exp_e2h)  # [batch_size]

        # 分母：正样本 exp(pos) + 负样本加权和 Σ w_ik·exp(neg_k)
        # weighted_neg_sum[i] = Σ_{k≠i} weights[i,k]·exp(ReLU(sim(hetero[i], homo[k])))
        weighted_neg_sum = torch.sum(weights * exp_e2h, dim=1)  # [batch_size]

        # 标准InfoNCE分母：正样本 + 负样本
        denominator = exp_pos + weighted_neg_sum

        # 正样本的相似度（对角线元素）
        # pos_sim[i] = ReLU(sim(hetero[i], homo[i]))
        pos_sim = torch.diagonal(sim_e2h)  # [batch_size]

        loss = -torch.mean(pos_sim - torch.log(denominator + 1e-8))

        return loss

    def implicit_supervision_loss(self, users, pos_items, ua_embeddings, ia_embeddings):
        """
        隐式监督损失
        """
        # 归一化所有embedding
        n_ua_embeddings = F.normalize(ua_embeddings, dim=1)
        n_ia_embeddings = F.normalize(ia_embeddings, dim=1)

        # 用户相似度计算：batch_users vs all_users
        # sim_user: [batch_size, n_users]
        sim_user = torch.pow(
            torch.relu(torch.matmul(n_ua_embeddings[users], torch.transpose(n_ua_embeddings, 0, 1))),
            self.ssl_sim_power
        )

        # 物品相似度计算：batch_items vs all_items
        # sim_item: [batch_size, n_items]
        sim_item = torch.pow(
            torch.relu(torch.matmul(n_ia_embeddings[pos_items], torch.transpose(n_ia_embeddings, 0, 1))),
            self.ssl_sim_power
        )

        # 系数加权：coeff_u[users] shape [batch_size, n_users]
        cos_loss_u = torch.sum(torch.mul(self.coeff_u[users], sim_user),dim=0)
        cos_loss_i = torch.sum(torch.mul(self.coeff_i[pos_items], sim_item),dim=0)

        # 平均损失
        batch_ssl_loss = torch.mean(cos_loss_u) + torch.mean(cos_loss_i)

        return batch_ssl_loss

    def get_D_inv(self, Hadj):  # V^-0.5,E^-1

        H = sp.coo_matrix(Hadj.shape)
        H.row = Hadj.row.copy()
        H.col = Hadj.col.copy()
        H.data = Hadj.data.copy()
        rowsum = np.array(H.sum(1))

        Dv_inv = np.power(rowsum, -1).flatten()
        Dv_inv[np.isinf(Dv_inv)] = 0.
        Dv_mat_inv = sp.diags(Dv_inv)
        return Dv_mat_inv

    def mask(self, jac, alpha):
        m = np.ones_like(jac)
        # sim_index = jac >= alpha
        # m[sim_index] = 0
        # np.fill_diagonal(m, 1.0)
        np.fill_diagonal(m,0.0)
        return m

    def build_adj(self, file):
        # 缓存文件路径（保存在数据集目录下）
        dataset_dir = os.path.dirname(file)
        jaccard_cache = os.path.join(dataset_dir, f"{Lambda}_jaccard_matrices.npz")

        # 尝试加载 Jaccard 矩阵缓存
        if os.path.exists(jaccard_cache):
            print(f"[Cache] 加载 Jaccard 相似度矩阵缓存: {jaccard_cache}")
            cache_data = np.load(jaccard_cache, allow_pickle=True)
            J_u = cache_data['J_u']
            J_i = cache_data['J_i']
            user_inter = cache_data['user_inter']  # 需要用于构建异构图
            print(f"[Cache] Jaccard 矩阵加载完成: J_u {J_u.shape}, J_i {J_i.shape}")
        else:
            print(f"[Cache] 缓存不存在，开始构建 Jaccard 相似度矩阵...")
            user_inter = np.zeros((USR_NUM, ITEM_NUM))  # 用户与物品的交互矩阵
            items_inter = np.zeros((ITEM_NUM, USR_NUM))  # 物品与用户的交互矩阵
            with open(file) as f:
                for l in f.readlines():
                    if len(l) == 0: break
                    l = l.strip("\n").split(" ")
                    uid = int(l[0])
                    items = [int(j) for j in l[1:]]
                    user_inter[uid, items] = 1
                    items_inter[items, uid] = 1

            # 对交互矩阵去偏处理（降低热门物品/活跃用户权重）
            new_user_inter, new_item_inter = new_inter_matrix(user_inter)

            # 计算 Jaccard 相似度矩阵
            print("[Cache] 计算用户 Jaccard 相似度...")
            J_u = quan_jac(new_user_inter, user_inter)
            print("[Cache] 计算物品 Jaccard 相似度...")
            J_i = quan_jac(new_item_inter, items_inter)

            # 保存缓存（保存 J_u, J_i 和 user_inter）
            print(f"[Cache] 保存 Jaccard 矩阵缓存: {jaccard_cache}")
            np.savez(jaccard_cache, J_u=J_u, J_i=J_i, user_inter=user_inter)
            print(f"[Cache] Jaccard 矩阵缓存保存完成")

        # 计算用户相似度矩阵的系数（依赖于 alpha1 参数）
        reg1_u = -(J_u - alpha11)
        np.fill_diagonal(reg1_u, 0.0)
        self.coeff_u = torch.FloatTensor(reg1_u).cuda()
        self.coeff_u = torch.relu(self.coeff_u)
        self.coeff_uc=self.coeff_u                # 给对比学习
        self.coeff_u = torch.pow(self.coeff_u, self.ssl_coeff_power)
        self.coeff_u = args.ssl_reg * self.coeff_u
        # 筛选高相似度用户对
        indices = np.where(J_u > alpha11)
        values = J_u[indices]
        # 构建用户相似度图的邻接矩阵
        adj_user = sp.coo_matrix((values, indices), (USR_NUM, USR_NUM))
        D_1 = self.get_D_inv(adj_user)
        D_1 = self.sparse_mx_to_torch_sparse_tensor(D_1)
        self.adj_user = self.sparse_mx_to_torch_sparse_tensor(adj_user)
        # 行归一化
        self.adj_user_norm=torch.sparse.mm(D_1,self.adj_user)

        # 计算物品相似度矩阵的系数（依赖于 alpha2 参数）
        # J_i 已从缓存加载或计算完成
        # 保存完整Jaccard矩阵供PSB使用（静态rho，避免embedding崩溃）
        self.item_sim_matrix = torch.FloatTensor(J_i).cuda()

        reg1_i = -(J_i - alpha12)
        np.fill_diagonal(reg1_i, 0.0)
        self.coeff_i = torch.FloatTensor(reg1_i).cuda()
        self.coeff_i = torch.relu(self.coeff_i)
        self.coeff_ic = self.coeff_i
        self.coeff_i = torch.pow(self.coeff_i, self.ssl_coeff_power)
        self.coeff_i = args.ssl_reg * self.coeff_i
        # 筛选高相似度物品对
        indices = np.where(J_i >alpha12)
        values = J_i[indices]
        # 构建物品相似度图的邻接矩阵
        adj_item = sp.coo_matrix((values, indices), (ITEM_NUM, ITEM_NUM))
        Di_1 = self.get_D_inv(adj_item)
        Di_1 = self.sparse_mx_to_torch_sparse_tensor(Di_1)
        self.adj_item = self.sparse_mx_to_torch_sparse_tensor(adj_item)
        # 行归一化
        self.adj_item_norm=torch.sparse.mm(Di_1,self.adj_item)

        # ========== 构建异构交互图（新增）==========
        # 构建异构图（user-item交互图）并归一化
        # 缓存归一化的交互图（保存在数据集目录下）
        dataset_dir = os.path.dirname(file)
        norm_interact_cache = os.path.join(dataset_dir, "norm_interact_adj.npz")

        if os.path.exists(norm_interact_cache):
            print(f"[Cache] 加载归一化交互图缓存: {norm_interact_cache}")
            cache_data = np.load(norm_interact_cache, allow_pickle=True)
            # 从缓存加载稀疏矩阵的数据
            data = cache_data['data']
            row = cache_data['row']
            col = cache_data['col']
            shape = tuple(cache_data['shape'])
            norm_interact_adj = sp.coo_matrix((data, (row, col)), shape=shape)
            self.norm_interact_adj = self.sparse_mx_to_torch_sparse_tensor(norm_interact_adj).cuda()
            n_nodes = shape[0]
            print(f"[Cache] 归一化交互图加载完成: {n_nodes} nodes, {len(data)} edges")
        else:
            print("Building heterogeneous interaction graph...")
            n_nodes = self.n_users + self.n_items
            interact_adj = sp.dok_matrix((n_nodes, n_nodes), dtype=np.float32)

            # 填充user->item和item->user边
            interact_adj[:self.n_users, self.n_users:] = user_inter
            interact_adj[self.n_users:, :self.n_users] = user_inter.T

            # 对称归一化：D^-0.5 * A * D^-0.5
            interact_adj = interact_adj.tocoo()
            rowsum = np.array(interact_adj.sum(1)).flatten()
            d_inv_sqrt = np.power(rowsum, -0.5)
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            norm_interact_adj = d_mat_inv_sqrt.dot(interact_adj).dot(d_mat_inv_sqrt).tocoo()

            self.norm_interact_adj = self.sparse_mx_to_torch_sparse_tensor(norm_interact_adj).cuda()
            print(f"Interaction graph built: {n_nodes} nodes, {interact_adj.nnz} edges")

            # 保存归一化图到缓存
            print(f"[Cache] 保存归一化交互图缓存: {norm_interact_cache}")
            np.savez(norm_interact_cache,
                     data=norm_interact_adj.data,
                     row=norm_interact_adj.row,
                     col=norm_interact_adj.col,
                     shape=norm_interact_adj.shape)
            print(f"[Cache] 归一化交互图缓存保存完成")

        # ========== 从sparse tensor提取所有edges用于对齐损失，并移到GPU ==========
        print("Extracting edges from similarity graphs for alignment loss...")

        # 从adj_user提取用户图的所有边，并移到GPU
        user_indices = self.adj_user._indices()  # [2, n_edges]
        self.user_edge_src = user_indices[0].cuda()  # [n_edges], 移到GPU
        self.user_edge_dst = user_indices[1].cuda()  # [n_edges], 移到GPU

        # 从adj_item提取物品图的所有边，并移到GPU
        item_indices = self.adj_item._indices()  # [2, n_edges]
        self.item_edge_src = item_indices[0].cuda()  # [n_edges], 移到GPU
        self.item_edge_dst = item_indices[1].cuda()  # [n_edges], 移到GPU

        print(f"Extracted {self.user_edge_src.shape[0]} user edges and {self.item_edge_src.shape[0]} item edges")
        # ========== Edges准备完毕，已在GPU ==========

        # 默认权重：均等
        self.user_weight = 1.0
        self.item_weight = 1.0

        return self.adj_user_norm, self.adj_item_norm, self.norm_interact_adj

    def set_lr_scheduler(self):  # lr_scheduler：学习率调度器
        fac = lamb
        scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=fac)
        # 每次的lr值：来自优化器的初始lr乘上一个lambda
        return scheduler

    def save_model(self):
        ensureDir(self.weights_save_path)
        torch.save(self.model.state_dict(), self.weights_save_path)

    def load_model(self):
        self.model.load_state_dict(torch.load(self.weights_save_path))

    def test(self, users_to_test, drop_flag=False, batch_test_flag=False):
        self.model.eval()  # 评估模式，batchnorm和Drop层不起作用，相当于self.model.train(False)
        with torch.no_grad():
            homo_u, homo_i, hetero_u, hetero_i = self.model(
                self.adj_user_norm, self.adj_item_norm, self.norm_interact_adj)

            # 融合向量：1/2(homo + hetero)
            ua_embeddings = 0.5 * (homo_u + hetero_u)
            ia_embeddings = 0.5 * (homo_i + hetero_i)
            # ua_embeddings = homo_u
            # ia_embeddings = homo_i

        result = test_torch(ua_embeddings, ia_embeddings, users_to_test, self.train_mask_gpu)

        return result

    def train(self):
        training_time_list = []
        loss_loger, rec_loger, ndcg_loger, map_loger = [], [], [], []
        stopping_step = 10
        should_stop = False
        cur_best_pre_0 = 0.

        n_batch = data_generator.n_train // args.batch_size + 1

        for epoch in range(args.epoch):
            t1 = time()
            # 使用tensor累加避免每个batch的.item()开销
            loss_tensor = torch.tensor(0.0, device='cuda')
            sup_loss_tensor = torch.tensor(0.0, device='cuda')
            reg_loss_tensor = torch.tensor(0.0, device='cuda')
            cl_loss_tensor = torch.tensor(0.0, device='cuda')  # 对比学习损失
            ssl_loss_tensor = torch.tensor(0.0, device='cuda')  # 隐式监督损失
            align_loss_tensor = torch.tensor(0.0, device='cuda')  # GK模式的对齐损失
            n_batch = data_generator.n_train // args.batch_size + 1
            f_time, b_time, loss_time, opt_time, clip_time, emb_time = 0., 0., 0., 0., 0., 0.
            sample_time = 0.

            # ========== 预计算控制标志（避免每个batch重复判断）==========
            enable_cl = args.cl_reg > 0
            enable_ssl = args.ssl_reg > 0

            # ========== 预采样整个epoch的数据（减少CPU→GPU传输）==========
            sample_t1 = time()
            # 原始BPR模式：采样3个数组（users, pos_items, neg_items）
            epoch_users_list, epoch_pos_list, epoch_neg_list = [], [], []

            for _ in range(n_batch):
                users, pos_items, neg_items = data_generator.sample()
                epoch_users_list.append(users)
                epoch_pos_list.append(pos_items)
                epoch_neg_list.append(neg_items)

            # 一次性转为GPU tensor
            epoch_users = torch.LongTensor(np.concatenate(epoch_users_list)).cuda()
            epoch_pos_items = torch.LongTensor(np.concatenate(epoch_pos_list)).cuda()
            epoch_neg_items = torch.LongTensor(np.concatenate(epoch_neg_list)).cuda()

            # 清理临时列表
            del epoch_users_list, epoch_pos_list, epoch_neg_list

            sample_time = time() - sample_t1

            # ========== 开始训练循环（从GPU切片获取数据）==========
            for idx in range(n_batch):
                self.model.train()  # 模型为训练模式，像Dropout，Normalize这些层就会起作用，测试模式不会

                self.optimizer.zero_grad()

                # ========== 从GPU tensor切片获取当前batch数据 ==========
                start = idx * args.batch_size
                end = (idx + 1) * args.batch_size
                
                batch_cl_loss = torch.tensor(0.0, device='cuda')
                batch_ssl_loss = torch.tensor(0.0, device='cuda')

                # 从预采样的GPU tensor切片
                users = epoch_users[start:end]
                pos_items = epoch_pos_items[start:end]
                neg_items = epoch_neg_items[start:end]

                # ========== 双图前向传播 ==========
                homo_u, homo_i, hetero_u, hetero_i = self.model(
                    self.adj_user_norm, self.adj_item_norm, self.norm_interact_adj)

                # ========== 向量融合：1/2(homo + hetero) ==========
                ua_embeddings = 0.5 * (homo_u + hetero_u)
                ia_embeddings = 0.5 * (homo_i + hetero_i)

                u_g_embeddings = ua_embeddings[users]
                pos_i_g_embeddings = ia_embeddings[pos_items]
                neg_i_g_embeddings = ia_embeddings[neg_items]

                # 使用原始BPR损失
                batch_sup_loss, batch_reg_loss = self.original_bpr_loss(
                    u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings
                )

                # ========== 对比学习损失 ==========

                if enable_cl:
                    # 提取batch内用户的Jaccard权重矩阵（用于过滤负样本）
                    coeff_u_batch = self.coeff_uc[users][:, users]  # [batch_users, batch_users]

                    cl_loss_u = self.contrastive_loss(
                        homo_u[users], hetero_u[users], coeff_u_batch, self.cl_temp)

                    # 对物品去重并提取权重矩阵
                    unique_pos_items, inverse_indices = torch.unique(pos_items, return_inverse=True)
                    coeff_i_batch = self.coeff_ic[unique_pos_items][:, unique_pos_items]  # [unique_items, unique_items]

                    cl_loss_i = self.contrastive_loss(
                        homo_i[unique_pos_items], hetero_i[unique_pos_items],
                        coeff_i_batch, self.cl_temp)

                    batch_cl_loss = cl_loss_u + cl_loss_i

        
                if enable_ssl:
                    n_homo_u = F.normalize(homo_u, dim=1)
                    n_homo_i = F.normalize(homo_i, dim=1)

                    # 用户相似度计算：batch_homo_u vs all_homo_u
                    sim_user = torch.pow(
                        torch.relu(torch.matmul(n_homo_u[users], torch.transpose(n_homo_u, 0, 1))),
                        self.ssl_sim_power
                    )

                    # 物品相似度计算：batch_homo_i vs all_homo_i
                    sim_item = torch.pow(
                        torch.relu(torch.matmul(n_homo_i[pos_items], torch.transpose(n_homo_i, 0, 1))),
                        self.ssl_sim_power
                    )

                    # 系数加权
                    cos_loss_u = torch.sum(torch.mul(self.coeff_u[users], sim_user), dim=0)
                    cos_loss_i = torch.sum(torch.mul(self.coeff_i[pos_items], sim_item), dim=0)

                    # 平均损失
                    batch_ssl_loss = torch.mean(cos_loss_u) + torch.mean(cos_loss_i)

                # ========== 总损失 ==========
                batch_loss = batch_sup_loss + batch_reg_loss + args.cl_reg * batch_cl_loss + batch_ssl_loss
                batch_loss.backward()
                self.optimizer.step()

                # 累加tensor避免每个batch的.item()开销
                loss_tensor += batch_loss.detach()
                sup_loss_tensor += batch_sup_loss.detach()
                reg_loss_tensor += batch_reg_loss.detach()
                cl_loss_tensor += (args.cl_reg * batch_cl_loss).detach()
                ssl_loss_tensor += batch_ssl_loss.detach()

            self.lr_scheduler.step()  # 学习率更新

            # ========== 清理预采样的GPU tensor==========
            del epoch_users, epoch_pos_items, epoch_neg_items

            # Epoch结束，转换tensor为float用于打印
            loss = loss_tensor.item()
            sup_loss = sup_loss_tensor.item()
            reg_loss = reg_loss_tensor.item()
            cl_loss = cl_loss_tensor.item()
            ssl_loss = ssl_loss_tensor.item()

            # 清理embedding变量
            del ua_embeddings, ia_embeddings, neg_i_g_embeddings, homo_u, homo_i, hetero_u, hetero_i


            if math.isnan(loss) == True:
                print('ERROR: loss is nan.')
                sys.exit()

            # print the test evaluation metrics each 10 epochs; pos:neg = 1:10.
            if (epoch + 1) % 10 != 0:
                if args.verbose > 0 and epoch % args.verbose == 0:
                    perf_str = 'Epoch %d [%.1fs]: train==[%.5f=%.5f +%.5f +%.5f +%.5f]' % (
                        epoch, time() - t1, loss, sup_loss, reg_loss, cl_loss, ssl_loss)
                    print(perf_str)

                    # 记录训练损失到TensorBoard（如果启用）
                    if writer:
                        writer.add_scalar('Loss/Total', loss, epoch)
                        writer.add_scalar('Loss/Supervised', sup_loss, epoch)
                        writer.add_scalar('Loss/Regularization', reg_loss, epoch)
                        writer.add_scalar('Loss/CL', cl_loss, epoch)
                        writer.add_scalar('Loss/SSL', ssl_loss, epoch)

            t2 = time()
            if epoch % 10 and epoch < 200:
                continue
            if epoch > 200 and epoch % 5:
                continue
            # 使用缓存的测试用户列表
            ret = self.test(self.users_to_test, drop_flag=True)
            training_time_list.append(t2 - t1)

            t3 = time()

            recall = ret['recall']
            ndcg = ret['ndcg']
            Map = ret['map']
            recall = [round(num, 5) for num in recall]
            ndcg = [round(num, 5) for num in ndcg]
            Map = [round(num, 5) for num in Map]

            loss_loger.append(loss)
            rec_loger.append(recall)
            ndcg_loger.append(ndcg)
            map_loger.append(Map)

            tt1 = t2 - t1
            tt2 = t3 - t2

            if args.verbose > 0:
                perf_str = f'Epoch {epoch} [{tt1:.1f}s + {tt2:.1f}s]: train==[{loss:.3f}={sup_loss:.3f} +{reg_loss:.3f} +{cl_loss:.4f} +{ssl_loss:.4f}],' \
                           f' recall={recall}, ndcg={ndcg}, map={Map}'
                result.append(perf_str + "\n")

                global txt
                txt.write(perf_str + "\n")
                txt.close()
                txt = open(f"./{name}.txt", "a")
                print(perf_str)

                # 记录测试指标到TensorBoard（如果启用）
                if writer:
                    # 记录各个K值的recall、ndcg、map到对应的专用writer
                    for i, k in enumerate(Ks):
                        # 使用对应K值的专用writer记录指标
                        if f'Recall@{k}' in test_writers:
                            test_writers[f'Recall@{k}'].add_scalar('Recall', recall[i], epoch)
                        if f'NDCG@{k}' in test_writers:
                            test_writers[f'NDCG@{k}'].add_scalar('NDCG', ndcg[i], epoch)
                        if f'MAP@{k}' in test_writers:
                            test_writers[f'MAP@{k}'].add_scalar('MAP', Map[i], epoch)
            cur_best_pre_0, stopping_step, should_stop = early_stopping(ret['ndcg'][-1], cur_best_pre_0,
                                                                        stopping_step, expected_order='acc',
                                                                        flag_step=8)

            # *********************************************************
            # early stopping when cur_best_pre_0 is decreasing for ten successive steps.
            if should_stop:
                break

            # *********************************************************
            # save the user & item embeddings for pretraining.
            if ret['ndcg'][-1] == cur_best_pre_0 and args.save_flag == 1:
                self.save_model()
                if self.record_alphas:
                    self.best_alphas = [i for i in self.model.get_alphas()]
                print('save the weights in path: ', self.weights_save_path)

            # print the final recommendation results to csv files.
        if args.save_recom:
            results_save_path = r'./output/%s/rec_result.csv' % (args.dataset)
            self.save_recResult(results_save_path)

        if rec_loger != []:
            self.print_final_results(rec_loger, ndcg_loger, map_loger)

    def norm(self, adj):  # D^-1 * A
        rowsum = np.array(adj.sum(1))
        d_inv = np.power(rowsum, -1).flatten()
        d_inv[np.isinf(d_inv)] = 0.
        d_mat_inv = sp.diags(d_inv)
        norm_adj = d_mat_inv.dot(adj)
        return norm_adj.tocoo()


    def save_recResult(self, outputPath):
        # used for reverve the recommendation lists
        recommendResult = {}
        u_batch_size = BATCH_SIZE * 2
        i_batch_size = BATCH_SIZE

        # 使用缓存的测试用户列表
        n_test_users = len(self.users_to_test)
        n_user_batchs = n_test_users // u_batch_size + 1
        count = 0

        # calculate the result by our own
        # get the latent factors
        self.model.eval()
        with torch.no_grad():
            homo_u, homo_i, hetero_u, hetero_i = self.model(
                self.adj_user_norm, self.adj_item_norm, self.norm_interact_adj)

            # 融合向量：1/2(homo + hetero)
            ua_embeddings = 0.5 * (homo_u + hetero_u)
            ia_embeddings = 0.5 * (homo_i + hetero_i)

        embeddings=torch.cat((ua_embeddings, ia_embeddings),dim=0)
        torch.save(embeddings, 'embeddings.pt')
        # get result in batch
        for u_batch_id in range(n_user_batchs):
            start = u_batch_id * u_batch_size
            end = (u_batch_id + 1) * u_batch_size
            user_batch = self.users_to_test[start: end]
            item_batch = range(ITEM_NUM)
            u_g_embeddings = ua_embeddings[user_batch]
            i_g_embeddings = ia_embeddings[item_batch]
            # get the ratings
            rate_batch = torch.matmul(u_g_embeddings, torch.transpose(i_g_embeddings, 0, 1))
            # move from GPU to CPU
            rate_batch = rate_batch.detach().cpu().numpy()
            # contact each user's ratings with his id
            user_rating_uid = zip(rate_batch, user_batch)
            # now for each user, calculate his ratings and recommendation
            for x in user_rating_uid:
                # user u's ratings for user u
                rating = x[0]
                # uid
                u = x[1]
                training_items = data_generator.train_items[u]
                user_pos_test = data_generator.test_set[u]
                all_items = set(range(ITEM_NUM))
                test_items = list(all_items - set(training_items))
                item_score = {}
                for i in test_items:
                    item_score[i] = rating[i]
                K_max = max(Ks)
                K_max_item_score = heapq.nlargest(K_max, item_score, key=item_score.get)
                recommendResult[u] = K_max_item_score

        # output the result to csv file.
        ensureDir(outputPath)
        with open(outputPath, 'w') as f:
            print("----the recommend result has %s items." % (len(recommendResult)))
            for key in recommendResult.keys():  # due to that all users have been used for test and the subscripts start from 0.
                outString = ""
                for v in recommendResult[key]:
                    outString = outString + "," + str(v)
                f.write("%s%s\n" % (key, outString))
                # f.write("%s,%s\n"%(key,recommendResult[key]))

    def print_final_results(self, rec_loger, ndcg_loger, map_loger):
        recs = np.array(rec_loger)
        best_rec_0 = max(recs[:, 0])
        idx = list(recs[:, 0]).index(best_rec_0)
        t = time() - t0

        final_perf = f"Best Iter=[{idx}]@[{t:.1f}]\trecall={rec_loger[idx]}, ndcg={ndcg_loger[idx]}, map={map_loger[idx]}"
        txt.write(final_perf + "\n")
        txt.close()
        print(final_perf)

    # Original BPR Loss
    def original_bpr_loss(self, users, pos_items, neg_items):
        """
        原始BPR损失函数
        Args:
            users: 用户embeddings
            pos_items: 正样本物品embeddings
            neg_items: 负样本物品embeddings
        """
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)

        regularizer = 1. / 2 * (users ** 2).sum() + 1. / 2 * (pos_items ** 2).sum() + 1. / 2 * (neg_items ** 2).sum()
        regularizer = regularizer / self.batch_size

        maxi = F.logsigmoid(pos_scores - neg_scores)
        mf_loss = -torch.mean(maxi)

        emb_loss = self.decay * regularizer
        return mf_loss, emb_loss

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a scipy sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape, dtype=torch.float32)

    def get_sparse_tensor_value(self, X):
        coo = X.tocoo().astype(np.float32)
        indices = np.mat([coo.row, coo.col]).transpose()
        return indices, coo.data, coo.shape

if __name__ == '__main__':
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    config = dict()
    config['n_users'] = data_generator.n_users
    config['n_items'] = data_generator.n_items

    """
    *********************************************************
    Generate the Laplacian matrix, where each entry defines the decay factor (e.g., p_ui) between two connected nodes.
    # """
    plain_adj, norm_adj, mean_adj = data_generator.get_adj_mat()

    config['norm_adj'] = norm_adj
    config['plain_adj'] = plain_adj

    t0 = time()

    # -1则加载embeddings
    pretrain_data = None

    print("okk")
    Engine = Model_Wrapper(data_config=config, pretrain_data=pretrain_data)
    if args.pretrain:
        print('pretrain path: ', Engine.weights_save_path)
        if os.path.exists(Engine.weights_save_path):
            Engine.load_model()
            ret = Engine.test(Engine.users_to_test, drop_flag=True)
            cur_best_pre_0 = ret['recall'][0]

            pretrain_ret = 'pretrained model recall=[%.5f, %.5f],' \
                           'ndcg=[%.5f, %.5f], map=[%.5f, %.5f]' % \
                           (ret['recall'][0], ret['recall'][-1],
                            ret['ndcg'][0], ret['ndcg'][-1],
                            ret['map'][0], ret['map'][-1])
            print(pretrain_ret)
        else:
            print('Cannot load pretrained model. Start training from stratch')
    else:
        print('without pretraining')
    Engine.train()

    # 关闭TensorBoard writer
    if writer:
        writer.close()
        # 关闭所有测试指标的专用writer
        for key, test_writer in test_writers.items():
            test_writer.close()
        print(f"TensorBoard日志已关闭")

    # os.system("./utility/shutdown.sh")
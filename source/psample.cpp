/*
<%
setup_pybind11(cfg)
%>
*/
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <vector>
#include <unordered_set>
#include <random>
#include <algorithm>

namespace py = pybind11;

class PopularitySampler {
private:
    std::random_device rd;
    std::mt19937 gen;

public:
    PopularitySampler(unsigned int seed = 2025) : gen(seed) {}

    // 从指定物品集合中采样负样本
    std::vector<int> sample_neg_items_from_set(
        const std::vector<int>& pos_items,
        const std::vector<int>& item_set,
        int num_samples) {

        std::vector<int> neg_items;
        std::unordered_set<int> pos_set(pos_items.begin(), pos_items.end());
        std::unordered_set<int> sampled_set;

        // 如果候选集为空，返回空向量
        if (item_set.empty()) {
            return neg_items;
        }

        std::uniform_int_distribution<> dis(0, item_set.size() - 1);

        while (neg_items.size() < num_samples) {
            int idx = dis(gen);
            int candidate = item_set[idx];

            // 检查是否为正样本或已采样
            if (pos_set.find(candidate) == pos_set.end() &&
                sampled_set.find(candidate) == sampled_set.end()) {
                neg_items.push_back(candidate);
                sampled_set.insert(candidate);
            }
        }

        return neg_items;
    }

    // 快速正采样函数
    std::vector<int> sample_pos_items_for_user(
        const std::vector<int>& pos_items,
        int num_samples) {

        if (num_samples >= pos_items.size()) {
            return pos_items;
        }

        std::vector<int> result;
        std::unordered_set<int> sampled_indices;
        std::uniform_int_distribution<> dis(0, pos_items.size() - 1);

        while (result.size() < num_samples) {
            int idx = dis(gen);
            if (sampled_indices.find(idx) == sampled_indices.end()) {
                result.push_back(pos_items[idx]);
                sampled_indices.insert(idx);
            }
        }

        return result;
    }

    // 采样用户
    std::vector<int> sample_users(
        const std::vector<int>& exist_users,
        int batch_size) {

        std::vector<int> users;

        if (batch_size <= exist_users.size()) {
            // 使用shuffle + resize来采样不重复的用户
            std::vector<int> temp_users = exist_users;
            std::shuffle(temp_users.begin(), temp_users.end(), gen);
            users.assign(temp_users.begin(), temp_users.begin() + batch_size);
        } else {
            // 如果需要的数量大于用户总数，允许重复采样
            std::uniform_int_distribution<> dis(0, exist_users.size() - 1);
            users.reserve(batch_size);
            for (int i = 0; i < batch_size; ++i) {
                users.push_back(exist_users[dis(gen)]);
            }
        }

        return users;
    }

    // 头尾分离的批量采样函数
    py::tuple batch_sample_head_tail(
        const std::vector<int>& exist_users,
        const std::vector<std::vector<int>>& train_items_dict,
        const std::vector<int>& head_items,
        const std::vector<int>& tail_items,
        int batch_size,
        int pos_samples_per_user = 1) {

        // 采样用户
        auto users = sample_users(exist_users, batch_size);

        std::vector<int> all_pos_items;
        std::vector<int> all_neg_head_items;
        std::vector<int> all_neg_tail_items;

        // 为每个用户采样正负样本
        for (int user : users) {
            if (user < train_items_dict.size() && !train_items_dict[user].empty()) {
                // 采样正样本
                auto pos_items = sample_pos_items_for_user(
                    train_items_dict[user], pos_samples_per_user);
                all_pos_items.insert(all_pos_items.end(), pos_items.begin(), pos_items.end());

                // 从头部采样负样本
                auto neg_head = sample_neg_items_from_set(
                    train_items_dict[user], head_items, 1);
                all_neg_head_items.insert(all_neg_head_items.end(), neg_head.begin(), neg_head.end());

                // 从尾部采样负样本
                auto neg_tail = sample_neg_items_from_set(
                    train_items_dict[user], tail_items, 1);
                all_neg_tail_items.insert(all_neg_tail_items.end(), neg_tail.begin(), neg_tail.end());
            }
        }

        return py::make_tuple(users, all_pos_items, all_neg_head_items, all_neg_tail_items);
    }
};

PYBIND11_MODULE(psample, m) {
    m.doc() = "Popularity-Smoothing BPR sampling extension for head-tail split";

    py::class_<PopularitySampler>(m, "PopularitySampler")
        .def(py::init<unsigned int>(), py::arg("seed") = 2025)
        .def("sample_neg_items_from_set", &PopularitySampler::sample_neg_items_from_set,
             "Sample negative items from a specific item set")
        .def("sample_pos_items_for_user", &PopularitySampler::sample_pos_items_for_user,
             "Fast positive sampling for single user")
        .def("sample_users", &PopularitySampler::sample_users,
             "Sample users for batch")
        .def("batch_sample_head_tail", &PopularitySampler::batch_sample_head_tail,
             "Batch sampling with head-tail split",
             py::arg("exist_users"), py::arg("train_items_dict"),
             py::arg("head_items"), py::arg("tail_items"),
             py::arg("batch_size"), py::arg("pos_samples_per_user") = 1);
}
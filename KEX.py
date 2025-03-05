import torch
import torch.nn as nn
import torch.optim as optim
from collections import defaultdict
import networkx as nx
import numpy as np
import sys
import os
import argparse
import random
import time
import numpy
import torch
import json
from dataset import Dataset
from tqdm import tqdm

start_time = time.time()

def sample_subgraph(adj_list, e_id, tail_id, k=2):
    """
    FB15k 是一个高密度知识图谱，节点数为 14,951，边数为 483,142
    子图的节点数为 13730，边数为 202581，这是一个非常大的子图
    解决方案：
    - 限制子图规模：在采样子图时，限制每个节点的最大邻居数（例如，只保留前 N 个邻居）
    - 按概率采样：对第二跳节点按一定比例采样，而不是保留所有邻居。
    """
    """基于实体ID进行k-hop子图采样"""
    subgraph = nx.DiGraph()
    visited = set()
    queue = [(e_id, 0)]

    # 预计算直接和间接连接到tail_id的节点集合
    one_hop_to_tail = set([n for n, _ in adj_list[tail_id]])  # 直接连接tail的节点
    # two_hop_to_tail = set()
    # for node in one_hop_to_tail:
    #     two_hop_to_tail.update([n for n, _ in adj_list[node]])  # 间接连接tail的节点
    one_hop_to_tail.add(tail_id)
    # two_hop_to_tail = two_hop_to_tail.union(one_hop_to_tail)
    # two_hop_to_tail 太多了，不保留
    
    while queue:
        node, depth = queue.pop(0)
        if node not in visited and depth <= k:
            visited.add(node)
            neighbor_scores = []
            for neighbor, rel in adj_list.get(node, []):
                degree = len(adj_list.get(neighbor, []))
                neighbor_scores.append((neighbor, rel, degree))

            neighbor_scores.sort(key=lambda x: x[2], reverse=False)
            if depth == 0:
                selected = neighbor_scores
            else:
                high_priority = [n for n in neighbor_scores if n[0] in one_hop_to_tail and n[2] < 50]
                selected = high_priority[:1]
            
            for neighbor, rel, _ in selected:
                subgraph.add_edge(node, neighbor, rel=rel)
                if depth < k:
                    queue.append((neighbor, depth + 1))
    return subgraph


def heuristic_sample_subgraph(adj_list, query_entity, tail_id, k=2, 
                             degree_penalty=0.3):
    """基于目标距离和度数惩罚的启发式采样算法"""
    subgraph = nx.DiGraph()
    visited = set()
    queue = [(query_entity, 0)]
    
    # 预计算直接和间接连接到tail_id的节点集合
    one_hop_to_tail = set([n for n, _ in adj_list[tail_id]])  # 直接连接tail的节点
    two_hop_to_tail = set()
    for node in one_hop_to_tail:
        two_hop_to_tail.update([n for n, _ in adj_list[node]])  # 间接连接tail的节点
    hop_to_tail = one_hop_to_tail.union(two_hop_to_tail)
    hop_to_tail.add(tail_id)

    while queue:
        node, depth = queue.pop(0)
        if node in visited or depth > k:
            continue
        visited.add(node)
        
        # 获取当前节点的邻居列表
        neighbors = adj_list.get(node, [])
        if not neighbors:
            continue
        
        # 计算邻居的优先级得分
        neighbor_scores = []
        for neighbor, rel in neighbors:
            # 2. 度数惩罚
            degree = len(adj_list.get(neighbor, []))
            neighbor_scores.append((neighbor, rel, degree))
        
        # 按degree升序
        neighbor_scores.sort(key=lambda x: x[2], reverse=False)
        
        # 分层采样控制
        if depth == 0:  # 第一跳
            selected = neighbor_scores
        else:  # 第二跳
            # 优先保留直接/间接连接到tail的节点
            high_priority = [n for n in neighbor_scores if n[0] in hop_to_tail]
            selected = high_priority #+ [low_priority[0]] # [:len(high_priority)]
        
        # 添加边并加入队列
        for neighbor, rel, _ in selected:
            subgraph.add_edge(node, neighbor, rel=rel)
            if depth < k-1:
                queue.append((neighbor, depth + 1))
    
    return subgraph


def fact_to_str(fact):
    h, r, t = fact
    if r.startswith('INVERSE_'):
        r = r[8:]
        return f"{t};{r};{h}"
    return f"{h};{r};{t}"


class KEX:
    def __init__(self, dataset, kge_model, k=2, alpha=0.2, beta=0.2, lr=0.1, threshold=0.1):
        self.dataset = dataset
        self.kge_model = kge_model
        self.k = k
        self.alpha = alpha
        self.beta = beta
        self.lr = lr
        self.threshold = threshold
        self._build_adjacency_list()

    def _build_adjacency_list(self):
        """构建包含反向关系的邻接表"""
        self.adj_list = defaultdict(list)
        for h, r, t in self.dataset.train_samples:
            self.adj_list[h].append((t, r))
            inv_r = r + self.dataset.num_direct_relations
            self.adj_list[t].append((h, inv_r))
    
    def message_passing(self, subgraph, edge_mask):
        """基于knowledge_transfer的消息传递"""
        updated_emb = {}
        for node in subgraph.nodes():
            neighbors = list(subgraph.successors(node))
            agg = torch.zeros_like(self.kge_model.entity_embeddings[node])
            
            for neighbor in neighbors:
                rel = subgraph.edges[node, neighbor]['rel']
                # 提取头实体和关系的嵌入
                h_emb = self.kge_model.entity_embeddings[node]
                r_emb = self.kge_model.relation_embeddings[rel]
                
                # 调用knowledge_transfer生成中间特征
                transfer_feat = self.kge_model.knowledge_transfer(h_emb.unsqueeze(0), r_emb.unsqueeze(0))
                mask = torch.sigmoid(edge_mask[(node, rel, neighbor)])
                # 左边是200维，右边是9728维，mask是1维
                # print(f"agg: {agg.shape}, mask: {mask.shape}, transfer_feat: {transfer_feat.shape}")
                agg += mask * transfer_feat.squeeze()
                
            
            # 平均聚合（无需正则化层）
            updated_emb[node] = agg / len(neighbors) if neighbors else agg
        return updated_emb

    def explain(self, sample_to_explain, epochs=50):
        """优化边掩码生成解释"""
        # 解析输入的三元组 (head_id, relation_id, tail_id)
        head_id, relation_id, tail_id = sample_to_explain
        
        # 采样子图 Gs（基于头实体 head_id）
        # subgraph = sample_subgraph(self.adj_list, head_id, self.k)
        subgraph = sample_subgraph(self.adj_list, head_id, tail_id, self.k)

        # 打印基本信息
        info = f"""Subgraph:")
- triple: {head_id} -> {relation_id} -> {tail_id}
- #node: {subgraph.number_of_nodes()}
- #edge: {subgraph.number_of_edges()}
- node: {list(subgraph.nodes())[:10]}
- edge: {[e for e in subgraph.edges(data=True) if e[0]!=head_id][:10]}"""
        print(info)
        
        # 初始化边掩码（仅针对子图 Gs）
        # edge_mask = {
        #     (u, r, v): nn.Parameter(torch.ones(1).cuda())
        #     for u, v, r in subgraph.edges(data='rel')  # 使用 edges 方法获取边和关系
        # }
        edge_mask = {
            (u, r, v): nn.Parameter(torch.rand(1).cuda())  # 初始化为随机值
            for u, v, r in subgraph.edges(data='rel')
        }
        optimizer = optim.Adam(edge_mask.values(), lr=self.lr)
        
        # 使用真实标签作为目标（而非模型预测结果）
        target_tail_id = tail_id
        prev_mask = None
        tolerance = 1e-4  # 变化容忍阈值    
        early_stop = False
        
        # 优化过程
        for epoch in tqdm(range(epochs)):
            optimizer.zero_grad()
            
            # 消息传递（使用 knowledge_transfer）
            t = time.time()
            updated_emb = self.message_passing(subgraph, edge_mask)
            # print(f"消息传递耗时: {time.time() - t:.2f} s")

            # 计算预测分数（基于真实标签）
            query_emb = updated_emb[head_id]
            target_emb = self.kge_model.entity_embeddings[target_tail_id]
            rel_emb = self.kge_model.relation_embeddings[relation_id]
            
            # 匹配真实标签的损失计算
            score = torch.sum(query_emb * rel_emb * target_emb)
            loss_pred = -torch.log(torch.sigmoid(score))
            
            # 掩码正则化
            mask_values =  torch.sigmoid(torch.stack(list(edge_mask.values())).squeeze())
            # print(mask_values)
            loss_d = -torch.mean(mask_values * torch.log(mask_values + 1e-9) + 
                                (1 - mask_values) * torch.log(1 - mask_values + 1e-9))
            loss_s = torch.mean(mask_values)
            total_loss = loss_pred + self.alpha * loss_d + self.beta * loss_s
            total_loss = loss_pred

            # print(f"Loss计算耗时: {time.time() - t:.2f} s")

            total_loss.backward()
            # for param in edge_mask.values():
            #     print(f"梯度值: {param.grad.item():.6f}")  # 应观察到不同梯度
            optimizer.step()
            # print(f"反向传播完成，耗时: {time.time() - t:.2f} s")

            # 投影到[0,1]区间，因为有sigmoid，不需要额外处理
            # with torch.no_grad():
            #     for param in edge_mask.values():
            #         param.data.clamp_(0, 1)

            current_mask = torch.stack(list(edge_mask.values())).detach()
            if prev_mask is not None:
                delta = torch.mean(torch.abs(current_mask - prev_mask))
                if delta < tolerance:
                    print("掩码值无显著变化，提前终止训练")
                    break
            prev_mask = current_mask

        # 提取重要边（阈值过滤）
        explanation = {
            fact_to_str([self.dataset.entity_id_2_name[u], 
            self.dataset.relation_id_2_name[r], 
            self.dataset.entity_id_2_name[v]]): m.item()
            for (u, r, v), m in edge_mask.items() 
        }
        # 按照重要性排序，取前10个
        explanation = dict(sorted(explanation.items(), key=lambda x: x[1], reverse=True)[:10])
        return {
            "prediction": fact,
            "sample": sample_to_explain,
            "explanation": explanation,
            "info": info,
            "time": time.time() - start_time
        }
    


import yaml
from dataset import ALL_DATASET_NAMES, Dataset
from link_prediction.models.complex import ComplEx
from link_prediction.models.conve import ConvE
from link_prediction.models.transe import TransE
from link_prediction.models.model import DIMENSION, INIT_SCALE, LEARNING_RATE, OPTIMIZER_NAME, DECAY_1, DECAY_2, \
    REGULARIZER_WEIGHT, EPOCHS, BATCH_SIZE, REGULARIZER_NAME, INPUT_DROPOUT, FEATURE_MAP_DROPOUT, HIDDEN_DROPOUT, \
    HIDDEN_LAYER_SIZE, LABEL_SMOOTHING, DECAY, MARGIN, NEGATIVE_SAMPLES_RATIO


MODEL_CHOICES = ['complex', 'conve', 'transe']
parser = argparse.ArgumentParser(description="Model-agnostic tool for explaining link predictions")
parser.add_argument('--model', choices=MODEL_CHOICES, required=True, help="Model to use: complex, conve, transe")
parser.add_argument('--dataset', choices=ALL_DATASET_NAMES, required=True, help="Dataset to use")
parser.add_argument('--optimizer', choices=['Adagrad', 'Adam', 'SGD'], default='Adagrad', help="Optimizer to use")
parser.add_argument('--batch_size', type=int, default=128, help="Batch size")
parser.add_argument('--max_epochs', type=int, default=200, help="Number of epochs")
parser.add_argument('--dimension', type=int, default=200, help="Factorization rank or embedding dimension")
parser.add_argument('--learning_rate', type=float, default=1e-1, help="Learning rate")
parser.add_argument('--reg', type=float, default=0, help="Regularization weight")
parser.add_argument('--init', type=float, default=1e-3, help="Initial scale for complex")
parser.add_argument('--decay_rate', type=float, default=0, help="Decay rate for Adagrad")
parser.add_argument('--decay1', type=float, default=0.9, help="Decay rate for the first moment estimate in Adam")
parser.add_argument('--decay2', type=float, default=0.999, help="Decay rate for second moment estimate in Adam")
parser.add_argument('--margin', type=int, default=5, help="Margin for pairwise ranking loss (TransE)")
parser.add_argument('--negative_samples_ratio', type=int, default=3, help="Negative samples ratio (TransE)")
parser.add_argument('--input_dropout', type=float, default=0.3, help="Input layer dropout (ConvE)")
parser.add_argument('--hidden_dropout', type=float, default=0.4, help="Hidden layer dropout (ConvE)")
parser.add_argument('--feature_map_dropout', type=float, default=0.5, help="Feature map dropout (ConvE)")
parser.add_argument('--hidden_size', type=int, default=9728, help="Hidden layer size (ConvE)")
parser.add_argument('--label_smoothing', type=float, default=0.1, help="Label smoothing (ConvE)")
parser.add_argument('--coverage', type=int, default=10, help="Number of random entities to extract and convert")
parser.add_argument('--baseline', type=str, default=None, help="Baseline engine to use")
parser.add_argument('--entities_to_convert', type=str, help="Path of the file with the entities to convert (baselines)")
parser.add_argument('--relevance_threshold', type=float, default=None, help="Relevance acceptance threshold")
parser.add_argument('--relation', type=str, help="Relation to explain")
parser.add_argument('--perspective', type=str, default="head", choices=["head", "tail", "double"], help="The perspective to explain")
parser.add_argument('--regularizer_weight', type=float, default=0.0, help="Regularizer weight")

MODEL_CHOICES = ['complex', 'conve', 'transe']

def read_yaml(file_path):
    """
    Read a YAML file and parse it into a dictionary.
    
    :param file_path: str, the path to the YAML file
    :return: dict, the parsed YAML content as a dictionary
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    for k, v in config.items():
        if 'reg' in v:
            v['reg'] = float(v['reg'])
    return config

args = parser.parse_args()
config = read_yaml("config.yaml")
for k, v in config[f'{args.model}_{args.dataset}'].items():
    setattr(args, k, v)  # Use setattr to add/modify attributes in args

# Set random seed for reproducibility
seed = 42
numpy.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)
torch.cuda.set_rng_state(torch.cuda.get_rng_state())
torch.backends.cudnn.deterministic = True

# Load dataset
print(f"Loading dataset {args.dataset}...")
dataset = Dataset(name=args.dataset, separator="\t", load=True)

if args.model == 'complex':
    hyperparameters = {DIMENSION: args.dimension, INIT_SCALE: args.init, LEARNING_RATE: args.learning_rate,
                       OPTIMIZER_NAME: args.optimizer, DECAY_1: args.decay1, DECAY_2: args.decay2,
                       REGULARIZER_WEIGHT: args.reg, EPOCHS: args.max_epochs, BATCH_SIZE: args.batch_size,
                       REGULARIZER_NAME: "N3"}
    model = ComplEx(dataset=dataset, hyperparameters=hyperparameters, init_random=True)

elif args.model == 'conve':
    hyperparameters = {DIMENSION: args.dimension, INPUT_DROPOUT: args.input_dropout, FEATURE_MAP_DROPOUT: args.feature_map_dropout,
                       HIDDEN_DROPOUT: args.hidden_dropout, HIDDEN_LAYER_SIZE: args.hidden_size, BATCH_SIZE: args.batch_size,
                       LEARNING_RATE: args.learning_rate, DECAY: args.decay1, LABEL_SMOOTHING: args.label_smoothing, EPOCHS: args.max_epochs}
    model = ConvE(dataset=dataset, hyperparameters=hyperparameters, init_random=True)

elif args.model == 'transe':
    hyperparameters = {DIMENSION: args.dimension, MARGIN: args.margin, NEGATIVE_SAMPLES_RATIO: args.negative_samples_ratio,
                       REGULARIZER_WEIGHT: args.reg, BATCH_SIZE: args.batch_size, LEARNING_RATE: args.learning_rate, EPOCHS: args.max_epochs}
    model = TransE(dataset=dataset, hyperparameters=hyperparameters, init_random=True)

model.to('cuda')
model.load_state_dict(torch.load(args.model_path))
model.eval()

# 假设模型已经训练完成
kex = KEX(dataset, model, k=2)

class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for np types """

    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32,
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        return json.JSONEncoder.default(self, obj)


# Read facts to explain
print("Reading facts to explain...")
with open(args.facts_to_explain_path, "r") as facts_file:
    testing_facts = [x.strip().split("\t") for x in facts_file.readlines()]


print("Explaining facts...")
total_count = len(testing_facts)
rets = []

dataset_name = args.dataset.lower().replace('3-10', '').replace('-', '')
KEX1_filename = os.path.join('results', 'necessary', 'kex1', dataset_name, args.model.lower(), 'output.txt')
KEX_filename = os.path.join('results', 'necessary', 'kex', dataset_name, args.model.lower(), 'output.txt')
# 创建文件夹
os.makedirs(os.path.dirname(KEX1_filename), exist_ok=True)
os.makedirs(os.path.dirname(KEX_filename), exist_ok=True)
# 以append模式打开文件，没有则创建，先清空文件内容
open(KEX1_filename, 'w').close()
open(KEX_filename, 'w').close()

for i, fact in enumerate(testing_facts[:total_count]):
    head, relation, tail = fact
    print(f"Explaining fact {i + 1}/{total_count}: <{head}, {relation}, {tail}>")
    head_id, relation_id, tail_id = dataset.get_id_for_entity_name(head), dataset.get_id_for_relation_name(relation), dataset.get_id_for_entity_name(tail)
    sample_to_explain = (head_id, relation_id, tail_id)

    # 解释实体0对关系1的预测
    ret = kex.explain(sample_to_explain)
    explanation = ret["explanation"]
    print("解释子图:", explanation)
    rets.append(ret)

    with open(f'out/KEX/{args.model}_{args.dataset}.json', 'w') as f:
        json.dump(rets, f, cls=NumpyEncoder, indent=4)

    lis = list(explanation.items())
    with open(KEX1_filename, 'a') as f:
        f.write(';'.join(fact) + '\n')
        f.write(f'{lis[0][0]}:{lis[0][1]}\n\n')
    
    kex_str = [lis[0][0]]
    value = lis[0][1]
    for k, v in lis[1:4]:
        if v > 0:
            value += v
            kex_str.append(k)
    with open(KEX_filename, 'a') as f:
        f.write(';'.join(fact) + '\n')
        f.write(';'.join(kex_str) + f':{value}\n\n')

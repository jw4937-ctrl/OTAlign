import torch
import torch.nn.functional as F
import ot
import numpy as np

def compute_cost_mat(X_1, X_2, rescale_cost=False, cost_distance='l2'):
    """
    计算两组细胞特征之间的代价矩阵
    """
    if cost_distance == 'l2':
        # 使用 torch.cdist 计算欧几里得距离的平方，效率更高
        cost_mat = torch.cdist(X_1, X_2, p=2) ** 2
    elif cost_distance == 'dot':
        # 余弦相似度或点积，取负号转为代价
        cost_mat = - torch.matmul(X_1, X_2.transpose(0, 1))
    else:
        raise ValueError(f"Unsupported cost_distance: {cost_distance}")

    if rescale_cost:
        # 归一化防止梯度爆炸，1e-8 防止除以 0
        cost_mat = cost_mat / (cost_mat.max() + 1e-8)
    return cost_mat


def compute_ot(X_1, X_2, H_1, H_2, sinkhorn_entropy, 
               opt_method='sinkhorn_stabilized', rescale_cost=False,
               sinkhorn_max_it=500, cost_distance='l2', unbalanced=False,
               nce_coef=0):
    """
    计算最优传输距离及 NCE 损失
    """
    # 自动获取输入所在的设备 (CPU/GPU)
    device = X_1.device
    
    # 1. 计算 Cost Matrix (维持在 Tensor 形式以便保留梯度)
    cost_mat = compute_cost_mat(X_1, X_2, 
                                rescale_cost=rescale_cost, 
                                cost_distance=cost_distance)

    # 2. 调用 POT 库 (POT 需要 numpy 数组)
    cost_mat_detach = cost_mat.detach().cpu().numpy()
    
    if unbalanced:
        ot_mat = ot.unbalanced.sinkhorn_unbalanced(
            a=H_1, b=H_2, M=cost_mat_detach,
            numItermax=sinkhorn_max_it,
            reg=sinkhorn_entropy, reg_m=1.0, method=opt_method)
    else:
        if opt_method == 'emd':
            # EMD 不支持熵正则，通常用于精确解
            ot_mat = ot.emd(a=H_1, b=H_2, M=cost_mat_detach)
        else:
            ot_mat = ot.sinkhorn(a=H_1, b=H_2, M=cost_mat_detach,
                                numItermax=sinkhorn_max_it,
                                reg=sinkhorn_entropy, method=opt_method)

    # 3. 将传输矩阵转回 Tensor，并计算 OT 距离
    # 注意：ot_mat 本身不参与求导（requires_grad=False），求导是通过 cost_mat 实现的
    ot_mat_tensor = torch.from_numpy(ot_mat).to(device).float()
    ot_dist = torch.sum(ot_mat_tensor * cost_mat)

    # 4. NCE 损失计算
    nce_loss = torch.tensor(0.0).to(device)
    if nce_coef > 0:
        all_nce_scores = []
        
        # 正样本分数：-ot_dist (距离越小，分数越高)
        all_nce_scores.append(-ot_dist)
        
        # 负样本 1：随机打乱传输矩阵 (Shuffle)
        for _ in range(3):
            idx = np.random.permutation(ot_mat.shape[0])
            shuffled_mat = torch.from_numpy(ot_mat[idx]).to(device).float()
            all_nce_scores.append(-torch.sum(shuffled_mat * cost_mat))
            
        # 负样本 2：完全随机的传输矩阵 (保持边际分布一致)
        # 这里简化了逻辑，直接使用随机扰动
        for _ in range(2):
            random_mat = torch.rand_like(ot_mat_tensor).to(device)
            # 简单归一化以模拟传输矩阵
            random_mat = random_mat / random_mat.sum()
            all_nce_scores.append(-torch.sum(random_mat * cost_mat))

        # 核心修改：使用负的 log_softmax 得到正的 Loss
        # log_probs 每一个元素都是 <= 0 的
        log_probs = F.log_softmax(torch.stack(all_nce_scores), dim=0)
        
        # 我们希望正样本（索引为 0）的 log 概率最大（即最接近 0）
        # 取负号后，nce_loss 变为正值，范围通常在 [0, ln(N)]
        nce_loss = -log_probs[0]

    return ot_dist, nce_loss, ot_mat_tensor, cost_mat

def compute_ot_light(X_1, X_2, H_1, H_2, sinkhorn_entropy, 
                     rescale_cost=True, sinkhorn_max_it=500):
    """
    用于指纹生成与 W_out 对齐训练。
    去掉了 NCE 计算，只保留梯度链。
    """
    device = X_1.device
    
    # 1. 计算 Cost Matrix (保留梯度链的关键)
    cost_mat = compute_cost_mat(X_1, X_2, rescale_cost=rescale_cost)

    # 2. POT 计算 (切换到 CPU/Numpy)
    cost_mat_detach = cost_mat.detach().cpu().numpy()
    
    # 这里默认使用 sinkhorn，因为对齐阶段需要平滑的距离
    ot_mat = ot.sinkhorn(a=H_1, b=H_2, M=cost_mat_detach,
                        numItermax=sinkhorn_max_it,
                        reg=sinkhorn_entropy)

    # 3. 梯度挂载：将 ot_mat 视为权重，通过 cost_mat 将梯度传回 X_1 和 X_2
    ot_mat_tensor = torch.from_numpy(ot_mat).to(device).float()
    ot_dist = torch.sum(ot_mat_tensor * cost_mat)

    return ot_dist
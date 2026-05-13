import torch
import torch.nn as nn
import numpy as np

try:
    from .ot_layers import compute_ot, compute_ot_light
except ImportError:
    from ot_layers import compute_ot, compute_ot_light

class CellOTAligner(nn.Module):
    def __init__(
        self,
        input_dim,
        n_pc=None,
        pc_size=64,
        init_method='data',
        anchor_regions=None,
        hidden_dim=128,
        out_dim=64,
        sinkhorn_entropy=0.1,
        opt_method='sinkhorn_stabilized',
        rescale_cost=True,
        sinkhorn_max_it=200,
        cost_distance='l2',
        unbalanced=False,
        nce_coef=0.0,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.init_method = init_method
        self.sinkhorn_entropy = sinkhorn_entropy
        self.opt_method = opt_method
        self.rescale_cost = rescale_cost
        self.sinkhorn_max_it = sinkhorn_max_it
        self.cost_distance = cost_distance
        self.unbalanced = unbalanced
        self.nce_coef = nce_coef

        self.pc_list = nn.ParameterList([])
        self.h_list = []  # 存储每个原型内部点权重的均匀分布

        if init_method == 'xavier':
            if n_pc is None or n_pc <= 0:
                raise ValueError("init_method='xavier' requires n_pc > 0")
            for _ in range(n_pc):
                pc_x = nn.Parameter(torch.empty([pc_size, input_dim]))
                nn.init.xavier_normal_(pc_x)
                self.pc_list.append(pc_x)
                self.h_list.append(np.ones([pc_size]) / pc_size)
        elif init_method == 'data':
            # anchor_regions 是一个 List，里面装了几个你精心挑选的真实脑区的点云 Tensor
            # Tensor shape: [细胞数量, input_dim]
            if anchor_regions is None or len(anchor_regions) == 0:
                raise ValueError("init_method='data' requires non-empty anchor_regions")
            for region_tensor in anchor_regions:
                if region_tensor.dim() != 2:
                    raise ValueError("Each anchor region must be 2D [n_cells, input_dim]")
                if region_tensor.size(1) != input_dim:
                    raise ValueError("Anchor feature dim does not match input_dim")
                # 将真实脑区的特征包装成可学习的参数！
                pc_x = nn.Parameter(region_tensor.clone().detach(), requires_grad=True)
                self.pc_list.append(pc_x)

                # 权重的均匀分布
                n_cells = region_tensor.size(0)
                self.h_list.append(np.ones([n_cells]) / n_cells)
        else:
            raise ValueError(f'Unknown init_method: {init_method}')

        self.n_pc = len(self.pc_list)
        if self.n_pc == 0:
            raise ValueError('No prototypes were initialized')

        # 2. 距离投影层
        self.W_dist_h = nn.Linear(self.n_pc, hidden_dim)
        self.W_out = nn.Linear(hidden_dim, out_dim)  # 输出对齐用的特征指纹

    def _parse_inputs(self, cell_x, scope):
        # 兼容两种调用方式:
        # 1) model(cell_x, scope)
        # 2) model((cell_x, scope)) 或 model({"cell_x": ..., "scope": ...})
        if scope is not None:
            return cell_x, scope
        if isinstance(cell_x, (tuple, list)) and len(cell_x) == 2:
            return cell_x[0], cell_x[1]
        if isinstance(cell_x, dict) and 'cell_x' in cell_x and 'scope' in cell_x:
            return cell_x['cell_x'], cell_x['scope']
        raise ValueError('Expected (cell_x, scope) or a packed input containing both.')

    def forward(
        self,
        cell_x,
        scope=None,
        abundance_weights=None,
        phase='prototype',
        return_details=False,
    ):
        """
        cell_x: [Total_Cells, Dim] -> CAME 提供的嵌入
        scope: [(start, length), ...] -> 脑区的索引范围
        abundance_weights: [Total_Cells] -> 可选的细胞权重，用于加权 OT 计算
        phase: 'prototype' (第一阶段：算 NCE) 或 'alignment' (第二阶段：练指纹)
        """
        cell_x, scope = self._parse_inputs(cell_x, scope)
        region_fingerprints = []
        nce_regs = []
        ot_region_means = []

        for idx, (st, le) in enumerate(scope):
            region_x = cell_x.narrow(0, st, le)
            if le <= 0:
                continue
            if abundance_weights is not None:
                # 使用外部传入的真实细胞丰度
                region_h = abundance_weights[idx]
            else:
                # 兜底方案：如果没有传入，退化为均匀分布
                region_h = np.ones([le]) / le

     
            cur_dist_list = []
            for i in range(self.n_pc):
                pc_x = self.pc_list[i]
                pc_h = self.h_list[i]

                if phase == 'prototype':
                    # 第一阶段：调用核心 OT 函数，计算距离和 NCE
                    ot_dist, nce_reg, _, _ = compute_ot(
                        X_1=pc_x, X_2=region_x, H_1=pc_h, H_2=region_h,
                        sinkhorn_entropy=self.sinkhorn_entropy,
                        opt_method=self.opt_method,
                        rescale_cost=self.rescale_cost,
                        sinkhorn_max_it=self.sinkhorn_max_it,
                        cost_distance=self.cost_distance,
                        unbalanced=self.unbalanced,
                        nce_coef=self.nce_coef,
                    )
                    if self.nce_coef > 0 and torch.is_tensor(nce_reg):
                        nce_regs.append(nce_reg)
                        
                elif phase == 'alignment':
                    # 第二阶段：调用轻量版 OT，只保留梯度，不计算/干扰 NCE
                    # （注：请确保你在代码中已定义我们之前讨论过的 compute_ot_light）
                    ot_dist = compute_ot_light(
                        X_1=pc_x, X_2=region_x, H_1=pc_h, H_2=region_h,
                        sinkhorn_entropy=self.sinkhorn_entropy,
                        rescale_cost=self.rescale_cost,
                        sinkhorn_max_it=self.sinkhorn_max_it
                    )
                else:
                    raise ValueError(f"未知的训练阶段 phase: {phase}")
            
                cur_dist_list.append(ot_dist)
                

            region_distances = torch.stack(cur_dist_list)
            region_fingerprints.append(region_distances)
            ot_region_means.append(region_distances.mean())

        if len(region_fingerprints) == 0:
            raise ValueError('No valid regions found in scope.')

        # 堆叠后得到 [Batch_Regions, N_PC] 的指纹矩阵
        fingerprints = -1.0 * torch.stack(region_fingerprints)
        prob_fingerprints = torch.softmax(fingerprints / self.sinkhorn_entropy, dim=1)

        # 经过简单映射得到最终的指纹表征
        output = torch.relu(self.W_dist_h(fingerprints))
        if len(nce_regs) > 0:
            nce_loss = torch.mean(torch.stack(nce_regs))
        else:
            nce_loss = torch.zeros((), device=cell_x.device)

        ot_loss = torch.mean(torch.stack(ot_region_means))
        projected = self.W_out(output)
        if return_details:
            return {
                'projected': projected,
                'prob_fingerprints': prob_fingerprints,
                'nce_loss': nce_loss,
                'ot_loss': ot_loss,
                'fingerprints': fingerprints,
            }
        return projected, prob_fingerprints, nce_loss

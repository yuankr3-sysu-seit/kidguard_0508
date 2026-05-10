"""
stgcn.py — ST-GCN 模型定义
============================
标准 ST-GCN (AAAI 2018) 实现，COCO-17 骨骼点格式。
输入:  [B, C, T, V, M]   C=3(x,y,conf), T=时间, V=17关节点, M=人数
输出:  [B, num_classes]
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# COCO-17 图拓扑定义
# ─────────────────────────────────────────────

COCO_17_EDGES = [
    # 头面部
    (0, 1),   # nose → left_eye
    (0, 2),   # nose → right_eye
    (1, 3),   # left_eye → left_ear
    (2, 4),   # right_eye → right_ear
    # 肩
    (5, 6),   # left_shoulder → right_shoulder
    # 左臂
    (5, 7),   # left_shoulder → left_elbow
    (7, 9),   # left_elbow → left_wrist
    # 右臂
    (6, 8),   # right_shoulder → right_elbow
    (8, 10),  # right_elbow → right_wrist
    # 躯干
    (5, 11),  # left_shoulder → left_hip
    (6, 12),  # right_shoulder → right_hip
    (11, 12), # left_hip → right_hip
    # 左腿
    (11, 13), # left_hip → left_knee
    (13, 15), # left_knee → left_ankle
    # 右腿
    (12, 14), # right_hip → right_knee
    (14, 16), # right_knee → right_ankle
]


def get_adjacency_matrix(num_nodes: int = 17,
                         edges: list = None,
                 self_loop: bool = True) -> torch.Tensor:
    """
    构建归一化邻接矩阵 A_hat = D^{-1/2} * (A + I) * D^{-1/2}

    Returns:
        [V, V] 归一化邻接矩阵
    """
    if edges is None:
        edges = COCO_17_EDGES

    A = torch.zeros(num_nodes, num_nodes)
    for i, j in edges:
        A[i, j] = 1
        A[j, i] = 1
    if self_loop:
        A += torch.eye(num_nodes)

    # 对称归一化
    D = A.sum(dim=1)
    D_inv_sqrt = torch.pow(D, -0.5)
    D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0
    A_hat = D_inv_sqrt[:, None] * A * D_inv_sqrt[None, :]

    return A_hat


# ─────────────────────────────────────────────
# 图卷积层
# ─────────────────────────────────────────────


class GraphConv(nn.Module):
    """单层图卷积: A_hat @ X @ W"""

    def __init__(self, in_channels: int, out_channels: int,
                 adjacency: torch.Tensor):
        super().__init__()
        self.register_buffer("A", adjacency)  # [V, V]
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, T, V, M]
        returns: [B, C', T, V, M]
        """
        B, C, T, V, M = x.shape
        # [B, C, T, V, M] -> [B, M, C, T, V]
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = x.view(B * M, C, T, V)

        # 图卷积: (V, V) @ (B*M, C, T, V) -> (B*M, C, T, V)
        x = torch.einsum("bctv,uv->bctu", x, self.A)

        # 1x1 卷积改变通道数
        x = self.conv(x)  # [B*M, C', T, V]

        _, C_out, T, V = x.shape
        x = x.view(B, M, C_out, T, V)
        x = x.permute(0, 2, 3, 4, 1).contiguous()  # [B, C', T, V, M]
        return x


# ─────────────────────────────────────────────
# ST-GCN 块
# ─────────────────────────────────────────────


class STGCNBlock(nn.Module):
    """
    一个 ST-GCN 块 = GCN → BN → ReLU → TCN(Conv2d) → BN → ReLU → Dropout

    包含残差连接（当通道数或时空维度变化时用 1x1 卷积投影）。
    """

    def __init__(self, in_channels: int, out_channels: int,
                 adjacency: torch.Tensor,
                 stride: int = 1,
                 dropout: float = 0.0):
        super().__init__()

        # 图卷积
        self.gcn = GraphConv(in_channels, out_channels, adjacency)
        self.gcn_bn = nn.BatchNorm2d(out_channels)

        # 时序卷积（在 T 维度上做 Conv2d，视 V 为空间维）
        self.tcn = nn.Conv2d(out_channels, out_channels, kernel_size=(9, 1),
                             stride=(stride, 1), padding=(4, 0))
        self.tcn_bn = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 残差连接
        self.residual = nn.Identity()
        self.res_bn = nn.Identity()
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Conv2d(in_channels, out_channels,
                                      kernel_size=1, stride=(stride, 1))
            self.res_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, T, V, M]
        """
        B, C, T, V, M = x.shape

        # --- GCN（空间维度） ---
        out = self.gcn(x)  # [B, C', T, V, M]
        out = out.permute(0, 4, 1, 2, 3).contiguous()  # [B, M, C', T, V]
        out = out.view(B * M, -1, T, V)
        out = self.gcn_bn(out)
        out = self.relu(out)
        _, C_out, T, V = out.shape
        out = out.view(B, M, C_out, T, V).permute(0, 2, 3, 4, 1).contiguous()  # [B, C', T, V, M]

        # --- TCN（时间维度） ---
        out = out.permute(0, 4, 1, 2, 3).contiguous()   # [B, M, C', T, V]
        out = out.view(B * M, C_out, T, V)
        out = self.tcn(out)                              # [B*M, C', T_out, V], T_out = T/stride
        out = self.tcn_bn(out)
        out = self.relu(out)
        _, _, T_out, _ = out.shape
        out = out.view(B, M, C_out, T_out, V).permute(0, 2, 3, 4, 1).contiguous()  # [B, C', T_out, V, M]

        # --- 残差连接（在 GCN+TCN 之后） ---
        res = x.permute(0, 4, 1, 2, 3).contiguous()      # [B, M, C, T, V]
        res = res.view(B * M, C, T, V)
        res = self.residual(res)                          # [B*M, C', T_out, V]（含 stride 下采样）
        res = self.res_bn(res)
        res = res.view(B, M, C_out, T_out, V).permute(0, 2, 3, 4, 1).contiguous()

        out = out + res
        out = self.drop(out)

        return out


# ─────────────────────────────────────────────
# 完整 ST-GCN
# ─────────────────────────────────────────────


class STGCN(nn.Module):
    """
    完整 ST-GCN 分类模型。

    输入:  [B, C, T, V, M]   (由 collate_keypoints 产生)
    输出:  [B, num_classes]
    """

    def __init__(self,
                 in_channels: int = 3,
                 num_nodes: int = 17,
                 num_classes: int = 5,
                 hidden_channels: list = None,
                 dropout: float = 0.1,
                 adjacency: Optional[torch.Tensor] = None):
        super().__init__()

        if hidden_channels is None:
            hidden_channels = [64, 128, 256]
        if adjacency is None:
            adjacency = get_adjacency_matrix(num_nodes)

        # 输入 BN
        self.input_bn = nn.BatchNorm2d(in_channels)

        # ST-GCN 块（4 层，下采样在中间层）
        block_cfg = [
            (in_channels, hidden_channels[0], 1),     # 保持尺寸
            (hidden_channels[0], hidden_channels[0], 1),
            (hidden_channels[0], hidden_channels[1], 2),  # 时间维下采样
            (hidden_channels[1], hidden_channels[2], 2),
        ]

        self.blocks = nn.ModuleList()
        for ic, oc, s in block_cfg:
            self.blocks.append(STGCNBlock(ic, oc, adjacency, stride=s, dropout=dropout))

        # 全局池化 + 分类头
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(hidden_channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, T, V, M]
        """
        B, C, T, V, M = x.shape

        # 输入 BN（在 C 维上 BN，需合并 B,M 到 batch）
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = x.view(B * M, C, T, V)
        x = self.input_bn(x)
        x = x.view(B, M, C, T, V).permute(0, 2, 3, 4, 1).contiguous()

        # ST-GCN 块
        for block in self.blocks:
            x = block(x)

        # 全局池化 + 分类
        B, C, T, V, M = x.shape
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = x.view(B * M, C, T, V)
        x = self.gap(x)  # [B*M, C, 1, 1]
        x = x.view(B, M, -1).mean(dim=1)  # 在 M 维度上平均
        x = self.fc(x)   # [B, num_classes]

        return x

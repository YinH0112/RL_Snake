"""
DQN Agent — 深度Q网络智能体
=============================
包含核心组件：
  - ReplayBuffer   : 经验回放池（Uniform Sampling + 优先级采样）
  - QNetwork       : Q值估计网络（多层MLP + LayerNorm）
  - DQNAgent       : 整合训练、探索、更新逻辑的智能体

技术亮点：
  - Double DQN     : 降低Q值高估
  - Dueling DQN    : 分离状态价值和优势函数
  - Huber Loss     : 对异常值更鲁棒（SmoothL1）
  - Gradient Clip  : 防止梯度爆炸
  - 优先经验回放   : PER（Prioritized Experience Replay）可选
"""

from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque, namedtuple
from typing import Optional
from dataclasses import dataclass, field


# ── 工具 ──────────────────────────────────────────────────────────────────────

Transition = namedtuple("Transition",
                        ("state", "action", "reward", "next_state", "done"))


# ── 优先经验回放 ──────────────────────────────────────────────────────────────

@dataclass
class SumTree:
    """用于高效优先级采样的 SumTree。

    布局（n = capacity）:
      索引 0              : 根节点（总优先级）
      索引 1 ~ n-1        : 内部节点
      索引 n ~ 2n-1       : 叶子节点（每个叶子存一条经验的优先级）
    """

    capacity: int
    tree: np.ndarray = field(init=False)
    data: list = field(default_factory=list, init=False)
    size: int = 0
    pos: int = 0

    def __post_init__(self):
        self.tree = np.zeros(2 * self.capacity, dtype=np.float32)

    def add(self, priority: float, data):
        """添加新数据（若已满则覆盖最旧的数据）。"""
        idx = self.pos + self.capacity  # 叶子索引
        if len(self.data) < self.capacity:
            self.data.append(data)
        else:
            self.data[self.pos] = data
        self._update_tree(idx, priority)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _update_tree(self, leaf_idx: int, priority: float):
        """从叶子向上更新所有祖先节点的和。"""
        delta = priority - self.tree[leaf_idx]
        self.tree[leaf_idx] = priority
        parent = leaf_idx // 2
        while parent >= 0:
            self.tree[parent] += delta
            if parent == 0:
                break
            parent //= 2

    def get(self, value: float) -> tuple[int, float, any]:
        """根据累计概率 value ∈ [0, total) 采样，返回 (data_idx, priority, data)。"""
        idx = 1
        while idx < self.capacity:
            left = 2 * idx
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity
        data_idx = min(data_idx, self.size - 1)  # clamp to valid range
        return data_idx, self.tree[idx], self.data[data_idx]

    @property
    def total(self) -> float:
        return float(self.tree[0])


class PrioritizedReplayBuffer:
    """带优先级的经验回放池（PER）。"""

    def __init__(
        self,
        capacity: int = 100_000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100_000,
        eps: float = 1e-6,
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.eps = eps
        self.frame = 0

        self.tree = SumTree(capacity)
        self.max_priority = 1.0  # 初始最大优先级

    def __len__(self) -> int:
        return self.tree.size

    def push(self, transition: Transition, td_error: Optional[float] = None):
        """推入一条经验。若无td_error则使用最大优先级。"""
        if td_error is None:
            priority = self.max_priority ** self.alpha
        else:
            priority = (abs(td_error) + self.eps) ** self.alpha
        self.max_priority = max(self.max_priority, priority)
        self.tree.add(priority, transition)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        """
        采样一个batch。

        Returns
        -------
        batch      : list[Transition]
        weights    : np.ndarray — IS权重
        indices    : np.ndarray — tree索引（用于更新优先级）
        """
        segment = self.tree.total / batch_size
        indices = np.empty(batch_size, dtype=np.int32)
        weights = np.empty(batch_size, dtype=np.float32)

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            # 钳制到 [0, total) 防止浮点精度导致的越界
            value = np.clip(np.random.uniform(low, high), 0.0, self.tree.total - 1e-7)
            idx, _, data = self.tree.get(value)
            indices[i] = idx
            # data_idx → leaf_idx 转换，取优先级用于计算IS权重
            leaf_priority = self.tree.tree[idx + self.capacity]
            weights[i] = (self.tree.total / self.tree.size) / (leaf_priority + self.eps)

        # 重要性采样权重 + β anneal
        beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * self.frame / self.beta_frames)
        weights = np.power(weights, -beta)
        weights /= weights.max()  # 归一化

        batch = [self.tree.data[i] for i in indices]
        return batch, weights, indices

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """用TD误差更新优先级。"""
        for idx, td in zip(indices, td_errors):
            p = (abs(td) + self.eps) ** self.alpha
            self.max_priority = max(self.max_priority, p)
            self.tree._update_tree(idx + self.capacity, p)


class ReplayBuffer:
    """标准Uniform ReplayBuffer（作为PER的轻量替代）。"""

    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def push(self, transition: Transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> tuple[list, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)
        weights = np.ones(batch_size, dtype=np.float32)
        indices = np.zeros(batch_size, dtype=np.int32)  # 未使用，占位
        return batch, weights, indices

    def update_priorities(self, indices, td_errors):
        pass  # Uniform buffer 无需更新


# ── Q 网络 ────────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    Dueling Double DQN 网络结构。

    架构: 输入(11) → Linear(256) → ReLU → LayerNorm
         → Linear(128) → ReLU → LayerNorm
         → [Value Stream(64→1)] + [Advantage Stream(64→3)]
         → Q(s,a) = V(s) + (A(s,a) - mean(A(s)))
    """

    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )
        self.fc_value = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )
        self.fc_advantage = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, action_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.shared(x)
        value = self.fc_value(feat)                       # (B, 1)
        advantage = self.fc_advantage(feat)               # (B, A)
        q = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q


# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    """
    贪吃蛇 DQN Agent。

    Parameters
    ----------
    state_dim    : 状态维度
    action_dim   : 动作数量
    lr           : 学习率
    gamma        : 折扣因子
    buffer_size  : 经验池容量
    batch_size   : 训练批次大小
    device       : torch.device
    use_per      : 是否使用优先经验回放
    double_dqn   : 是否使用 Double DQN
    target_update_freq : 目标网络更新间隔（步数）
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 5e-4,
        gamma: float = 0.99,
        buffer_size: int = 100_000,
        batch_size: int = 128,
        device: str | torch.device = "cpu",
        use_per: bool = True,
        double_dqn: bool = True,
        target_update_freq: int = 500,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.double_dqn = double_dqn
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)

        # 在线网络 & 目标网络
        self.online_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr, amsgrad=True)

        # 经验池
        if use_per:
            self.buffer = PrioritizedReplayBuffer(capacity=buffer_size)
        else:
            self.buffer = ReplayBuffer(capacity=buffer_size)
        self.use_per = use_per

        # 探索参数
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995  # 每步衰减
        self.steps_done = 0

        # 损失历史
        self.loss_history: list[float] = []

    # ── 动作选择 ──────────────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """ε-greedy 策略选择动作。"""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(s)
            return int(q_values.argmax(dim=1).item())

    def decay_epsilon(self):
        """衰减 ε（训练步后调用）。"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.steps_done += 1

    # ── 训练 ──────────────────────────────────────────────────────────────────

    def train_step(self) -> float | None:
        """执行一次训练步骤，返回损失值。"""
        if len(self.buffer) < self.batch_size:
            return None

        # 采样
        batch, weights, indices = self.buffer.sample(self.batch_size)
        states = torch.FloatTensor(
            np.array([t.state for t in batch])
        ).to(self.device)
        actions = torch.LongTensor(
            [t.action for t in batch]
        ).to(self.device)
        rewards = torch.FloatTensor(
            [t.reward for t in batch]
        ).to(self.device)
        next_states = torch.FloatTensor(
            np.array([t.next_state for t in batch])
        ).to(self.device)
        dones = torch.BoolTensor(
            [t.done for t in batch]
        ).to(self.device)
        weights_t = torch.FloatTensor(weights).to(self.device)

        # ── 当前Q值 ──
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ── 目标Q值 ──
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: 用online选动作，用target估计Q值
                next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_states).max(dim=1)[0]
            target_q = rewards + (1 - dones.float()) * self.gamma * next_q

        # ── Huber 损失 + 重要性采样权重 ──
        td_errors = current_q - target_q
        loss = (weights_t * F.smooth_l1_loss(current_q, target_q, reduction="none")).mean()

        # ── 梯度更新 ──
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ── 更新目标网络 ──
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        # ── PER 优先级更新 ──
        if self.use_per:
            self.buffer.update_priorities(indices, td_errors.detach().cpu().numpy())

        loss_val = float(loss.item())
        self.loss_history.append(loss_val)
        return loss_val

    # ── 保存 / 加载 ───────────────────────────────────────────────────────────

    def save(self, path: str):
        import time as _time
        obj = {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps_done": self.steps_done,
            "loss_history": self.loss_history,
        }
        for _retry in range(3):
            try:
                torch.save(obj, path)
                break
            except RuntimeError:
                if _retry < 2:
                    _time.sleep(0.3)
                else:
                    raise
        print(f"[Agent] 模型已保存 → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt.get("epsilon", 0.01)
        self.steps_done = ckpt.get("steps_done", 0)
        self.loss_history = ckpt.get("loss_history", [])
        print(f"[Agent] 模型已加载 ← {path}")
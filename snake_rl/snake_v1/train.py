"""
训练脚本 - 改进版
"""
from __future__ import annotations
import argparse, os, sys, random, time
from datetime import datetime
from collections import deque
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
from snake_env import SnakeEnv
from dqn_agent import DQNAgent, Transition

DEFAULTS = {
    "episodes": 5000,        # 增加训练回合数，蛇变聪明需要更多时间
    "lr": 1e-4,              # 降低学习率，因为现在状态更复杂，防止震荡
    "gamma": 0.995,           # 保持长期奖励关注
    "batch_size": 256,       # 增大 batch_size 提高梯度估计稳定性
    "buffer_size": 300000,   # 增大经验池

    # 关键调整：预热经验池不需要那么大，5万会导致前期纯随机太久
    "min_replay_size": 10000,
    "target_update_freq": 500,
    "epsilon_min": 0.00,     # 留一点探索余地，防止陷入局部最优
    "epsilon_decay": 0.99999, # 放慢衰减速度，让它有更多时间探索避免撞死
    "use_per": True,
    "double_dqn": True,
    "save_dir": "models",
    "log_dir": "runs",
    "device": "auto",
    "load": None,
    "no_render": False,
    "max_steps_per_episode": 0,
}

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except:
    HAS_TENSORBOARD = False

class MovingAverage:
    def __init__(self, alpha=0.99):
        self.alpha = alpha
        self.value = None
    def update(self, x):
        self.value = x if self.value is None else self.alpha*self.value + (1-self.alpha)*x
        return self.value

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    p = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k.replace('_', '-')}", type=str2bool, default=v, nargs='?', const=True)
        else:
            p.add_argument(f"--{k.replace('_', '-')}", type=type(v) if v is not None else str, default=v)
    return p.parse_args()

def resolve_device(req):
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return req

def train(args):
    device = resolve_device(args.device)
    print("="*60)
    print(f"  DQN Snake-v0 Enhanced  ·  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("="*60)
    print(f"  Device: {device}")
    print(f"  Episodes: {args.episodes}")
    print(f"  LR: {args.lr}, Gamma: {args.gamma}")
    print(f"  Buffer: {args.buffer_size}, MinReplay: {args.min_replay_size}")
    print("="*60)

    env = SnakeEnv(render_mode=None if args.no_render else "human")
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_space_size,
        lr=args.lr,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        device=device,
        use_per=args.use_per,
        double_dqn=args.double_dqn,
        target_update_freq=args.target_update_freq,
    )
    agent.epsilon_min = args.epsilon_min
    agent.epsilon_decay = args.epsilon_decay

    if args.load:
        agent.load(args.load)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(PROJECT_ROOT, args.save_dir, timestamp)
    os.makedirs(save_dir, exist_ok=True)

    writer = None
    if HAS_TENSORBOARD:
        log_dir = os.path.join(PROJECT_ROOT, args.log_dir, f"snake_dqn_{timestamp}")
        writer = SummaryWriter(log_dir)

    # ── 预热经验池 ──
    print("[Init] 预热经验池...")
    pre_episodes = 0
    while len(agent.buffer) < args.min_replay_size:
        state = env.reset()
        done = False
        while not done:
            action = random.randint(0, env.action_space_size-1)
            ns, r, done, _ = env.step(action)
            agent.buffer.push(Transition(state, action, r, ns, done))
            state = ns
        pre_episodes += 1
        if pre_episodes % 10 == 0:
            print(f"  [Pretrain] 经验池: {len(agent.buffer)}/{args.min_replay_size} (随机 Episodes: {pre_episodes})")
    print(f"[Init] 经验池预热完成，大小: {len(agent.buffer):,}")

    scores = []
    window = deque(maxlen=100)
    ema = MovingAverage(0.995)
    best_avg = -float('inf')
    best_score = -1
    total_steps = 0
    start_time = time.time()

    for ep in range(args.episodes):
        state = env.reset()
        ep_reward = 0.0
        steps = 0
        done = False
        losses = []

        while not done:
            action = agent.select_action(state, training=True)
            ns, r, done, info = env.step(action)
            agent.buffer.push(Transition(state, action, r, ns, done))
            state = ns
            ep_reward += r
            steps += 1

            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            agent.decay_epsilon()
            total_steps += 1
            if args.max_steps_per_episode > 0 and steps >= args.max_steps_per_episode:
                done = True

        score = info["score"]
        scores.append(score)
        window.append(score)
        avg_loss = np.mean(losses) if losses else 0.0
        avg_100 = np.mean(window) if window else 0.0
        ema_val = ema.update(score)

        if score > best_score:
            best_score = score

        # 控制台打印
        if (ep+1) % 10 == 0 or ep == 0:
            elapsed = time.time() - start_time
            fps = total_steps / elapsed if elapsed > 0 else 0
            print(f"Ep {ep+1:5d}/{args.episodes}  Score={score:3d}  "
                  f"Reward={ep_reward:7.1f}  EMA={ema_val:6.1f}  Avg100={avg_100:6.1f}  "
                  f"ε={agent.epsilon:.3f}  Loss={avg_loss:.4f}  "
                  f"Steps={total_steps:,}  Speed={fps:.0f} s/s")

        # TensorBoard 记录
        if writer:
            writer.add_scalar("reward/score", score, ep)
            writer.add_scalar("reward/episode_reward", ep_reward, ep)
            writer.add_scalar("reward/ema", ema_val, ep)
            writer.add_scalar("reward/avg_100", avg_100, ep)
            writer.add_scalar("train/loss", avg_loss, ep)
            writer.add_scalar("train/epsilon", agent.epsilon, ep)

        # 保存最优模型 (基于最近100回合平均分)
        if avg_100 > best_avg and len(window) >= 20:  # 至少跑20局再开始记录最优，避免初期运气好就保存
            best_avg = avg_100
            agent.save(os.path.join(save_dir, "dqn_best.pth"))

        # 定期保存 Checkpoint 防止意外中断
        if (ep + 1) % 500 == 0 and (ep + 1) < args.episodes:
            ckpt_path = os.path.join(save_dir, f"dqn_ep{ep+1}.pth")
            agent.save(ckpt_path)

    # 训练结束保存最终模型
    agent.save(os.path.join(save_dir, "dqn_final.pth"))
    env.close()
    if writer:
        writer.close()

    # 保存训练曲线 JSON
    import json
    with open(os.path.join(save_dir, "training_curve.json"), "w") as f:
        json.dump({
            "scores": scores,
            "best_avg_100": best_avg,
            "best_single_score": best_score
        }, f, indent=2)

    print("\n" + "="*60)
    print(f"  训练完成！")
    print(f"  最佳100回合均分: {best_avg:.1f}")
    print(f"  最高单局得分    : {best_score}")
    print(f"  模型保存目录    : {save_dir}")
    print("="*60)

if __name__ == "__main__":
    train(parse_args())
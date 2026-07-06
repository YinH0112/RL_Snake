import argparse, os, sys, glob
import numpy as np
import torch
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
from snake_env import SnakeEnv
from dqn_agent import DQNAgent

def find_model(save_dir):
    candidates = []
    for root, _, _ in os.walk(save_dir):
        for name in ['dqn_best.pth', 'dqn_final.pth']:
            p = os.path.join(root, name)
            if os.path.exists(p):
                candidates.append(p)
        for f in glob.glob(os.path.join(root, 'dqn_ep*.pth')):
            candidates.append(f)
    if not candidates:
        return None
    # 优先选择 best，其次按修改时间倒序选最新的
    candidates.sort(key=lambda p: (0 if 'best' in os.path.basename(p) else 1, -os.path.getmtime(p)))
    return candidates[0]

def evaluate(model_path, episodes=20, watch=False, delay=80):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    env = SnakeEnv(render_mode='human' if watch else None)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_space_size,
                     device=device, use_per=False)
    agent.load(model_path)
    agent.epsilon = 0.0  # 评估时关闭探索

    scores = []
    steps_list = []

    print("=" * 50)
    print(f"🧠 开始评估模型: {os.path.basename(model_path)}")
    print(f"🎮 评估回合数: {episodes}  |  设备: {device}")
    print("=" * 50)

    for ep in range(episodes):
        state = env.reset()
        done = False
        ep_score = 0
        ep_steps = 0

        while not done:
            action = agent.select_action(state, training=False)
            state, _, done, info = env.step(action)
            ep_score = info['score']
            ep_steps += 1

            if watch:
                env.render()
                import pygame
                pygame.time.delay(delay)

        scores.append(ep_score)
        steps_list.append(ep_steps)
        print(f"  [Ep {ep+1:3d}/{episodes}] 得分: {ep_score:3d}  |  存活步数: {ep_steps}")

    env.close()

    # ---------------- 统计信息 ----------------
    mean_score = np.mean(scores)
    max_score = np.max(scores)
    min_score = np.min(scores)
    std_score = np.std(scores)
    mean_steps = np.mean(steps_list)

    print("\n" + "=" * 50)
    print("📊 评估结果统计")
    print("=" * 50)
    print(f"  平均得分 : {mean_score:.2f}  ± {std_score:.2f}")
    print(f"  最高得分 : {max_score}")
    print(f"  最低得分 : {min_score}")
    print(f"  平均步数 : {mean_steps:.1f}")
    print("=" * 50)

    # 将结果保存到 txt 文件
    save_dir = os.path.dirname(model_path)
    log_path = os.path.join(save_dir, "evaluation_results.txt")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"评估时间: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"模型路径: {model_path}\n")
        f.write(f"评估回合: {episodes}\n")
        f.write("-" * 30 + "\n")
        f.write(f"平均得分: {mean_score:.2f}  ± {std_score:.2f}\n")
        f.write(f"最高得分: {max_score}\n")
        f.write(f"最低得分: {min_score}\n")
        f.write(f"平均步数: {mean_steps:.1f}\n")
        f.write("-" * 30 + "\n")
        f.write("每局详细得分:\n")
        for i, (s, st) in enumerate(zip(scores, steps_list)):
            f.write(f"  Ep {i+1:3d}: Score={s:3d}, Steps={st}\n")

    print(f"📁 评估详情已保存至: {log_path}\n")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default=None, help="指定模型路径，留空则自动搜索")
    p.add_argument('--save-dir', type=str, default='models', help="自动搜索模型的目录")
    p.add_argument('--episodes', type=int, default=50, help="评估的回合数")
    p.add_argument('--watch', action='store_true', help="是否开启画面显示观看游戏")
    p.add_argument('--delay', type=int, default=80, help="观看时的帧延迟(毫秒)")
    args = p.parse_args()

    model_path = args.model or find_model(args.save_dir)
    if not model_path:
        print("❌ 未找到模型，请检查 --save-dir 或使用 --model 指定路径。")
        sys.exit(1)

    evaluate(model_path, args.episodes, args.watch, args.delay)

if __name__ == '__main__':
    main()
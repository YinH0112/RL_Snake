from __future__ import annotations

import numpy as np
import pygame
from typing import Optional
from collections import deque


# Optional 类型注解工具，Optional[str]表示可以是str或None
#deque 双端队列 用于泛洪和历史记录

class SnakeEnv:
    CELL_SIZE = 20
    GRID_W = 20
    GRID_H = 20

    ACTION_EFFECT = {
        (0, 0): 0, (0, 1): 3, (0, 2): 2,
        (1, 0): 3, (1, 1): 3, (1, 2): 3,
        (2, 0): 3, (2, 1): 3, (2, 2): 3,
        (3, 0): 3, (3, 1): 3, (3, 2): 3,
    }
    # 动作映射表，这是贪吃蛇的核心机制。键是(当前方向, 动作)，值是新方向。
    #
    # 方向编码：0 = 右，1 = 左，2 = 上，3 = 下。动作编码：0 = 直行，1 = 右转，2 = 左转。
    #
    # 以(0, 0): 0
    # 为例：当前方向是右(0)，动作是直行(0)，新方向仍是右(0)。
    #
    # (0, 1): 3：当前方向右(0)，动作右转(1)，新方向是下(3)——因为面向右时右转就是向下。
    #
    # (0, 2): 2：当前方向右(0)，动作左转(2)，新方向是上(2)——面向右时左转就是向上。
    #
    # 这张表覆盖了4个方向×3个动作 = 12种组合，避免了复杂的方向计算。

    DX = [1, -1, 0, 0]
    DY = [0, 0, -1, 1]

    def __init__(self, render_mode: Optional[str] = None, enable_starvation: bool = True):
        self.steps_no_food = 0
        self.render_mode = render_mode
        self.enable_starvation = enable_starvation
        self.action_space_sized = 3  # 动作空间 直行 左转 右转
        self.state_dim = 23  # 状态维度

        self._screen = None
        if render_mode == "human":
            pygame.init()
            self._screen = pygame.display.set_mode(
                (self.GRID_W * self.CELL_SIZE, self.GRID_H * self.CELL_SIZE)
            )
            pygame.display.set_caption("DQN Snake-V0")
            self.reset()
            #  初始化pygame窗口

    def reset(self) -> np.ndarray:
        mid_x, mid_y = self.GRID_W // 2, self.GRID_H // 2
        self.snake = [[mid_x, mid_y + i] for i in range(3)]
        # 蛇身三节竖直排列
        self.direction = 2  # 2为向上

        self._place_food()
        self.steps_no_food = 0
        self.total_reward = 0.0
        self.step_count = 0
        self.head_history = deque(maxlen=50)
        return self._get_state()

    def _get_available_space(self, start_x, start_y):
        """ 计算从start_x,y出发可达的空地数量BFS泛洪"""
        # 检测死胡同
        if start_x < 0 or start_x >= self.GRID_W or start_y < 0 or start_y >= self.GRID_H:
            return 0
        #  起点在棋盘外

        obstacles = {tuple(s) for s in self.snake}
        if (start_x, start_y) in obstacles:
            obstacles.remove((start_x, start_y))
            visited = set()
            queue = deque([(start_x, start_y)])
            visited.add((start_x, start_y))
            count = 0
            while queue:
                x, y = queue.popleft()
                count += 1
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if (0 <= nx < self.GRID_W and 0 <= ny < self.GRID_H
                            and (nx, ny) not in visited and (nx, ny) not in obstacles):
                        visited.add((nx, ny))
                        queue.append((nx, ny))
            return count

    def step(self, action: int):
        self._change_direction(action)
        head = self.snake[0]
        new_head = [head[0] + self.DX[self.direction], head[1] + self.DY[self.direction]]
        # 计算新蛇头位置
        reward = 0.0
        snake_len = len(self.snake)
        # 长度等级 用于自适应缩放
        len_scale = (snake_len / 3.0) ** 0.5
        body_without_tail = self.snake[:-1] if len(self.snake) > 1 else []
        if new_head == self.food:
            body_check = self.snake
        else:
            body_check = body_without_tail
        #  蛇尾在下一步会移走（除非吃到食物尾部保留）。
        #  所以检查碰撞时，如果不吃食物，蛇尾不算障碍物；如果吃食物，蛇尾保留，算障碍物。

        collision = (new_head[0] < 0 or new_head[0] >= self.GRID_W or
                     new_head[1] < 0 or new_head[1] >= self.GRID_H or
                     new_head in body_check)
        #碰撞条件：出界或撞到身体

        if collision:
            reward = -25.0 if new_head in self.snake else -15.0
            done = True
            self.total_reward += reward
            return self._get_state(), reward, done, {"score": len(self.snake) - 3}
        #  撞身体惩罚-25（更重，因为是自己造成的），撞墙惩罚-15。
        #  游戏结束，返回状态/奖励/结束标志/得分信息。得分=蛇长-3（初始3节不算分）

        self.snake.insert(0, new_head)
        #  没碰撞， 把新蛇头插入蛇身列表
        if new_head == self.food:
            reward += 20.0
            self._place_food()
            self.steps_no_food = 0
        else:
            old_dist = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])
            new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
            reward += 0.05 if new_dist < old_dist else -0.05
        #  没吃到食物：计算曼哈顿距离变化。接近食物+0.05，远离-0.05。这个引导信号帮助DQN学会追食物

        # if len(self.snake) > 2:
        #     min_body_dist = min(abs(new_head[0] - seg[0]) + abs(new_head[1] - seg[1])
        #                         for seg in self.snake[2:])
        #     if min_body_dist <= 1:
        #         reward -= 1.0 * len_scale
        #     身体邻近惩罚 暂时不做使用
        self.snake.pop()
        #  没吃到食物移出蛇尾 （整体前进一格效果)

        space_after = self._get_available_space(new_head[0], new_head[1])
        if space_after < len(self.snake) // 2:
            reward -= 5.0 * len_scale
        elif space_after < len(self.snake) * 1.5:
            reward -= 1.0 * len_scale
        #  死胡同检测：用BFS计算新蛇头位置的可达空间。
        #  空间<蛇长一半→重罚-5.0×len_scale（严重死胡同）；
        #  空间<蛇长×1.5→轻罚-1.0×len_scale（空间开始受限）

        head_pos = tuple(new_head)
        self.head_history.append(head_pos)
        if len(self.head_history) >= 10:
            head_counts = {}
            for h in self.head_history:
                head_counts[h] = head_counts.get(h, 0) + 1
            max_revisit = max(head_counts.values())
            if max_revisit >= 5:
                reward -= 3.0 * len_scale
            elif max_revisit >= 3:
                reward -= 0.5 * len_scale
        #  转圈检测：记录蛇头历史位置。如果最近10步中同一位置出现5次以上，
        #  说明在原地打转，重罚-3.0×len_scale；出现3次以上，轻罚-0.5×len_scale。

        self.steps_no_food += 1
        self.step_count += 1
        done = False
        if self.enable_starvation:
            max_steps = len(self.snake) * 50
            if self.steps_no_food >= max_steps:
                reward -= 10.0
                done = True
        #  饥饿死亡：如果连续蛇长×50步没吃到食物，惩罚-10并结束游戏。
        #  蛇长3时限制150步，蛇长50时限制2500步。训练时开启防止蛇消极逛荡，评估时可关闭
        self.total_reward += reward
        return self._get_state(), reward, done, {"score": len(self.snake) - 3}

    def render(self):
        if self._screen is None:
            return
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
        self._screen.fill((30, 30, 30))
        for i in range(self.GRID_W + 1):
            pygame.draw.line(self._screen, (40, 40, 40),
                             (i * self.CELL_SIZE, 0), (i * self.CELL_SIZE, self.GRID_H * self.CELL_SIZE))
        for j in range(self.GRID_H + 1):
            pygame.draw.line(self._screen, (40, 40, 40),
                             (0, j * self.CELL_SIZE), (self.GRID_W * self.CELL_SIZE, j * self.CELL_SIZE))
        fx, fy = self.food
        rect = pygame.Rect(fx * self.CELL_SIZE + 2, fy * self.CELL_SIZE + 2,
                           self.CELL_SIZE - 4, self.CELL_SIZE - 4)
        pygame.draw.rect(self._screen, (220, 50, 50), rect, border_radius=4)
        for i, seg in enumerate(self.snake):
            ratio = 1.0 - i / max(len(self.snake), 1) * 0.4
            color = (int(80 * ratio), int(200 * ratio), int(80 * ratio))
            r = pygame.Rect(seg[0] * self.CELL_SIZE + 1, seg[1] * self.CELL_SIZE + 1,
                            self.CELL_SIZE - 2, self.CELL_SIZE - 2)
            pygame.draw.rect(self._screen, color, r, border_radius=3)
        hx, hy = self.snake[0]
        head_rect = pygame.Rect(hx * self.CELL_SIZE + 1, hy * self.CELL_SIZE + 1,
                                self.CELL_SIZE - 2, self.CELL_SIZE - 2)
        pygame.draw.rect(self._screen, (255, 255, 0), head_rect, 2, border_radius=3)
        font = pygame.font.SysFont("arial", 18)
        score = len(self.snake) - 3
        text = font.render(f"Score: {score}  Steps: {self.step_count}", True, (200, 200, 200))
        self._screen.blit(text, (5, 5))
        pygame.display.flip()

    def _place_food(self):
        occupied = {tuple(s) for s in self.snake}
        candidates = [[x, y] for x in range(self.GRID_W) for y in range(self.GRID_H)
                      if (x, y) not in occupied]
        if candidates:
            self.food = list(candidates[np.random.randint(len(candidates))])

    def _change_direction(self, action):
        self.direction = self.ACTION_EFFECT[(self.direction, action)]
        #  查表改方向

    def _get_state(self) -> np.ndarray:
        head_x, head_y = self.snake[0]

        # 获取蛇头坐标

        def ray_distance(d):
            dist = 0
            nx, ny = head_x, head_y
            while True:
                nx += self.DX[d]
                ny += self.DY[d]
                if (nx < 0 or nx >= self.GRID_W or ny < 0 or ny >= self.GRID_H) or ([nx, ny] in self.snake):
                    break
                dist += 1
            max_dist = max(self.GRID_W, self.GRID_H)
            return dist / max_dist

        #  射线距离：从蛇头沿方向d发射射线，统计能走多少格不撞墙/撞身。归一化到[0,1]（除以20）

        straight = ray_distance(self.direction)
        right = ray_distance(self.ACTION_EFFECT[(self.direction, 1)])
        left = ray_distance(self.ACTION_EFFECT[(self.direction, 2)])
        #  计算3个方向的射线距离：直行、右转、左转。这3个值告诉DQN"每个方向能走多远"

        dir_vec = [int(self.direction == d) for d in range(4)]
        #  方向one-hot编码（4维）：当前方向是哪个，对应位置为1，其余为0。

        food_l = int(self.food[0] < head_x)
        food_r = int(self.food[0] > head_x)
        food_u = int(self.food[1] < head_y)
        food_d = int(self.food[1] > head_y)
        #  食物方位（4维）：食物在蛇头的左/右/上/下哪边，是为1否为0。

        surround = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                surround.append(1 if [head_x + dx, head_y + dy] in self.snake else 0)
        #  周围8格占用（8维）：蛇头周围8个方向，有身体为1无身体为0。这让DQN感知近身环境

        max_space = self.GRID_W * self.GRID_H
        dir_right = self.ACTION_EFFECT[(self.direction, 1)]
        dir_left = self.ACTION_EFFECT[(self.direction, 2)]
        space_straight = self._get_available_space(head_x + self.DX[self.direction],
                                                   head_y + self.DY[self.direction]) / max_space
        space_right = self._get_available_space(head_x + self.DX[dir_right], head_y + self.DY[dir_right]) / max_space
        space_left = self._get_available_space(head_x + self.DX[dir_left], head_y + self.DY[dir_left]) / max_space
        #  三方向可用空间（3维）：用BFS计算走每个方向后的可达空间，归一化到[0,1]。这比射线距离更全面——射线只看直线，BFS看整个连通区域。
        max_len = self.GRID_W * self.GRID_H
        norm_length = len(self.snake) / max_len
        #  归一化蛇长（1维）：蛇长/400。让DQN感知自己多长，短蛇可以激进，长蛇需要保守
        state = np.array([straight, right, left] + dir_vec +
                         [food_l, food_r, food_u, food_d] + surround +
                         [space_straight, space_right, space_left] +
                         [norm_length],
                         dtype=np.float32)
        return state

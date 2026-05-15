import numpy as np
import torch
import random
from collections import deque
from game import SnakeGame, Direction, Point
from model import LinearQNet, QTrainer

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0      # randomness
        self.gamma = 0.9      # discount rate
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = LinearQNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)

    def get_state(self, game):
        head = game.snake[0]
        pl = Point(head.x - 20, head.y)
        pr = Point(head.x + 20, head.y)
        pu = Point(head.x, head.y - 20)
        pd = Point(head.x, head.y + 20)

        dr = game.direction == Direction.RIGHT
        dl = game.direction == Direction.LEFT
        du = game.direction == Direction.UP
        dd = game.direction == Direction.DOWN

        return np.array([
            # Danger straight, right, left
            (dr and game.is_collision(pr)) or (dl and game.is_collision(pl)) or
            (du and game.is_collision(pu)) or (dd and game.is_collision(pd)),
            (dr and game.is_collision(pd)) or (dl and game.is_collision(pu)) or
            (du and game.is_collision(pr)) or (dd and game.is_collision(pl)),
            (dr and game.is_collision(pu)) or (dl and game.is_collision(pd)) or
            (du and game.is_collision(pl)) or (dd and game.is_collision(pr)),
            # Direction
            dl, dr, du, dd,
            # Food location
            game.food.x < head.x,
            game.food.x > head.x,
            game.food.y < head.y,
            game.food.y > head.y,
        ], dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            sample = random.sample(self.memory, BATCH_SIZE)
        else:
            sample = self.memory
        states, actions, rewards, next_states, dones = zip(*sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.epsilon = 80 - self.n_games
        action = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            action[random.randint(0, 2)] = 1
        else:
            state_t = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state_t)
            action[torch.argmax(prediction).item()] = 1
        return action
import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

pygame.init()

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

Point = namedtuple('Point', 'x, y')

BLOCK = 20
SPEED = 40
WHITE = (255, 255, 255)
RED   = (200, 0, 0)
GREEN1= (0, 200, 0)
GREEN2= (0, 150, 0)
BLACK = (0, 0, 0)

class SnakeGame:
    def __init__(self, w=640, h=480):
        self.w = w
        self.h = h
        self.display = pygame.display.set_mode((w, h))
        pygame.display.set_caption('Snake RL')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('arial', 25)
        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.w // 2, self.h // 2)
        self.snake = [self.head,
                      Point(self.head.x - BLOCK, self.head.y),
                      Point(self.head.x - 2*BLOCK, self.head.y)]
        self.score = 0
        self.food = None
        self.frame_iteration = 0
        self._place_food()

    def _place_food(self):
        x = random.randint(0, (self.w - BLOCK) // BLOCK) * BLOCK
        y = random.randint(0, (self.h - BLOCK) // BLOCK) * BLOCK
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()

    def play_step(self, action):
        self.frame_iteration += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        self._move(action)
        self.snake.insert(0, self.head)

        reward = 0
        game_over = False

        if self.is_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()

        self._update_ui()
        self.clock.tick(SPEED)
        return reward, game_over, self.score

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x >= self.w or pt.x < 0 or pt.y >= self.h or pt.y < 0:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    def _move(self, action):
        # action = [straight, right, left]
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)
        if np.array_equal(action, [1, 0, 0]):
            self.direction = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            self.direction = clock_wise[(idx + 1) % 4]
        else:
            self.direction = clock_wise[(idx - 1) % 4]

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT: x += BLOCK
        elif self.direction == Direction.LEFT: x -= BLOCK
        elif self.direction == Direction.DOWN: y += BLOCK
        elif self.direction == Direction.UP:   y -= BLOCK
        self.head = Point(x, y)

    def _update_ui(self):
        self.display.fill(BLACK)
        for i, pt in enumerate(self.snake):
            color = GREEN1 if i == 0 else GREEN2
            pygame.draw.rect(self.display, color, pygame.Rect(pt.x, pt.y, BLOCK, BLOCK))
        pygame.draw.rect(self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK, BLOCK))
        text = self.font.render(f'Score: {self.score}', True, WHITE)
        self.display.blit(text, [0, 0])
        pygame.display.flip()
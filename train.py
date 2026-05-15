from agent import Agent
from game import SnakeGame
from plotter import plot

def train():
    scores = []
    mean_scores = []
    total_score = 0
    best_score = 0
    agent = Agent()
    game = SnakeGame()

    while True:
        state = agent.get_state(game)
        action = agent.get_action(state)
        reward, done, score = game.play_step(action)
        new_state = agent.get_state(game)

        agent.train_short_memory(state, action, reward, new_state, done)
        agent.remember(state, action, reward, new_state, done)

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > best_score:
                best_score = score
                agent.model.save()

            print(f'Game {agent.n_games} | Score: {score} | Best: {best_score}')
            scores.append(score)
            total_score += score
            mean_scores.append(total_score / agent.n_games)
            plot(scores, mean_scores)

if __name__ == '__main__':
    train()
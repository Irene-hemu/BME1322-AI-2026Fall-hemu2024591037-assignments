"""Offline tabular Q-learning implementation."""


class QLearningAgent:
    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995, epsilon_min: float = 0.05, seed=None):
        self.states, self.actions = list(states), list(actions)
        self.gamma, self.alpha = float(gamma), float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.seed = seed
        self.q_table = {s: {a: 0.0 for a in self.actions} for s in self.states}

    def learn(self, episodes: list, mode: str = "fixed"):
        for episode in episodes:
            for s, a, r, n, done in episode:
                self.update(s, a, r, n, done)

    def update(self, state, action, reward, next_state, done: bool):
        target = float(reward) if done else float(reward) + self.gamma * max(self.q_table[next_state].values())
        self.q_table[state][action] += self.alpha * (target - self.q_table[state][action])

    def get_q_value(self, state, action) -> float:
        return float(self.q_table[state][action])

    def get_policy(self, state):
        return max(self.actions, key=lambda a: self.q_table[state][a])

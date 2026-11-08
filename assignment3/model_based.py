"""Tabular model estimation followed by synchronous value iteration."""


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states, self.actions, self.gamma, self.seed = list(states), list(actions), float(gamma), seed
        self.values = {s: 0.0 for s in self.states}
        self.visit_counts = {s: {a: 0 for a in self.actions} for s in self.states}
        self.reward_sums = {s: {a: 0.0 for a in self.actions} for s in self.states}
        self.transition_counts = {s: {a: {n: 0 for n in self.states} for a in self.actions} for s in self.states}
        self.transitions, self.rewards = {}, {}
        # Continuation counts omit done transitions without changing P(s'|s,a).
        self.continuation_counts = {
            s: {a: {n: 0 for n in self.states} for a in self.actions}
            for s in self.states
        }
        self._defaults()

    def _defaults(self):
        for s in self.states:
            self.transitions[s], self.rewards[s] = {}, {}
            for a in self.actions:
                self.transitions[s][a] = {n: 1.0 / len(self.states) for n in self.states}
                self.rewards[s][a] = 0.0

    def learn_model(self, episodes: list):
        self.__init__(self.states, self.actions, self.gamma, self.seed)
        for episode in episodes:
            for s, a, r, n, done in episode:
                if s in self.visit_counts and a in self.visit_counts[s] and n in self.transition_counts[s][a]:
                    self.visit_counts[s][a] += 1
                    self.reward_sums[s][a] += float(r)
                    self.transition_counts[s][a][n] += 1
                    if not done:
                        self.continuation_counts[s][a][n] += 1
        for s in self.states:
            for a in self.actions:
                count = self.visit_counts[s][a]
                if count:
                    self.transitions[s][a] = {n: self.transition_counts[s][a][n] / count for n in self.states}
                    self.rewards[s][a] = self.reward_sums[s][a] / count

    def _q(self, s, a, values):
        future = sum(prob * values[n] for n, prob in self.transitions[s][a].items())
        return self.rewards[s][a] + self.gamma * future

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        for _ in range(max_iterations):
            old = self.values.copy()
            self.values = {
                s: max(self._q(s, a, old) for a in self.actions)
                for s in self.states
            }
            if max(abs(self.values[s] - old[s]) for s in self.states) < theta:
                break

    def get_transition(self, state, action) -> dict:
        return dict(self.transitions[state][action])

    def get_reward(self, state, action) -> float:
        return float(self.rewards[state][action])

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_q_value(self, state, action) -> float:
        return float(self._q(state, action, self.values))

    def get_policy(self, state):
        return max(self.actions, key=lambda a: self.get_q_value(state, a))

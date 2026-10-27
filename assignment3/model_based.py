"""Tabular model estimation followed by synchronous value iteration."""


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states, self.actions, self.gamma, self.seed = list(states), list(actions), float(gamma), seed
        self.values = {s: 0.0 for s in self.states}
        self.visit_counts = {s: {a: 0 for a in self.actions} for s in self.states}
        self.reward_sums = {s: {a: 0.0 for a in self.actions} for s in self.states}
        self.transition_counts = {s: {a: {n: 0 for n in self.states} for a in self.actions} for s in self.states}
        self.transitions, self.rewards = {}, {}
        # States entered only through done=True transitions end the episode, so
        # their value stays 0 even though reset() may hand them out as a start.
        self.terminal_states = set()
        self._incoming, self._incoming_done = {}, {}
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
                    self.visit_counts[s][a] += 1; self.reward_sums[s][a] += float(r)
                    self.transition_counts[s][a][n] += 1
                    self._incoming[n] = self._incoming.get(n, 0) + 1
                    self._incoming_done[n] = self._incoming_done.get(n, 0) + bool(done)
        for s in self.states:
            if self._incoming.get(s, 0) > 0 and self._incoming_done[s] == self._incoming[s]:
                self.terminal_states.add(s)
        for s in self.states:
            for a in self.actions:
                count = self.visit_counts[s][a]
                if count:
                    self.transitions[s][a] = {n: self.transition_counts[s][a][n] / count for n in self.states}
                    self.rewards[s][a] = self.reward_sums[s][a] / count

    def _q(self, s, a, values):
        return self.rewards[s][a] + self.gamma * sum(p * values[n] for n, p in self.transitions[s][a].items())

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        # Terminal states keep V = 0: entering them ends the episode, so they
        # contribute no future term (matching the done handling in Q-learning).
        for _ in range(max_iterations):
            old = self.values.copy()
            self.values = {s: 0.0 if s in self.terminal_states else max(self._q(s, a, old) for a in self.actions)
                           for s in self.states}
            if max(abs(self.values[s] - old[s]) for s in self.states) < theta: break

    def get_transition(self, state, action) -> dict: return dict(self.transitions[state][action])
    def get_reward(self, state, action) -> float: return float(self.rewards[state][action])
    def get_value(self, state) -> float: return float(self.values[state])
    def get_policy(self, state): return max(self.actions, key=lambda a: self._q(state, a, self.values))

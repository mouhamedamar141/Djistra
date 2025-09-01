import numpy as np

class QLearning:
    def __init__(self, reward_matrix, gamma=0.8, alpha=0.9, episodes=1000):
        self.R = reward_matrix
        self.gamma = gamma
        self.alpha = alpha
        self.episodes = episodes
        self.n_states = self.R.shape[0]
        self.Q = np.zeros_like(self.R)

    def train(self):
        for _ in range(self.episodes):
            state = np.random.randint(0, self.n_states)
            while state != self.n_states - 1:
                actions = np.where(self.R[state] >= 0)[0]
                action = np.random.choice(actions)
                next_state = action
                reward = self.R[state, action]

                self.Q[state, action] += self.alpha * (
                    reward + self.gamma * np.max(self.Q[next_state]) - self.Q[state, action]
                )
                state = next_state
        return self.Q

    def get_optimal_path(self, start):
        path = [start]
        while start != self.n_states - 1:
            start = np.argmax(self.Q[start])
            path.append(start)
        return path

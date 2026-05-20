import numpy as np
from scipy.stats import multivariate_normal

class GaussianHMM:
    def __init__(self, n_states=3):
        # Number of hidden states (Standing, Walking, Running)
        self.n_states = n_states

        # Initial probability of each state (assumed uniform at start)
        self.pi = np.ones(n_states) / n_states

        # Transition matrix (high probability of staying in same state)
        self.A = np.array([
            [0.99, 0.007, 0.003],
            [0.005, 0.99, 0.005],
            [0.003, 0.007, 0.99]
        ])

        # Gaussian parameters for each hidden state
        self.means = None
        self.covariances = None

    def _compute_emissions(self, X):
        """Compute likelihood of observations under each hidden state"""
        T = X.shape[0]
        emissions = np.zeros((T, self.n_states))

        # Compute Gaussian probability for each state
        for s in range(self.n_states):
            emissions[:, s] = multivariate_normal.pdf(
                X,
                mean=self.means[s],
                cov=self.covariances[s],
                allow_singular=True
            )

        # Prevent numerical issues (log(0))
        return np.maximum(emissions, 1e-300)

    def _forward(self, emissions):
        """Forward algorithm (computes alpha values)"""
        T = emissions.shape[0]
        alpha = np.zeros((T, self.n_states))
        scale = np.zeros(T)

        # Initialization step
        alpha[0] = self.pi * emissions[0]
        scale[0] = 1.0 / (np.sum(alpha[0]) + 1e-300)
        alpha[0] *= scale[0]

        # Recursion step
        for t in range(1, T):
            alpha[t] = np.dot(alpha[t - 1], self.A) * emissions[t]
            scale[t] = 1.0 / (np.sum(alpha[t]) + 1e-300)
            alpha[t] *= scale[t]

        return alpha, scale

    def _backward(self, emissions, scale):
        """Backward algorithm (computes beta values)"""
        T = emissions.shape[0]
        beta = np.zeros((T, self.n_states))

        # Start from end of sequence
        beta[T - 1] = np.ones(self.n_states) * scale[T - 1]

        # Move backwards through time
        for t in range(T - 2, -1, -1):
            beta[t] = np.dot(self.A, beta[t + 1] * emissions[t + 1]) * scale[t]

        return beta

    def fit(self, X, stand_init, walk_init, run_init, max_iter=10):
        """Train HMM using Expectation-Maximization"""
        T, n_features = X.shape

        # Initialize Gaussian parameters
        self.means = np.zeros((self.n_states, n_features))
        self.covariances = np.zeros((self.n_states, n_features, n_features))

        inits = [stand_init, walk_init, run_init]

        for s in range(self.n_states):
            # Mean of each initial activity segment
            self.means[s] = np.mean(inits[s], axis=0)

            # Covariance with small regularization for stability
            self.covariances[s] = np.cov(inits[s].T) + np.eye(n_features) * 1e-5

        # EM optimization loop
        for _ in range(max_iter):
            emissions = self._compute_emissions(X)

            # E-step
            alpha, scale = self._forward(emissions)
            beta = self._backward(emissions, scale)

            # Probability of being in each state at each time
            gamma = alpha * beta
            gamma /= np.sum(gamma, axis=1, keepdims=True)

            # Probability of transitions between states
            xi = np.zeros((T - 1, self.n_states, self.n_states))

            for t in range(T - 1):
                num = alpha[t][:, None] * self.A * emissions[t + 1] * beta[t + 1]
                xi[t] = num / (np.sum(num) + 1e-300)

            # M-step
            # Update initial state distribution
            self.pi = gamma[0] / np.sum(gamma[0])

            # Update transition matrix
            self.A = np.sum(xi, axis=0) / (
                np.sum(gamma[:-1], axis=0)[:, None] + 1e-300
            )

            # Safety check: Reset to strict 99% stay-bias if matrix compromises
            if np.any(np.isnan(self.A)) or np.any(np.sum(self.A, axis=1) == 0):
                self.A = np.array([
                    [0.99, 0.007, 0.003],
                    [0.005, 0.99, 0.005],
                    [0.003, 0.007, 0.99]
                ])
            else:
                # Normalize rows to sum to 1
                self.A /= np.sum(self.A, axis=1, keepdims=True)

            # Update Gaussian parameters per state
            for s in range(self.n_states):
                gamma_s = gamma[:, s][:, None]
                sum_gamma_s = np.sum(gamma_s)

                if sum_gamma_s > 0.1:
                    # Update mean
                    self.means[s] = np.sum(X * gamma_s, axis=0) / sum_gamma_s

                    # Update covariance
                    diff = X - self.means[s]
                    self.covariances[s] = (
                        np.dot((diff * gamma_s).T, diff) / sum_gamma_s
                        + np.eye(n_features) * 1e-5
                    )

    def predict(self, X):
        """Viterbi algorithm: find most likely hidden state sequence"""
        emissions = self._compute_emissions(X)
        T = X.shape[0]

        # Convert to log space for numerical stability
        log_A = np.log(self.A + 1e-300)
        log_emissions = np.log(emissions + 1e-300)
        log_pi = np.log(self.pi + 1e-300)

        viterbi = np.zeros((T, self.n_states))
        path = np.zeros((T, self.n_states), dtype=int)

        # Initialization
        viterbi[0] = log_pi + log_emissions[0]

        # Dynamic programming step
        for t in range(1, T):
            log_prob = viterbi[t - 1][:, None] + log_A
            path[t] = np.argmax(log_prob, axis=0)
            viterbi[t] = np.max(log_prob, axis=0) + log_emissions[t]

        # Backtracking
        best_path = np.zeros(T, dtype=int)
        best_path[T - 1] = np.argmax(viterbi[T - 1])

        for t in range(T - 2, -1, -1):
            best_path[t] = path[t + 1, best_path[t + 1]]

        return best_path
import numpy as np


from scipy.special import gamma

def levy_flight(u, v, beta=1.5):
    """Calculate the Lévy flight."""
    sigma = ((gamma(1 + beta) * np.sin(np.pi * beta / 2)) /
              (gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))) ** (1 / beta)
    return 0.5 * (u * sigma) / np.abs(v) ** (1 / beta)


def whale_fall(iteration, max_iter):
    """Calculate the risk of whale fall."""
    return 0.1 - 0.05 * (iteration / max_iter)


def HBWO(objective, lb, ub, dim, pop_size, max_iter):
    """Beluga Whale Optimization Algorithm."""
    # Ensure that ub and lb are numpy arrays for element-wise operations
    lb = np.array(lb)
    ub = np.array(ub)

    # Initialize positions and fitness
    positions = np.random.rand(pop_size, dim) * (ub - lb) + lb
    fitness = np.array([objective(pos) for pos in positions])

    best_idx = np.argmin(fitness)
    best_solution = positions[best_idx]
    best_fitness = fitness[best_idx]

    for itr in range(max_iter):
        V_0_1 = np.random.rand()
        BF = V_0_1 * (1 - itr / (2 * max_iter))

        for i in range(pop_size):
            # Update exploration or exploitation phase based on BF
            if BF > 0.5:
                # Exploration Phase
                P1 = positions[np.random.choice(pop_size)]
                P2 = positions[np.random.choice(pop_size)]
                for j in range(dim):
                    if j % 2 == 0:
                        positions[i][j] = P1[j] + (P1[j] - P2[j]) * (1 + np.random.rand()) * np.sin(
                            2 * np.pi * np.random.rand())
                    else:
                        positions[i][j] = P1[j] + (P1[j] - P2[j]) * (1 + np.random.rand()) * np.cos(
                            2 * np.pi * np.random.rand())
            else:
                # Exploitation Phase
                LF = levy_flight(np.random.randn(), np.random.randn())
                rand_idx = np.random.choice(pop_size)
                positions[i] = (positions[best_idx] - np.random.rand() * positions[i] +
                                (2 * np.random.rand() * (best_solution - positions[i])) +
                                LF * (positions[rand_idx] - positions[i]))

            # Bound the positions
            positions[i] = np.clip(positions[i], lb, ub)

        # Evaluate fitness
        fitness = np.array([objective(pos) for pos in positions])

        # Update best solution
        best_idx = np.argmin(fitness)
        if fitness[best_idx] < best_fitness:
            best_fitness = fitness[best_idx]
            best_solution = positions[best_idx]

        # Whale Fall adjustment
        W_fall = whale_fall(itr, max_iter)
        step_size = (ub - lb) * np.exp(-0.1 * itr / max_iter)

        for i in range(pop_size):
            positions[i] = (W_fall * positions[i] +
                            np.random.rand() * (best_solution - positions[i]) +
                            step_size)

    return best_fitness, best_solution


import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D



def compute_cost(theta0, theta1, X, y):
    m = len(X)
    predictions = theta0 + theta1 * X
    return (1.0 / (2 * m)) * np.sum((predictions - y) ** 2)


def plot_cost_surface(X, y, save_path='cost_surface.png'):
    # grid for theta0 and theta1
    theta0_vals = np.linspace(-3, 6, 100)
    theta1_vals = np.linspace(-1, 3, 100)
    J_vals = np.zeros((len(theta0_vals), len(theta1_vals)))

    # compute cost for each combination
    for i, t0 in enumerate(theta0_vals):
        for j, t1 in enumerate(theta1_vals):
            J_vals[i, j] = compute_cost(t0, t1, X, y)

    T0, T1 = np.meshgrid(theta0_vals, theta1_vals)

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1, projection='3d')
    ax.plot_surface(T0, T1, J_vals.T, cmap='viridis', edgecolor='none', alpha=0.9)
    ax.set_xlabel('theta0')
    ax.set_ylabel('theta1')
    ax.set_zlabel('Cost J')
    ax.set_title('Cost Function Surface')

    ax2 = fig.add_subplot(1, 2, 2)
    cs = ax2.contour(theta0_vals, theta1_vals, J_vals.T, levels=30, cmap='viridis')
    ax2.set_xlabel('theta0')
    ax2.set_ylabel('theta1')
    ax2.set_title('Cost Function Contours')
    fig.colorbar(cs, ax=ax2)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved cost surface image to: {os.path.abspath(save_path)}")


if __name__ == '__main__':
    # simple linear dataset (y = 1 + 1*x with small noise)
    X = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([2.1, 2.9, 4.2, 4.8, 6.1], dtype=float)

    plot_cost_surface(X, y, save_path='cost_surface.png')

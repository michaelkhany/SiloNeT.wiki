# Belief Propagation for Offline Localization

## Introduction
This page describes an **offline localization approach** based on **belief propagation**, a probabilistic method for estimating unknown positions using distance measurements from known reference points. This technique is particularly effective in **sensor networks, robotics, and autonomous vehicle tracking**, where exact locations are initially unknown and must be inferred from noisy measurements.

## Overview of Belief Propagation in Localization
Belief propagation is a probabilistic inference technique used in graphical models, such as **Markov random fields**, to estimate unknown variables by propagating known information through a network. In the context of localization, it updates position probabilities based on **measured distances** from known nodes, refining estimates iteratively.

## Key Components
### 1. Grid-Based Representation
- The environment is represented as a **2D grid**, where each cell has an initial uniform probability (belief).
- The function `initialize_belief_grid()` generates a structured belief grid over a predefined **area size**.

### 2. Propagation of Distance Constraints
- Known positions are stored in `known_positions`, and unknown nodes are inferred based on **pairwise distance constraints** provided in `distances`.
- Using **Euclidean distance**, the algorithm constructs a distance map for each unknown node relative to known neighbors.

### 3. Bayesian Update via Gaussian Probability
- The likelihood of a grid point being the actual position of an unknown node is computed using a **Gaussian distribution**, centered at the expected distance from a known node with standard deviation `noise_std`.
- The probability density function (PDF) of the normal distribution (`norm.pdf`) assigns higher belief values to grid points near the expected distances, refining the position estimates.

### 4. Normalization and Maximum Likelihood Estimation
- After computing the belief updates, normalization is applied to ensure that the belief values remain in a valid probabilistic range.
- The estimated position for each unknown node corresponds to the **grid cell with the highest belief value**, indicating the most likely location.

## Mathematical Formulation
Given a known node $\( x_i \)$ at position $\( p_i \)$, and an unknown node $\( x_j \)$ at position $\( p_j \)$, with a measured distance $\( d_{ij} \)$, the belief at any grid point $\( p \)$ is updated using:
$$\[
B(p) = B(p) \cdot \mathcal{N}(||p - p_i||; d_{ij}, \sigma^2)
\]$$
where:
- $\( B(p) \)$ is the belief at grid point $\( p \)$,
- $\( ||p - p_i|| \)$ is the Euclidean distance between $\( p \)$ and the known node,
- $\( \mathcal{N}(x; \mu, \sigma^2) \)$ is the normal distribution centered at $\( d_{ij} \)$ with variance $\( \sigma^2 \)$ (measurement noise).

The belief is normalized at each step:
$$\[
B(p) \leftarrow \frac{B(p)}{\max(B(p))}
\]$$
to maintain probability consistency.

## Pseudocode Representation
The belief propagation process implemented in the provided code can be summarized as follows:

```python
# Input: known_positions, distances, grid_size, area_size, noise_std
# Output: estimated_positions

def belief_propagation(known_positions, distances):
    estimated_positions = {}
    
    for node in unknown_nodes:
        grid_x, grid_y, belief = initialize_belief_grid()
        
        for neighbor in known_positions:
            dist_map = compute_distance_map(grid_x, grid_y, known_positions[neighbor])
            belief *= gaussian_prob(dist_map, distances[(node, neighbor)], noise_std)
        
        belief /= np.max(belief)  # Normalize belief
        max_idx = np.unravel_index(np.argmax(belief), belief.shape)
        estimated_positions[node] = np.array([grid_x[max_idx], grid_y[max_idx]])
    
    return estimated_positions
```

## Applications and Extensions
- **Sensor Networks:** Infers node positions based on limited GPS references.
- **Autonomous Navigation:** Provides location estimates for robots in **GNSS-denied** environments.
- **Swarm Intelligence:** Aids in collective localization of moving agents.

## Conclusion
Belief propagation provides a robust probabilistic framework for **offline localization**, enabling position estimation in noisy environments. The Gaussian-based belief updates effectively integrate uncertainty into the localization process, ensuring reliable estimates. This method can be extended by incorporating **multiple sensor modalities, adaptive grid resolution, and temporal filtering** (e.g., Kalman or Particle Filters) for enhanced performance.
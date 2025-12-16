import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="EM-Numerix", layout="wide")

st.title("⚡ EM-Numerix: Numerical Techniques in Electromagnetics Lab")
st.caption("Finite Difference • EM Fields • Optimization • Visualization")

# -------------------- Sidebar Controls --------------------
st.sidebar.header("Simulation Parameters")

grid_size = st.sidebar.slider("Grid Size", 20, 100, 50)
iterations = st.sidebar.slider("FDM Iterations", 100, 5000, 1000)

top_v = st.sidebar.number_input("Top Boundary Voltage (V)", value=100.0)
bottom_v = st.sidebar.number_input("Bottom Boundary Voltage (V)", value=0.0)
left_v = st.sidebar.number_input("Left Boundary Voltage (V)", value=0.0)
right_v = st.sidebar.number_input("Right Boundary Voltage (V)", value=0.0)

run = st.sidebar.button("Run Simulation")

# -------------------- Laplace Solver --------------------
def solve_laplace(n, iters, boundaries):
    V = np.zeros((n, n))
    V[0, :] = boundaries[0]
    V[-1, :] = boundaries[1]
    V[:, 0] = boundaries[2]
    V[:, -1] = boundaries[3]

    for _ in range(iters):
        V[1:-1, 1:-1] = 0.25 * (
            V[:-2, 1:-1] +
            V[2:, 1:-1] +
            V[1:-1, :-2] +
            V[1:-1, 2:]
        )
    return V

# -------------------- PSO Optimization --------------------
def pso_optimize(field):
    particles = np.random.rand(20, 2) * field.shape[0]
    velocities = np.zeros_like(particles)
    best_pos = particles.copy()
    best_val = np.full(20, np.inf)

    global_best = None
    global_best_val = np.inf

    for _ in range(50):
        for i, p in enumerate(particles):
            x, y = int(p[0]), int(p[1])
            val = field[x % field.shape[0], y % field.shape[1]]

            if val < best_val[i]:
                best_val[i] = val
                best_pos[i] = p

            if val < global_best_val:
                global_best_val = val
                global_best = p

        velocities = 0.5 * velocities + 0.8 * (best_pos - particles)
        particles += velocities

    return global_best

# -------------------- Run Simulation --------------------
if run:
    V = solve_laplace(
        grid_size,
        iterations,
        [top_v, bottom_v, left_v, right_v]
    )

    Ex, Ey = np.gradient(-V)
    E_mag = np.sqrt(Ex**2 + Ey**2)

    best_point = pso_optimize(E_mag)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Electric Potential Distribution")
        fig1, ax1 = plt.subplots()
        im1 = ax1.imshow(V, cmap="plasma")
        plt.colorbar(im1, ax=ax1)
        ax1.set_title("Potential (V)")
        st.pyplot(fig1)

    with col2:
        st.subheader("Electric Field Magnitude")
        fig2, ax2 = plt.subplots()
        im2 = ax2.imshow(E_mag, cmap="inferno")
        plt.colorbar(im2, ax=ax2)
        ax2.scatter(best_point[1], best_point[0], c='cyan', s=50)
        ax2.set_title("||E|| with PSO Optimized Point")
        st.pyplot(fig2)

    st.success("Simulation Complete! ⚡")

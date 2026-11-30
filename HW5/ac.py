from basic_packages import *
import pickle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt
from scipy.sparse.linalg import factorized
import time
from scipy.sparse import eye
from scipy.sparse.linalg import factorized
from svgpathtools import svg2paths

def make_grid(a, b, N):
    lnspc = np.linspace(a, b, N+1)
    return np.row_stack((lnspc, lnspc))

def set_seed(seed=50):
    np.random.seed(seed)

def make_random_grid(grid, epsilon):
    Ny, Nx = len(grid[1]), len(grid[0])
    u = epsilon * np.random.randn(Ny, Nx)
    return u - np.mean(u)

def flatten_ph(ph):
    ph_flat = ph.ravel(order='C')
    return ph_flat


def get_index(i, j, N):
    assert 0 <= i <= N
    assert 0 <= j <= N
    return i*(N+1) + j


def populate_A(A, N):
    for i in range(N+1):
        for j in range(N+1):
            k = get_index(i, j, N)
            A[k, k] = -4

            # Vertical neighbors
            if i > 0:
                A[k, get_index(i-1, j, N)] = 2 if i == N else 1
            if i < N:
                A[k, get_index(i+1, j, N)] = 2 if i == 0 else 1

            # Horizontal neighbors
            if j > 0:
                A[k, get_index(i, j-1, N)] = 2 if j == N else 1
            if j < N:
                A[k, get_index(i, j+1, N)] = 2 if j == 0 else 1

    return A


def make_A(N, h):
    A = sp.sparse.lil_matrix(((N+1)**2, (N+1)**2))
    A = populate_A(A, N)
    return A.tocsr() / h**2

def make_IAInv(A, dt, ep):
    return factorized(np.eye(A.shape[0]) - dt * ep**2 * A)

def ac(N, h, t_0, t_end, ph_0, ep, num_steps):
    dt = (t_end - t_0) / num_steps
    ph = ph_0.copy()
    A = make_A(N, h)
    IAInv = make_IAInv(A, dt, ep)
    numcoeff = np.exp(dt)
    dencoeff = np.exp(2*dt) - 1
    ph_vals = [ph.copy()]    
    print(f"Starting ac for {num_steps} steps.")
    for n in range(num_steps):
        ph_star = IAInv(ph)
        ph = (numcoeff * ph_star) / np.sqrt(1 + dencoeff * ph_star**2)
        ph_vals.append(ph.copy())
        if (n+1) % (num_steps // 50) == 0:
            print(f"Step {n+1}/{num_steps} completed.")
    print(f"Completed ac for {num_steps} steps.")
    return ph, ph_vals

def ac_conserved(N, h, t_0, t_end, ph_0, ep, num_steps):
    dt = (t_end - t_0) / num_steps
    ph = ph_0.copy()
    A = make_A(N, h)
    IAInv = make_IAInv(A, dt, ep)
    numcoeff = np.exp(dt)
    dencoeff = np.exp(2*dt) - 1
    ph_vals = [ph.copy()]    
    print(f"Starting ac for {num_steps} steps.")
    for n in range(num_steps):
        ph_star = IAInv(ph)
        ph_ststar = (numcoeff * ph_star) / np.sqrt(1 + dencoeff * ph_star**2)
        sqrt_F = np.abs(ph_ststar**2 - 1)/2
        be = (1/dt) * np.sum(ph_0 - ph_ststar)/np.sum(sqrt_F)
        ph = ph_ststar + dt * be * sqrt_F
        ph_vals.append(ph.copy())
        if (n+1) % (num_steps // 50) == 0:
            print(f"Step {n+1}/{num_steps} completed.")
    print(f"Completed ac for {num_steps} steps.")
    return ph, ph_vals

def sample_and_compact(x, y, N):
    assert x.shape == y.shape, "x and y must have the same shape"
    assert N > 0, "N must be positive"
    assert N <= len(x), "N must be less than or equal to the length of x and y"
    indices = np.linspace(0, len(x)-1, N, dtype=int)
    x_sampled = x[indices]
    y_sampled = y[indices]
    return np.array([x_sampled, y_sampled])

def delta_a(x, y, a):
    exp_term = np.exp(-(x**2 + y**2)/(2 * a**2))
    return exp_term / (2 * np.pi * a**2)

def make_blaster_ph(grid, x_ib, sigma):
    X, Y = np.meshgrid(grid[0], grid[1])
    ph = -1 * np.ones_like(X)

    for k in range(x_ib.shape[1]):
        ph += 2 * delta_a(
            X - x_ib[0, k],
            Y - x_ib[1, k],
            sigma
        )

    # Normalize to [-1, 1]
    ph = 2 * ph / np.max(ph) - 1

    return ph.ravel(order='C')

###############################################

t_end = 50 #Given in HW pdf
a = 0
b = 1
N = 100 # possible we can change this.
dx = (b - a) / N
dy = dx
ep = dx
num_steps = [500, 1000, 2000, 4000, 10000, 50000]
dt = [t_end / n for n in num_steps]
Scaling_Factor = 0.15
N_ib = 250

################################################

set_seed()
grid = make_grid(a, b, N)
# ph_0 = make_random_grid(x, ep)
# show_grid(ph_0, a, b, cmap=mines_cmap_div, title="Random Grid")
# # save_grid_fig(ph_0, a, b, cmap=mines_cmap_div, filename="random_grid", title="Random $\Phi$", x_label="x", y_label="y")

# ph, ph_vals = ac(N, dx, 0, t_end, flatten_ph(ph_0), ep, num_steps[3])
# ph = ph.reshape((N+1, N+1))

# show_grid(ph, a, b, cmap=mines_cmap_div, title="Final Grid")
# int_vals = [np.sum(ph_val) * dx * dy for ph_val in ph_vals]

# # save_grid_2ax_grid_plot(
# #     grid=ph.reshape((N+1, N+1)),
# #     x=[np.linspace(0, t_end, len(int_vals))],
# #     y=[int_vals],
# #     a=0, b=1,
# #     cmap=mines_cmap_div,
# #     colors=dark_blue,
# #     filename='problem_1_plot.pdf',
# #     title=[rf"Final $\phi$ at t={t_end}", r"Total Mass over Time"],
# #     linewidth=3,
# #     x_label='Time',
# #     y_label='Total Mass',
# #     show=True,
# #     grid_x_label='x',
# #     grid_y_label='y',
# #     x_major_spacing=5,
# #     y_major_spacing=0.05
# # )

# ph, ph_vals = ac_conserved(N, dx, 0, t_end, flatten_ph(ph_0), ep, num_steps[3])
# ph = ph.reshape((N+1, N+1))

# show_grid(ph, a, b, cmap=mines_cmap_div, title="Final Grid (Conserved)")
# int_vals = [np.sum(ph_val) * dx * dy for ph_val in ph_vals]
# show_grid(ph, a, b, cmap=mines_cmap_div, title="Final Grid (Conserved)")
# save_grid_2ax_grid_plot(
#     grid=ph.reshape((N+1, N+1)),
#     x=[np.linspace(0, t_end, len(int_vals))],
#     y=[int_vals],
#     a=0, b=1,
#     cmap=mines_cmap_div,
#     colors=dark_blue,
#     filename='problem_2_plot.pdf',
#     title=[rf"Final $\phi$ at t={t_end}", r"Total Mass over Time"],
#     linewidth=1,
#     x_label='Time',
#     y_label='Total Mass',
#     show=True,
#     grid_x_label='x',
#     grid_y_label='y',
#     x_major_spacing=5,
#     y_major_spacing=1e-17,
#     y_extent = (-1e-16, 1e-16)
# )

paths, attributes = svg2paths("colorado-mines.svg")

path = paths[0]

theta = np.linspace(0, 1, 500, endpoint=False)
points = np.array([path.point(ti) for ti in theta])

x = points.real
y = points.imag

current_min = min(np.min(x), np.min(y))
current_max = max(np.max(x), np.max(y))

desired_min = Scaling_Factor
desired_max = (1 - Scaling_Factor)

scale = (desired_max - desired_min) / (current_max - current_min)
x_scaled = desired_min + (x - current_min) * scale
y_scaled = desired_min + (y - current_min) * scale


x_ib = sample_and_compact(x_scaled, y_scaled, N_ib)

ph_0 = make_blaster_ph(grid, x_ib, sigma=2*dx)
show_grid(ph_0.reshape((N+1, N+1)), a, b, cmap=mines_cmap_div, title="Initial Blaster Grid")
save_grid_fig(ph_0.reshape((N+1, N+1)), a, b, cmap=mines_cmap_div, filename='initial_blaster_grid', title="Initial Blaster Grid", x_label='x', y_label='y')


ph, ph_vals = ac_conserved(N, dx, 0, t_end, ph_0, ep, num_steps[3])
ph = ph.reshape((N+1, N+1))
show_grid(ph, a, b, cmap=mines_cmap_div, title="Final Blaster Grid (Conserved)")
save_grid_fig(ph.reshape((N+1, N+1)), a, b, cmap=mines_cmap_div, filename='final_blaster_grid', title="Final Blaster Grid (Conserved)", x_label='x', y_label='y')

from matplotlib.animation import FuncAnimation, PillowWriter

# def animate_ph(ph_vals, N, dt, fps=20, stride=1,
#                cmap=mines_cmap_div, filename=None):

#     fig, ax = plt.subplots(figsize=(6, 6))

#     im = ax.imshow(
#         ph_vals[0].reshape((N+1, N+1)),
#         origin='lower',
#         extent=[0, 1, 0, 1],
#         cmap=cmap,
#         vmin=-1, vmax=1
#     )

#     fig.colorbar(im, ax=ax, label=r'$\phi$')
#     ax.set_xlabel('$x$')
#     ax.set_ylabel('$y$')

#     title = ax.set_title('Time: 0.00')

#     def update(n):
#         title.set_text(f'Time: {n*dt:.2f}')
#         im.set_data(ph_vals[n].reshape((N+1, N+1)))
#         return im, title

#     ani = FuncAnimation(
#         fig, update,
#         frames=range(0, len(ph_vals), stride),
#         interval=1000/fps,
#         blit=False,
#         repeat=True
#     )
#     if filename is not None:
#         print(f"Starting GIF export: {filename}", flush=True)

#     def progress(i, total):
#         if i % max(1, total // 20) == 0 or i == total - 1:
#             print(f"Rendering: {i+1}/{total} frames "
#                   f"({100*(i+1)/total:.1f}%)", flush=True)

#     ani.save(
#         filename,
#         writer=PillowWriter(fps=fps),
#         dpi=80,
#         progress_callback=progress
#     )

#     print("GIF successfully saved!", flush=True)

#     print("Displaying animation...", flush=True)
#     plt.show()

#     return ani

# ani = animate_ph(
#     ph_vals, N, dt[3],
#     fps=30,
#     stride=30,
#     filename='blaster.gif',
# )



# ani.save('blaster.gif', writer=PillowWriter(fps=30))

# ###END OF CODE, WAIT FOR INPUT### ---------------
input("Press Enter to close all figures and continue...")

plt.close('all')
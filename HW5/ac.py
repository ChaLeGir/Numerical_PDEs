from basic_packages import *
import pickle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt
from scipy.sparse.linalg import factorized
import time
from scipy.sparse import eye
from scipy.sparse.linalg import factorized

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


###############################################

t_end = 50 #Given in HW pdf
a = 0
b = 1
N = 50 # possible we can change this.
dx = (b - a) / N
dy = dx
ep = dx
num_steps = [500, 1000, 2000, 4000, 10000, 50000]
dt = [t_end / n for n in num_steps]

################################################

set_seed()
x = make_grid(a, b, N)
ph_0 = make_random_grid(x, ep)
show_grid(ph_0, a, b, cmap=mines_cmap_div, title="Random Grid")
# save_grid_fig(ph_0, a, b, cmap=mines_cmap_div, filename="random_grid", title="Random $\Phi$", x_label="x", y_label="y")

ph, ph_vals = ac(N, dx, 0, t_end, flatten_ph(ph_0), ep, num_steps[3])
ph = ph.reshape((N+1, N+1))

show_grid(ph, a, b, cmap=mines_cmap_div, title="Final Grid")
int_vals = [np.sum(ph_val) * dx * dy for ph_val in ph_vals]

# save_grid_2ax_grid_plot(
#     grid=ph.reshape((N+1, N+1)),
#     x=[np.linspace(0, t_end, len(int_vals))],
#     y=[int_vals],
#     a=0, b=1,
#     cmap=mines_cmap_div,
#     colors=dark_blue,
#     filename='problem_1_plot.pdf',
#     title=[rf"Final $\phi$ at t={t_end}", r"Total Mass over Time"],
#     linewidth=3,
#     x_label='Time',
#     y_label='Total Mass',
#     show=True,
#     grid_x_label='x',
#     grid_y_label='y',
#     x_major_spacing=5,
#     y_major_spacing=0.05
# )

ph, ph_vals = ac_conserved(N, dx, 0, t_end, flatten_ph(ph_0), ep, num_steps[3])
ph = ph.reshape((N+1, N+1))

show_grid(ph, a, b, cmap=mines_cmap_div, title="Final Grid (Conserved)")
int_vals = [np.sum(ph_val) * dx * dy for ph_val in ph_vals]
show_grid(ph, a, b, cmap=mines_cmap_div, title="Final Grid (Conserved)")

# ###END OF CODE, WAIT FOR INPUT### ---------------
input("Press Enter to close all figures and continue...")

plt.close('all')
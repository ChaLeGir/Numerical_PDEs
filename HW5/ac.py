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

def interior_ph(ph):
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

###############################################

t_end = 50 #Given in HW pdf
a = 0
b = 1
N = 50 # possible we can change this.
dx = (b - a) / N
dy = dx
ep = dx

################################################

set_seed()
x = make_grid(a, b, N)
ph_0 = make_random_grid(x, ep)
show_grid(ph_0, a, b, cmap=mines_cmap_div, title="Random Grid")





###END OF CODE, WAIT FOR INPUT### ---------------
input("Press Enter to close all figures and continue...")

plt.close('all')
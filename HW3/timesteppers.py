from basic_packages import *
import pickle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt
from scipy.sparse.linalg import factorized
import time
from scipy.sparse import eye
from scipy.sparse.linalg import factorized

def u(x ,t):
    return np.cos(10*t) * np.sin(x[0]) * np.sin(x[1])

def f(x,t):
    return (-10 * np.sin(10*t) + 2 * np.cos(10*t)) * np.sin(x[0]) * np.sin(x[1])

def u_t(x,t):
    return -10 * np.sin(10*t) * np.sin(x[0]) * np.sin(x[1])

N_vals = [64, 128]

#Reskin of HW0 Finite difference code. 
#Except this time we will put everything inside defined functions for ease of use.

def make_grid(a, b, N):
    lnspc = np.linspace(a, b, N+1)
    return np.row_stack((lnspc, lnspc))

def get_interior_index(i, j, N):    
    assert 1 <= i < N
    assert 1 <= j < N
    return (i-1)*(N-1) + (j-1)

def get_boundary_index(i, j, N):
    assert i == 0 or i == N or j == 0 or j == N, "Point is not on the boundary"
    if i == 0:
        return j  # Top boundary
    if i == N:
        return N + j + 1  # Bottom boundary
    if j == 0:
        return 2*N + i + 1 # Left boundary
    if j == N:
        return 3*N + i # Right boundary

def populate_A(A, N):
    for i in range(1, N):
        for j in range(1, N):
            A[get_interior_index(i, j, N), get_interior_index(i, j, N)] = -4    #Self-reference term
            if i > 1:
                A[get_interior_index(i, j, N), get_interior_index(i-1, j, N)] = 1 #Above neighbor compressed to row-major order
            if i < N-1:
                A[get_interior_index(i, j, N), get_interior_index(i+1, j, N)] = 1 #Below neighbor compressed to row-major order
            if j > 1:
                A[get_interior_index(i, j, N), get_interior_index(i, j-1, N)] = 1 #Left neighbor compressed to row-major order
            if j < N-1:
                A[get_interior_index(i, j, N), get_interior_index(i, j+1, N)] = 1 #Right neighbor compressed to row-major order
    return A

def populate_B_bd(B_bd, N):
    for i in range(1, N):
        for j in range(1, N):
            if i == 1:
                B_bd[(i-1)*(N-1) + (j-1), get_boundary_index(i-1, j, N)] = 1 #Top boundary compressed to row-major order. Note that the index of the boundary matrix is offset from the interior point matrix. 
            if i == N-1:
                B_bd[(i-1)*(N-1) + (j-1), get_boundary_index(i+1, j, N)] = 1 #Bottom boundary compressed to row-major order.
            if j == 1:
                B_bd[(i-1)*(N-1) + (j-1), get_boundary_index(i, j-1, N)] = 1 #Left boundary compressed to row-major order.
            if j == N-1:
                B_bd[(i-1)*(N-1) + (j-1), get_boundary_index(i, j+1, N)] = 1 #Right boundary compressed to row-major order.
    return B_bd

def make_A(N, h):
    A = sp.sparse.lil_matrix(((N-1)**2, (N-1)**2))
    A = populate_A(A, N)
    return A.tocsr() * (1/h**2)

def make_B_bd(N, h):
    B_bd = sp.sparse.lil_matrix(((N-1)**2, 4*N))
    B_bd = populate_B_bd(B_bd, N)
    return B_bd.tocsr() * (1/h**2)

def make_u_bd(N, u, x):
    u_bd = np.zeros(4*N)
    for i in range(N+1):
        for j in range(N+1):
            if i == 0 or i == N or j == 0 or j == N:
                u_bd[get_boundary_index(i, j, N)] = u((x[0][i], x[1][j]))
    return u_bd

def make_f_vec(N, f, x):
    f_vec = np.zeros((N-1)**2)
    for i in range(1, N):
        for j in range(1, N):
            f_vec[get_interior_index(i, j, N)] = f((x[0][i], x[1][j]))
    return f_vec

def make_rhs(f_vec, B_bd, u_bd):
    return f_vec - B_bd @ u_bd

def full_system(N, a, b, u, f):
    h = (b-a) / N
    x = make_grid(a, b, N)
    A = make_A(N, h)
    B_bd = make_B_bd(N, h)
    u_bd = make_u_bd(N, u, x)
    f_vec = make_f_vec(N, f, x)
    b = make_rhs(f_vec, B_bd, u_bd)
    u_approx = sp.sparse.linalg.spsolve(A, b)
    return u_approx


def get_boundary_values(x):
    X, Y = np.meshgrid(x[0], x[1], indexing='ij')

    # Extract all four edges
    boundary_mask = np.zeros(X.shape, dtype=bool)
    boundary_mask[[0, -1], :] = True
    boundary_mask[:, [0, -1]] = True

    # Return coordinates in your preferred (2, M) format
    x_boundary = np.array([X[boundary_mask], Y[boundary_mask]])
    return x_boundary

def get_exact(N, a, b, u):
    x = make_grid(a, b, N)
    u_exact = np.zeros((N-1)**2)
    for i in range(1, N):
        for j in range(1, N):
            u_exact[get_interior_index(i, j, N)] = u((x[0][i], x[1][j]))
    return u_exact

def wrap_func_t(u, t):
    return lambda x: u(x, t)

def wrap_func_t(u, t):
    return lambda x: u(x, t)

N_test_index = 0
N = N_vals[N_test_index]
a = 0
b = 2*np.pi

A = make_A(N, (b-a)/N)
B_bd = make_B_bd(N, (b-a)/N)

print(f"Test N: {N}, and test A Should have shape {(N-1)**2, (N-1)**2}")
print(f"Actual shape of A: {A.shape}")
print(f"B_bd Should have shape {(N-1)**2, 4*N}")
print(f"Actual shape of B_bd: {B_bd.shape}")

time_test_val = np.pi / 40
u_test = get_exact(N, a, b, wrap_func_t(u, time_test_val))
steps = 50


###FRWRD EULER CODE WORKS###--------------------------


def fwd_euler(N, dt, A, a, b, x, u, f, t_0, t_end, num_steps, do_we_print=False):
    t = t_0
    u_int = np.ravel(get_exact(N, a, b, wrap_func_t(u, t)))

    # Interior coordinates, ordered consistently with u_int
    X, Y = np.meshgrid(x[0][1:-1], x[1][1:-1], indexing="ij")
    spatial_f = (np.sin(X) * np.sin(Y)).ravel()

    for i in range(num_steps):
        forcing = (-10*np.sin(10*t) + 2*np.cos(10*t)) * spatial_f
        u_int = u_int + dt * (A @ u_int + forcing)
        if do_we_print:
            print(f"Step {i+1}/{num_steps}, t = {t}, u_int_norm = {np.linalg.norm(u_int)}")
        t += dt
        if np.linalg.norm(u_int) > 1e10:
            print(f"Solution blowing up at step {i+1}, t = {t}")
            break
    return u_int, t

###BACKWARD EULER WORKS###-----------------------------------


def make_IAInv(A, dt):
    return factorized(np.eye(A.shape[0]) - dt * A)


def backward_euler(N, B_bd, IAInv, a, b, x, u, f, t_0, t_end, num_steps, do_we_print=False):
    dt = (t_end - t_0) / num_steps
    t = t_0
    u_int = np.ravel(get_exact(N, a, b, wrap_func_t(u, t_0)))

    # Precompute the spatial component of the forcing
    X, Y = np.meshgrid(x[0][1:-1], x[1][1:-1], indexing="ij")
    spatial_f = (np.sin(X) * np.sin(Y)).ravel()

    for i in range(num_steps):
        t_next = t_0 + (i + 1) * dt

        forcing = (
            -10 * np.sin(10 * t_next)
            + 2 * np.cos(10 * t_next)
        ) * spatial_f

        rhs = u_int + dt * forcing
        u_int = IAInv(rhs)

        if do_we_print:
            print(f"Step {i+1}/{num_steps}, t = {t_next}, u_int_norm = {np.linalg.norm(u_int)}")

    return u_int, t_end

###Crank-Nicolson WORKS###-----------------------------------

def make_IAInv_CN(A, dt):
    return factorized(
        (eye(A.shape[0], format="csc") - 0.5 * dt * A).tocsc()
    )

def crank_nicolson(N, B_bd, A, IAInv_CN, a, b, x, u, f, t_0, t_end, num_steps, do_we_print=False):
    dt = (t_end - t_0) / num_steps
    u_int = np.ravel(get_exact(N, a, b, wrap_func_t(u, t_0)))

    # Precompute the spatial component of the forcing
    X, Y = np.meshgrid(x[0][1:-1], x[1][1:-1], indexing="ij")
    spatial_f = (np.sin(X) * np.sin(Y)).ravel()

    for i in range(num_steps):
        t = t_0 + i * dt
        t_next = t_0 + (i + 1) * dt

        # Forcing at current and next timestep
        forcing_0 = (
            -10 * np.sin(10 * t)
            + 2 * np.cos(10 * t)
        ) * spatial_f

        forcing_1 = (
            -10 * np.sin(10 * t_next)
            + 2 * np.cos(10 * t_next)
        ) * spatial_f

        rhs = u_int + 0.5 * dt * (
            A @ u_int + forcing_0 + forcing_1
        )

        u_int = IAInv_CN(rhs)
        if do_we_print:
            print(f"Step {i+1}/{num_steps}, t = {t_next}, u_int_norm = {np.linalg.norm(u_int)}")
    return u_int, t

###Runge-Kutta 2 WORKS###--------------------------------------------

def rk2(N, dt, A, a, b, x, u, f, t_0, t_end, num_steps, do_we_print=False):
    dt = (t_end - t_0) / num_steps
    t = t_0
    u_int = get_exact(N, a, b, wrap_func_t(u, t_0))
    X, Y = np.meshgrid(x[0][1:-1], x[1][1:-1], indexing="ij")
    spatial_f = (np.sin(X) * np.sin(Y)).ravel()

    for i in range(num_steps):
        t_half = t + 0.5 * dt

        forcing_0 = (
            -10*np.sin(10*t) + 2*np.cos(10*t)
        ) * spatial_f

        forcing_half = (
            -10*np.sin(10*t_half) + 2*np.cos(10*t_half)
        ) * spatial_f

        k1 = A @ u_int + forcing_0
        u_half = u_int + 0.5 * dt * k1

        k2 = A @ u_half + forcing_half
        u_int = u_int + dt * k2

        if do_we_print:
            print(f"Step {i+1}/{num_steps}, t = {t}, u_int norm = {np.linalg.norm(u_int)}")

        t += dt
    return u_int, t

###BDF2 WORKS###-----------------------------------------------------

def make_IAInv_BDF2(A, dt):
    return factorized(
        (3*eye(A.shape[0], format="csc") - 2*dt*A).tocsc()
    )


def bdf2(N, B_bd, A, IAInv_BDF2, IAInv_CN, a, b, x, u, f, t_0, t_end, num_steps, do_we_print=False):
    dt = (t_end - t_0) / num_steps
    t = t_0
    u_prev = get_exact(N, a, b, wrap_func_t(u, t_0))
    u_int = crank_nicolson(N, B_bd, A, IAInv_CN, a, b, x, u, f, t_0, t_0 + dt, 1, do_we_print=do_we_print)[0]
    t += dt
    X, Y = np.meshgrid(x[0][1:-1], x[1][1:-1], indexing="ij")
    spatial_f = (np.sin(X) * np.sin(Y)).ravel()

    for i in range(1, num_steps):
        t_next = t + dt
        forcing = (-10 * np.sin(10 * t_next) + 2 * np.cos(10 * t_next)) * spatial_f
        u_next = IAInv_BDF2(4*u_int - u_prev + 2*dt*forcing)
        if do_we_print:
            print(f"Step {i+1}/{num_steps}, t = {t}, u_int norm = {np.linalg.norm(u_int)}")
        u_prev = u_int
        u_int = u_next
        t += dt
    return u_int, t

###Make Plots to Prove Each Method Works for Writeup###-------------------------------

t_test = np.pi / 40
steps_test = 50
N_test = 50
dt = t_test / steps_test
h = (b - a) / N_test
A = make_A(N_test, h)
B_bd = make_B_bd(N_test, h)
x = make_grid(a, b, N_test)
u_test = wrap_func_t(u, t_test)
u_test_exact = get_exact(N_test, a, b, u_test)

IAInv_test = make_IAInv(A, dt)
IAInv_CN_test = make_IAInv_CN(A, dt)
IAInv_BDF2_test = make_IAInv_BDF2(A, dt)

fe_test_err = fwd_euler(N_test, dt, A, a, b, x, u, f, 0, t_test, steps_test)[0] - u_test_exact
be_test_err = backward_euler(N_test, B_bd, IAInv_test, a, b, x, u, f, 0, t_test, steps_test)[0] - u_test_exact
cn_test_err = crank_nicolson(N_test, B_bd, A, IAInv_CN_test, a, b, x, u, f, 0, t_test, steps_test)[0] - u_test_exact
rk2_test_err = rk2(N_test, dt, A, a, b, x, u, f, 0, t_test, steps_test)[0] - u_test_exact
bdf2_test_err = bdf2(N_test, B_bd, A, IAInv_BDF2_test, IAInv_CN_test, a, b, x, u, f, 0, t_test, steps_test)[0] - u_test_exact

data = [
    u_test_exact,
    fe_test_err,
    be_test_err,
    cn_test_err,
    rk2_test_err,
    bdf2_test_err
]

names = [
    "Exact Solution",
    "FE Error",
    "BE Error",
    "CN Error",
    "RK2 Error",
    "BDF2 Error"
]

from mpl_toolkits.axes_grid1 import make_axes_locatable

fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for i, ax_i in enumerate(ax.flat):
    graph_cmap = mines_cmap_div if i == 0 else mines_cmap_vel_v

    im = ax_i.imshow(data[i].reshape((N_test-1, N_test-1)), cmap=graph_cmap)
    divider = make_axes_locatable(ax_i)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(im, cax=cax)
    ax_i.set_title(names[i])
    if i != 0:
        cbar.set_ticks([np.min(data[i]), 0, np.max(data[i])])
        cbar.ax.set_yticklabels([f"{np.min(data[i]):.1e}", "0", f"{np.max(data[i]):.2e}"])
    else:
        nearest_tenth = round(np.max(data[i]) - 0.1, 1)
        cbar.set_ticks([-1 * nearest_tenth, 0,  nearest_tenth])
        cbar.ax.set_yticklabels([f"{-nearest_tenth}","0",  f"{nearest_tenth}"])

plt.tight_layout()
plt.show(block=False)
plt.savefig("working_confirmation.pdf")

###Problem 2###------------------------------------------


# t_end = 2*np.pi
# u_end = wrap_func_t(u, t_end)
# u_end_exact = get_exact(N, a, b, u_end)
# plt.figure(figsize=(8, 6))
# plt.imshow(u_end_exact.reshape((N-1, N-1)), extent=(a, b, a, b), origin='lower')
# plt.colorbar()
# plt.title(f"Exact Solution at t = 2$\pi$")
# plt.show(block=False)

# num_steps_list_cond = np.round(np.geomspace(3000, 20000, num=10)).astype(int)
# num_steps_list = np.round(np.geomspace(50, 5000, num=10)).astype(int)

# num_steps_list_cond_128 = np.round(np.geomspace(10000, 50000, num=10)).astype(int)
# num_steps_list_128 = np.round(np.geomspace(50, 15000, num=10)).astype(int)
# N = N_vals[0]
# x = make_grid(a, b, N)

# u_approx_vals_fe = []
# u_approx_vals_be = []
# u_approx_vals_cn = []
# u_approx_vals_rk2 = []
# u_approx_vals_bdf2 = []


# print("Starting computations for problem 2...")


# print(f"Time steps to be used for FE: {num_steps_list_cond}")

# for num_steps in num_steps_list_cond:
#     dt = (t_end - 0) / num_steps
#     u_approx_vals_fe.append(fwd_euler(N, dt, A, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for FE")
#     u_approx_vals_rk2.append(rk2(N, dt, A, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for RK2")


# print(f"Time steps to be used for BE, CN, RK2, BDF2: {num_steps_list}")
# for num_steps in num_steps_list:
#     dt = (t_end - 0) / num_steps
#     IAInv = make_IAInv(A, dt)
#     IAInv_CN = make_IAInv_CN(A, dt)
#     IAInv_BDF2 = make_IAInv_BDF2(A, dt)

#     u_approx_vals_be.append(backward_euler(N, B_bd, IAInv, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for BE")

#     u_approx_vals_cn.append(crank_nicolson(N, B_bd, A, IAInv_CN, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for CN")

#     u_approx_vals_bdf2.append(bdf2(N, B_bd, A, IAInv_BDF2, IAInv_CN, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for BDF2")

# with open("problem_2_results.pkl", "wb") as file:
#     pickle.dump({
#         "u_approx_vals_fe": u_approx_vals_fe,
#         "u_approx_vals_be": u_approx_vals_be,
#         "u_approx_vals_cn": u_approx_vals_cn,
#         "u_approx_vals_rk2": u_approx_vals_rk2,
#         "u_approx_vals_bdf2": u_approx_vals_bdf2
#     }, file)
# with open("problem_2_results.pkl", "rb") as file:
#     data = pickle.load(file)
# print("Loaded problem 2 results from pickle:")

# u_end_exact = get_exact(N, a, b, u_end)

# with open("exact_solution.pkl", "wb") as file:
#     pickle.dump({
#         "u_end_exact": u_end_exact
#     }, file)
# with open("exact_solution.pkl", "rb") as file:
#     data = pickle.load(file)
    

# with open("timestep_prms.pkl", "wb") as file:
#     pickle.dump({
#         "num_steps_list_cond": num_steps_list_cond,
#         "num_steps_list": num_steps_list,
#         "num_steps_list_cond_128": num_steps_list_cond_128,
#         "num_steps_list_128": num_steps_list_128,
#         "N_vals": N_vals,
#         "t_end": t_end,
#         "a": a,
#         "b": b
#     }, file)
# with open("timestep_prms.pkl", "rb") as file:
#     data = pickle.load(file)
# print("Loaded timestep parameters from pickle:")
# print(data)

# N = 128
# x = make_grid(a, b, N)
# h = (b - a) / N
# A = make_A(N, h)
# B_bd = make_B_bd(N, h)

# u_approx_vals_fe = []
# u_approx_vals_be = []
# u_approx_vals_cn = []
# u_approx_vals_rk2 = []
# u_approx_vals_bdf2 = []

# for num_steps in num_steps_list_cond_128:
#     dt = (t_end - 0) / num_steps
#     u_approx_vals_fe.append(fwd_euler(N, dt, A, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for FE")
#     u_approx_vals_rk2.append(rk2(N, dt, A, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for RK2")


# print(f"Time steps to be used for BE, CN, RK2, BDF2: {num_steps_list_128}")
# for num_steps in num_steps_list_128:
#     dt = (t_end - 0) / num_steps
#     IAInv = make_IAInv(A, dt)
#     IAInv_CN = make_IAInv_CN(A, dt)
#     IAInv_BDF2 = make_IAInv_BDF2(A, dt)

#     u_approx_vals_be.append(backward_euler(N, B_bd, IAInv, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for BE")

#     u_approx_vals_cn.append(crank_nicolson(N, B_bd, A, IAInv_CN, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for CN")

#     u_approx_vals_bdf2.append(bdf2(N, B_bd, A, IAInv_BDF2, IAInv_CN, a, b, x, u, f, 0, t_end, num_steps)[0])
#     print(f"Completed num_steps = {num_steps} for BDF2")

# with open("problem_2_results_128.pkl", "wb") as file:
#     pickle.dump({
#         "u_approx_vals_fe": u_approx_vals_fe,
#         "u_approx_vals_be": u_approx_vals_be,
#         "u_approx_vals_cn": u_approx_vals_cn,
#         "u_approx_vals_rk2": u_approx_vals_rk2,
#         "u_approx_vals_bdf2": u_approx_vals_bdf2
#     }, file)
# with open("problem_2_results_128.pkl", "rb") as file:
#     data = pickle.load(file)
# print("Loaded problem 2 results from pickle:")
# print(data)

# u_end_exact = get_exact(N, a, b, u_end)

# with open("exact_solution_128.pkl", "wb") as file:
#     pickle.dump({
#         "u_end_exact": u_end_exact
#     }, file)
# with open("exact_solution_128.pkl", "rb") as file:
#     data = pickle.load(file)

###Problem 3###----------------------------------------------

# fe_errors_success = [[], []]
# fe_num_steps = [[], []]
# be_errors_success = [[], []]
# be_num_steps = [[], []]
# cn_errors_success = [[], []]
# cn_num_steps = [[], []]
# rk2_errors_success = [[], []]
# rk2_num_steps = [[], []]
# bdf2_errors_success = [[], []]
# bdf2_num_steps = [[], []]

# error_tol_vals = [5e-2, 1e-3, 5e-6]
# comp_time_tol = 50

# t_end = 2*np.pi
# u_end = wrap_func_t(u, t_end)

# for i, N in enumerate(N_vals):
#     print(f"N: {N}")
#     x = make_grid(a, b, N)
#     u_end_exact = get_exact(N, a, b, u_end)
#     u_end_norm = np.linalg.norm(u_end_exact)
#     steps_fe = 2000
#     steps_be = 50
#     steps_cn = 50
#     steps_rk2 = 2000
#     steps_bdf2 = 50
#     h = (b - a) / N
#     A = make_A(N, h)
#     B_bd = make_B_bd(N, h)


#     for j, error_tol in enumerate(error_tol_vals):
#         error = 1
#         last_error = np.inf
#         time_elapsed = 0
#         num_steps = fe_num_steps[i][-1] if fe_num_steps[i] else steps_fe
#         start = True
#         #Forward Euler
#         needs_trying = True
#         if j > 0 and not fe_errors_success[i][j-1]:
#             needs_trying = False
#         while needs_trying and time_elapsed < comp_time_tol and (np.isnan(error) or error > error_tol_vals[j]):
#             if not start:
#                 num_steps = np.round(num_steps * 1.41).astype(int)
#             start = False
#             dt = t_end / num_steps
#             start_time = time.perf_counter()
#             u_approx = fwd_euler(N, dt, A, a, b, x, u, f, 0, t_end, num_steps)[0]
#             end_time = time.perf_counter()
#             time_elapsed = end_time - start_time
#             last_error = error
#             error = min(1, np.linalg.norm(u_approx - u_end_exact)/u_end_norm)
#             print(f"Num steps: {num_steps}, Error: {error}")
#             print(f"Last Error: {last_error}, Current Error: {error}")
#         fe_num_steps[i].append(num_steps)
#         fe_errors_success[i].append(error <= error_tol)
#         print(f"Finished Forward Euler for N = {N}, error_tol = {error_tol}. Num steps: {fe_num_steps[i][j]}, Error Success: {fe_errors_success[i][j]}")

        
#         error = 1
#         time_elapsed = 0
#         num_steps = be_num_steps[i][-1] if be_num_steps[i] else steps_be
#         start = True
#         last_error = np.inf
#         # #Backward Euler
#         needs_trying = True
#         if j > 0 and not be_errors_success[i][j-1]:
#             needs_trying = False
#         while needs_trying and time_elapsed < comp_time_tol and (np.isnan(error) or error > error_tol_vals[j]):
#                 if not start:
#                     num_steps = np.round(num_steps * 1.41).astype(int)
#                 start = False
#                 print("Trying Backward Euler with error_tol =", error_tol, "and num_steps =", num_steps)
#                 dt = t_end / num_steps
#                 IAInv = make_IAInv(A, dt)
#                 start_time = time.perf_counter()
#                 u_approx = backward_euler(N, B_bd, IAInv, a, b, x, u, f, 0, t_end, num_steps)[0]
#                 end_time = time.perf_counter()
#                 error = np.linalg.norm(u_approx - u_end_exact)/u_end_norm
#                 last_error = error
#                 time_elapsed = end_time - start_time
#                 print(f"Num steps: {num_steps}, Error: {error}, Time: {time_elapsed}")
#         be_num_steps[i].append(num_steps)
#         be_errors_success[i].append(error <= error_tol)
#         print(f"Finished Backward Euler for N = {N}, error_tol = {error_tol}. Num steps: {be_num_steps[i][j]}, Error Success: {be_errors_success[i][j]}")


#         error = 1
#         last_error = np.inf
#         time_elapsed = 0
#         num_steps = cn_num_steps[i][-1] if cn_num_steps[i] else steps_cn
#         start = True
#         # #Crank-Nicolson
#         needs_trying = True
#         if j > 0 and not cn_errors_success[i][j-1]:
#             needs_trying = False
#         while needs_trying and time_elapsed < comp_time_tol and (np.isnan(error) or error > error_tol_vals[j]):
#             if not start:
#                 num_steps = np.round(num_steps * 1.41).astype(int)
#             start = False
#             print("Trying Crank-Nicolson with error_tol =", error_tol, "and num_steps =", num_steps)
#             dt = t_end / num_steps
#             IAInv_CN = make_IAInv_CN(A, dt)
#             start_time = time.perf_counter()
#             u_approx = crank_nicolson(N, B_bd, A, IAInv_CN, a, b, x, u, f, 0, t_end, num_steps)[0]
#             end_time = time.perf_counter()
#             error = np.linalg.norm(u_approx - u_end_exact)/u_end_norm
#             last_error = error
#             time_elapsed = end_time - start_time
#             print(f"Num steps: {num_steps}, Error: {error}, Time: {time_elapsed}")
#         cn_num_steps[i].append(num_steps)
#         cn_errors_success[i].append(error <= error_tol)
#         print(f"Finished Crank-Nicolson for N = {N}, error_tol = {error_tol}. Num steps: {cn_num_steps[i][j]}, Error Success: {cn_errors_success[i][j]}")


#         error = 1
#         last_error = np.inf
#         time_elapsed = 0
#         num_steps = rk2_num_steps[i][-1] if rk2_num_steps[i] else steps_rk2
#         start = True
#         needs_trying = True
#         if j > 0 and not rk2_errors_success[i][j-1]:
#             needs_trying = False
#         while needs_trying and time_elapsed < comp_time_tol and (np.isnan(error) or error > error_tol_vals[j]):
#             if not start:
#                 num_steps = np.round(num_steps * 1.41).astype(int)
#             start = False
#             print("Trying RK2 with error_tol =", error_tol, "and num_steps =", num_steps)
#             dt = t_end / num_steps
#             start_time = time.perf_counter()
#             u_approx = rk2(N, dt, A, a, b, x, u, f, 0, t_end, num_steps)[0]
#             end_time = time.perf_counter()
#             error = np.linalg.norm(u_approx - u_end_exact)/u_end_norm
#             last_error = error
#             time_elapsed = end_time - start_time
#             print(f"Num steps: {num_steps}, Error: {error}, Time: {time_elapsed}")
#         rk2_num_steps[i].append(num_steps)
#         rk2_errors_success[i].append(error <= error_tol)
#         print(f"Finished RK2 for N = {N}, error_tol = {error_tol}. Num steps: {rk2_num_steps[i][j]}, Error Success: {rk2_errors_success[i][j]}")



#         error = 1
#         last_error = np.inf
#         time_elapsed = 0
#         num_steps = bdf2_num_steps[i][-1] if bdf2_num_steps[i] else steps_bdf2
#         start = True
#         needs_trying = True
#         if j > 0 and not bdf2_errors_success[i][j-1]:
#             needs_trying = False
#         while needs_trying and time_elapsed < comp_time_tol and (np.isnan(error) or error > error_tol_vals[j]):
#             if not start:
#                 num_steps = np.round(num_steps * 1.41).astype(int)
#             start = False
#             print("Trying BDF2 with error_tol =", error_tol, "and num_steps =", num_steps)
#             dt = t_end / num_steps
#             IAInv_CN = make_IAInv_CN(A, dt)
#             IAInv_BDF2 = make_IAInv_BDF2(A, dt)
#             start_time = time.perf_counter()
#             u_approx = bdf2(N, B_bd, A, IAInv_BDF2, IAInv_CN, a, b, x, u, f, 0, t_end, num_steps)[0]
#             end_time = time.perf_counter()
#             error = np.linalg.norm(u_approx - u_end_exact)/u_end_norm
#             last_error = error
#             time_elapsed = end_time - start_time
#             print(f"Num steps: {num_steps}, Error: {error}, Time: {time_elapsed}")
#         bdf2_num_steps[i].append(num_steps)
#         bdf2_errors_success[i].append(error <= error_tol)
#         print(f"Finished BDF2 for N = {N}, error_tol = {error_tol}. Num steps: {bdf2_num_steps[i][j]}, Error Success: {bdf2_errors_success[i][j]}")

# with open("timesteppers_p3_results.pkl", "wb") as f:
#     pickle.dump({
#         "fe_errors_success": fe_errors_success,
#         "be_errors_success": be_errors_success,
#         "cn_errors_success": cn_errors_success,
#         "rk2_errors_success": rk2_errors_success,
#         "bdf2_errors_success": bdf2_errors_success,
#         "fe_num_steps": fe_num_steps,
#         "be_num_steps": be_num_steps,
#         "cn_num_steps": cn_num_steps,
#         "rk2_num_steps": rk2_num_steps,
#         "bdf2_num_steps": bdf2_num_steps
#     }, f)
# with open("timesteppers_p3_results.pkl", "rb") as f:
#     results = pickle.load(f)
# print(results)



###END OF CODE, WAIT FOR INPUT### ---------------
input("Press Enter to close all figures and continue...")

plt.close('all')
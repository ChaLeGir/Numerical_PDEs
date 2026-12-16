from basic_packages import *

print("Basic Package Imported")

rpm_condition_names = ["Idle", "Cruise", "Highway", "Hard_Acceleration"]
P_t_avg = 90000
P_t_amp = 10000
needle_condition_names = ["Closed", "Half", "Mostly_Open", "Open"]

#params

#params

# Fluid properties and gravity
rho_f = 740
g = 9.81
rho_0 = 1.2 
lam = 1.4

# Fuel passage geometry
del_h_f = 2e-2
L = 6e-2
L_nj = 1.5e-2
L_mj = 5e-3
D_mj = 1e-3
L_fp = 4e-2
D_fp = 4e-3

# Needle and slide geometry
r_nj_closed = 2.5e-4
r_nj_open = 1.0e-3
x_min = 0.5e-2
x_max = 3.2e-2

# Fuel resistance parameters
C_d = 0.61
f = 0.03

# Pressure parameters
P_t_avg = 9.00e4
P_0 = 1.01e5
P_c = 1.07e4

# Slide dynamics
m = 2e-1
k = 70
A_d = 1.7e-4

# Dashpot dynamics
h_d_0 = 3.5e-2
A_g = 7e-4
C_D_d = 0.61
A_b = 1e-6

N_vals = np.array([1000, 3000, 4500, 6000])
om = np.pi * N_vals / 60

A_mj = np.pi * (D_mj/2)**2
A_fp = np.pi * (D_fp/2)**2
I_0 = L_mj/A_mj + L_fp/A_fp

print(f"I_0 = {I_0}")

R_0 = 1/(2*rho_f) * (f*(L_mj/(D_mj * A_mj**2) + L_fp/(D_fp * A_fp**2)) + 1/(C_d**2 * A_mj ** 2))

print(f"R_0 = {R_0}")

R_1 = f * L_nj / (4 * rho_f * np.pi**2)
print(f"R_1 = {R_1}")

R_2 = 1 / (2 * rho_f * np.pi**2 * C_d**2)
print(f"R_2 = {R_2}")

r_nj_half = 6.25e-4
r_nj_m_open = 8.75e-4

I_f_closed = I_0 + L_nj / (3.14159 * r_nj_closed**2)
I_f_half = I_0 + L_nj / (3.14159 * r_nj_half**2)
I_f_m_open = I_0 + L_nj / (3.14159 * r_nj_m_open**2)
I_f_open = I_0 + L_nj / (3.14159 * r_nj_open**2)

print(f"I_f_closed = {I_f_closed}")
print(f"I_f_half = {I_f_half}")
print(f"I_f_m_open = {I_f_m_open}")
print(f"I_f_open = {I_f_open}")

I_f = np.array([I_f_closed, I_f_half, I_f_m_open, I_f_open])

R_f_closed = R_0 + R_1/(r_nj_closed ** 5) + R_2/(r_nj_closed ** 4)
R_f_half = R_0 + R_1/(r_nj_half ** 5) + R_2/(r_nj_half ** 4)
R_f_m_open = R_0 + R_1/(r_nj_m_open ** 5) + R_2/(r_nj_m_open ** 4)
R_f_open = R_0 + R_1/(r_nj_open ** 5) + R_2/(r_nj_open ** 4)

print(f"R_f_closed = {R_f_closed}")
print(f"R_f_half = {R_f_half}")
print(f"R_f_m_open = {R_f_m_open}")
print(f"R_f_open = {R_f_open}")

R_f = np.array([R_f_closed, R_f_half, R_f_m_open, R_f_open])

P_0 = 1.01e5
P_t_bar = 9e4
P_t_l = rho_f * g * (L - del_h_f)

P_c = P_0 - P_t_bar - P_t_l

Q_c = np.sqrt(P_c / R_f)
T_c = I_f / np.sqrt(R_f * P_c)

print(f"P_c = {P_c}")

print(f"Q_c_closed = {Q_c[0]}")
print(f"Q_c_half = {Q_c[1]}")
print(f"Q_c_m_open = {Q_c[2]}")
print(f"Q_c_open = {Q_c[3]}")

print(f"T_c_closed = {T_c[0]}")
print(f"T_c_half = {T_c[1]}")
print(f"T_c_m_open = {T_c[2]}")
print(f"T_c_open = {T_c[3]}")

alph = 1e4
eps = alph/P_c

print(f"eps = {eps}")

Omega_vals = [[], [], [], []]

for i, N in enumerate(N_vals):
    Omega_vals[i] = np.pi * N * T_c / 60
    print(f"Omega for N={N}:")
    print(f"{needle_condition_names[0]}: {Omega_vals[i][0]}")
    print(f"{needle_condition_names[1]}: {Omega_vals[i][1]}")
    print(f"{needle_condition_names[2]}: {Omega_vals[i][2]}")
    print(f"{needle_condition_names[3]}: {Omega_vals[i][3]}")

def bdf2_quad(dt, epsilon, Omega, q_n, q_n_minus_1, t_n_plus_1):
    a = 2 * dt
    b = 3
    c = q_n_minus_1 - 4 * q_n + 2 * dt * (epsilon * np.sin(Omega * t_n_plus_1) - 1)
    return -2 * c / (b + np.sqrt(b**2 - 4*a*c))

def be_quad(dt, epsilon, Omega, q_0, t_1):
    a_be = dt
    b_be = 1
    c_be = -q_0 + dt * (epsilon * np.sin(Omega * t_1) - 1)
    return -2 * c_be / (b_be + np.sqrt(b_be**2 - 4*a_be*c_be))

n_vals = [10, 50, 250, 1000, 10000, 100000]

# #####################Test Cases

t_hat_final_test = 5
start_q_hat_test = 0.5

tci = 3 #Test case index
tcirpm = 2 #Should not matter in test case.
test_epsilon = 0
test_Omega = Omega_vals[tcirpm][tci]

q_hat_approx_vals = []
q_hat_analytical_vals = []

for n in n_vals:
    step = 0
    dt = t_hat_final_test / n
    q_hat_approx = [start_q_hat_test]
    q_hat_analytical = [start_q_hat_test]
    q_hat_n = be_quad(dt, test_epsilon, test_Omega, q_hat_approx[0], dt)
    step += 1
    q_hat_approx.append(q_hat_n)
    q_hat_analytical.append((start_q_hat_test + np.tanh(dt * step))/ (1 + start_q_hat_test * np.tanh(dt * step)))
    while step < n:
        q_hat_n_plus_1 = bdf2_quad(dt, test_epsilon, test_Omega, q_hat_approx[-1], q_hat_approx[-2], dt * (step + 1))
        q_hat_approx.append(q_hat_n_plus_1)
        step += 1
        if (20 * step) // n > (20 * (step - 1)) // n:
            print(f"Progress: {100 * step / n:.1f}%")
        q_hat_analytical.append((start_q_hat_test + np.tanh(dt * step))/ (1 + start_q_hat_test * np.tanh(dt * step)))
        
    q_hat_approx_vals.append(q_hat_approx)
    q_hat_analytical_vals.append(q_hat_analytical)

plot_n = n_vals[5]
t_hat_vals_plot = np.linspace(0, t_hat_final_test, plot_n + 1)

show_plot([t_hat_vals_plot, t_hat_vals_plot], 
          [q_hat_analytical_vals[5],
           q_hat_approx_vals[5]], 
           colors=['black', blaster_blue], 
           linewidth=[2, 3],
           show=True,
           x_label=r'$\hat{t}$',
            y_label=r'$\hat{q}$',
            title='Numerical Verification',
            marker=['o', 'o'],
            n_markers=[10, 10],
            markersize = [10, 20],
            markeredgewidth = [1, 3],
            markerfacecolor=['black', 'none'],
            labels=['Analytical', 'BDF2'],
            filename='numerical_verification.pdf'
            )

err = [np.linalg.norm(np.array(q_hat_analytical_vals[i]) - np.array(q_hat_approx_vals[i]))/np.linalg.norm(np.array(q_hat_analytical_vals[i])) for i in range(len(n_vals))]
dt_vals = [t_hat_final_test / n for n in n_vals]
oh_2 = [dt**2 for dt in dt_vals]

show_plot_loglog([dt_vals, dt_vals], [err, oh_2], show=True,
                 x_label=r'$\Delta \hat{t}$',
                 y_label='Relative Error',
                 labels=['Error', 'Second Order Convergence'],
                 linewidth=[4,2],
                 colors=[colorado_red, 'black'],
                 marker=['o', None],
                 linestyle=['-', '--'],
                 markersize=[10, 20],
                 title = 'Error Plot',
                filename ='error_plot.pdf'
                 )


#############################3FIXED x CASES


n = n_vals[5]

start_q_hat = 1

t_end = 0.12

q_hat_oscillate_vals = [[], [], [], []]
pressure_vals = [
    [], [], [], []
]
q_qs_vals = [[], [], [], []]

def forcing_pressure(P_t_avg, P_t_amp, t, N):
    return P_t_avg + P_t_amp * np.sin(np.pi * N * t / 60)

for needle_case in range(4):
    t_hat_end = t_end / T_c[needle_case]
    dt_hat = t_hat_end / n
    dt_hat_vals = np.linspace(0, t_hat_end, n + 1)
    for N, Omega, i in zip(N_vals, Omega_vals, range(len(N_vals))):
        print(f"Needle case: {needle_case}, N: {N}, Omega: {Omega}")
        print(f"Getting actual forcing pressure values")
        pressure_vals[i].append(forcing_pressure(
        P_t_avg, P_t_amp,
        dt_hat_vals * T_c[needle_case], N
        ))
        q_qs = np.sqrt((P_0 - np.array(pressure_vals[i][-1]) - P_t_l) / R_f[needle_case])
        q_qs_vals[i].append(q_qs)

        step = 0
        q_hat_approx = [start_q_hat]
        q_hat_n = be_quad(dt_hat, eps, Omega[needle_case], q_hat_approx[0], dt_hat)
        step += 1
        q_hat_approx.append(q_hat_n)
        while step < n:
            q_hat_n_plus_1 = bdf2_quad(dt_hat, eps, Omega[needle_case], q_hat_approx[-1], q_hat_approx[-2],  dt_hat * (step+1))
            q_hat_approx.append(q_hat_n_plus_1)
            step += 1
            if (20 * step) // n > (20 * (step - 1)) // n:
                print(f"Progress: {100 * step / n:.1f}%")
        q_hat_oscillate_vals[i].append(q_hat_approx)


print(f"q_hat_oscillate_vals shape: {np.array(q_hat_oscillate_vals).shape}")

q_oscillate_vals = np.array(q_hat_oscillate_vals) * Q_c[None, :, None]

t_vals = np.linspace(0, t_end, n + 1)

for j in range(4):
    for i in range(4):
        show_plot_twin(
    x=[t_vals, t_vals, t_vals],
    y_left=[pressure_vals[j][i] / 1000],
    y_right=[q_oscillate_vals[j][i] * 1000, q_qs_vals[j][i] * 1000],
    colors=['black', blaster_blue, light_blue],
    linewidth=[1.5, 2, 2],
    linestyle=['--', '-', '-'],
    labels=['Throat Pressure', 'Fuel Mass Flow', 'Quasi-Steady Fuel Mass Flow'],
    x_label=r'$t$ (s)',
    y_left_label=r'$P_t$ (kPa)',
    y_right_label=r'$q$ (g/s)',
    title=f"Fuel Flow Response for {needle_condition_names[i]}, {rpm_condition_names[j]}".replace("_", " "),
    x_extent=(0, t_end),
    show=True,
    filename=f'fuel_flow_response_{needle_condition_names[i]}_{rpm_condition_names[j]}.pdf'
)

# Dynamic slide ##############################

#air mass flow

def A_t_x(x, r_t):
    x = np.clip(x, 0, 2*r_t)
    return (r_t**2 * np.arccos((r_t-x)/r_t)
            - (r_t-x)*np.sqrt(2*r_t*x-x**2))

r_t = 0.016

def dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t):
    eps = (P_0 - P_t) / P_0
    Phi = 1 - 3*eps / (4*lam)

    return C_D_t * A_t * Phi * np.sqrt(
        2*rho_0*(P_0-P_t))

C_D_t = 0.85

#initial values
N_0 = N_vals[0]
x_0 = x_min
v_0 = 0
z_0 = 0
P_t_0 = P_t_avg + P_t_amp * np.sin(np.pi * N_0 * 0 / 60)
dot_P_t_0 = P_t_amp * np.pi * N_0 / 60
w_0 = v_0 + dot_P_t_0 / (lam * P_t_0) * (x_0 - h_d_0)
q_0 = 0
A_t_0 = A_t_x(x_0, r_t)
dot_m_a_0 = dot_m_a(A_t_0, P_t_0, P_0, rho_0, lam, C_D_t)


def delta_P_t(P_0, P_t, t, rho_f, g, L, del_h_f):
    return P_0 - P_t(t) - rho_f * g * (L - del_h_f)

def P_t_t_steady(t, P_t_avg, P_t_amp, N):
    return P_t_avg + P_t_amp * np.sin(np.pi * N * t / 60)

def dot_P_t_t_steady(t, P_t_amp, N):
    return P_t_amp * np.pi * N / 60 * np.cos(np.pi * N * t / 60)

def dot_dot_P_t_steady(t, P_t_amp, N):
    omega = np.pi * N / 60
    return -P_t_amp * omega**2 * np.sin(omega*t)

###Example implementation
# P_t_case = lambda t: P_t_t_steady(t, P_t_avg, P_t_amp, N)
# delta_P_t(P_0, P_t_t_case, t, rho_f, g, L, del_h_f)


def rho_t_t(P_t, P_0, rho_0, lam):
    return rho_0 * (P_t / P_0) ** (1 / lam)

kappa = A_g**3 / (2 * C_D_d **2 * A_b **2)

def w(v, h_d_0, x, lam, P_t, dot_P_t):
    return v - (h_d_0 - x) / (lam * P_t) * dot_P_t

def r_nj_x(x, x_max, x_min, r_nj_open, r_nj_closed):
    return r_nj_closed + (r_nj_open - r_nj_closed) / (x_max - x_min) * (x - x_min)

def I_f_x(I_0, L_nj, r_nj):
    return I_0 + L_nj / (np.pi * r_nj ** 2)

def R_f_x(R_0, R_1, R_2, r_nj):
    return R_0 + R_1 / r_nj ** 5 + R_2 / r_nj ** 4

def be_slide(dt, u, A, dot_A, 
             P_0, P_t, A_d, m, k, x_min, 
             x_max, h_d_0, kappa, rho_t):
    x_n = u[1]
    v_n = u[2]
    w_n = u[4]
    
    B = 1 + dt*A + dt**2*dot_A

    C = w_n - v_n + dt*dot_A*(x_n - h_d_0)

    D = (m*v_n + dt*((P_0-P_t)*A_d
         - k*(x_n-x_min))) / (m+k*dt**2)

    E = dt*kappa*rho_t / (m+k*dt**2)

    F = B*E
    G = B*D + C

    assert F>= 0, "Reduce timestep."

    w_next = 2*G / (1 + np.sqrt(1 + 4*F*abs(G)))
    v_next = D - E*w_next*abs(w_next)
    x_next = x_n + dt*v_next

    if x_next < x_min:
        x_next = x_min
        v_next = max(0, v_next)
        w_next = v_next + A*(x_next - h_d_0)

    elif x_next > x_max:
        x_next = x_max
        v_next = min(0, v_next)
        w_next = v_next + A*(x_next - h_d_0)

    return x_next, v_next, w_next

def be_fuel(dt, z_n, delta_P, R_f, I_f):
    a = dt * R_f / I_f**2
    b = 1
    c = -z_n - dt*delta_P

    return -2*c / (b + np.sqrt(b**2 - 4*a*c))

#First P(t) case solve

u_vals = [np.array([P_t_0, x_0, v_0, z_0, w_0, q_0, dot_m_a_0])]
P_t_t_case = lambda t: P_t_t_steady(t, P_t_avg, P_t_amp, N_0)
dot_P_t_t_case = lambda t: dot_P_t_t_steady(t, P_t_amp, N_0)
dot_dot_P_t_t_case = lambda t: dot_dot_P_t_steady(t, P_t_amp, N_0)

n_steps = 100000
t_end = 2
dt = t_end / n_steps

print(m, k, A_d, x_min, x_max)
# Expected: 0.2, 70, 5e-5, 0.005, 0.032

print(f"m = {m}")
print(f"k = {k}")
print(f"A_d = {A_d}")
print(f"dt = {dt}")
print(f"kappa = {kappa}")
print(f"P_0 = {P_0}")
print(f"P_t_avg = {P_t_avg}")
print(f"P_t_amp = {P_t_amp}")

print("Predicted equilibrium:",
      x_min + (P_0-P_t_avg)*A_d/k)

for i in range(n_steps):
    t_next = (i+1)*dt

    P_t = P_t_t_case(t_next)
    dot_P_t = dot_P_t_t_case(t_next)
    dot_dot_P_t = dot_dot_P_t_t_case(t_next)

    A = dot_P_t / (lam * P_t)
    dot_A = (dot_dot_P_t / P_t - (dot_P_t / P_t)**2) / lam

    rho_t = rho_0 * (P_t / P_0) ** (1 / lam)
    delta_P = P_0 - P_t - (rho_f * g * (L - del_h_f))

    x_next, v_next, w_next = be_slide(dt, u_vals[-1], A, dot_A,
                                      P_0, P_t, A_d, m, k, x_min,
                                      x_max, h_d_0, kappa, rho_t)

    r_nj = r_nj_x(x_next, x_max, x_min, r_nj_open,
                  r_nj_closed)
    
    I_f = I_f_x(I_0, L_nj, r_nj)
    R_f = R_f_x(R_0, R_1, R_2, r_nj)

    z_next = be_fuel(dt, u_vals[-1][3], delta_P, R_f, I_f)
    q_next = z_next/I_f

    A_t = A_t_x(x_next, r_t)
    dot_m_a_next = dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t)

    u_vals.append(np.array([P_t, x_next, v_next, z_next, w_next, q_next, dot_m_a_next]))

    if (20*(i+1))//n_steps > (20*i)//n_steps:
        print(f"Steady 1 Progress: {100*(i+1)/n_steps:.0f}%")

u_vals = np.array(u_vals)
t_vals = np.linspace(0, t_end, n_steps+1)

print("Initial state:", u_vals[0])
print("First timestep:", u_vals[1])
print("Minimum x:", np.min(u_vals[:, 1]))
print("Maximum x:", np.max(u_vals[:, 1]))
print("Final x:", u_vals[-1, 1])

P_t_vals = u_vals[:, 0]
x_vals = u_vals[:, 1]
q_vals = u_vals[:, 5]
dot_m_a_vals = u_vals[:, 6]


f = N_0 / 120   # Frequency of the engine in Hz (N_0 is in RPM)
window = round(1 / (f * dt))    # Number of timesteps in one engine cycle

def rolling_stats(y, window):
    r = pd.Series(y).rolling(window, center=True)

    return (
        r.min().to_numpy(),
        r.mean().to_numpy(),
        r.max().to_numpy()
    )

x_min_vals, x_avg_vals, x_max_vals = rolling_stats(
    x_vals * 1000, window
)

f_vals = np.full_like(t_vals, f)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[x_vals*1000, x_min_vals, x_avg_vals, x_max_vals],
    filename="steady_idle_slide.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Slide Position (mm)",
    labels=["Engine Frequency", r"Slide Position $x$", "Minimum", "Average", "Maximum"],
    title="Slide Position"
)

q_min_vals, q_avg_vals, q_max_vals = rolling_stats(
    q_vals * 1000, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[q_vals*1000, q_min_vals, q_avg_vals, q_max_vals],
    filename="steady_idle_flow.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Flow Rate (g/s)",
    labels=["Engine Frequency", r"Flow Rate $q$", "Minimum", "Average", "Maximum"],
    title="Flow Rate"
)

Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals = rolling_stats(
    dot_m_a_vals / q_vals, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[dot_m_a_vals / q_vals, Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals],
    filename="steady_idle_air_fuel.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Air-Fuel Ratio",
    labels=["Engine Frequency", r"Air-Fuel Ratio $\dot{m}_a/q$", "Minimum", "Average", "Maximum"],
    title="Air-Fuel Ratio",
    y_right_extent=[0, 100]
)

#initial values
N_0 = N_vals[1]
x_0 = x_min
v_0 = 0
z_0 = 0
P_t_0 = P_t_avg + P_t_amp * np.sin(np.pi * N_0 * 0 / 60)
dot_P_t_0 = P_t_amp * np.pi * N_0 / 60
w_0 = v_0 + dot_P_t_0 / (lam * P_t_0) * (x_0 - h_d_0)
q_0 = 0
A_t_0 = A_t_x(x_0, r_t)
dot_m_a_0 = dot_m_a(A_t_0, P_t_0, P_0, rho_0, lam, C_D_t)

u_vals = [np.array([P_t_0, x_0, v_0, z_0, w_0, q_0, dot_m_a_0])]
P_t_t_case = lambda t: P_t_t_steady(t, P_t_avg, P_t_amp, N_0)
dot_P_t_t_case = lambda t: dot_P_t_t_steady(t, P_t_amp, N_0)
dot_dot_P_t_t_case = lambda t: dot_dot_P_t_steady(t, P_t_amp, N_0)

n_steps = 100000
t_end = 2
dt = t_end / n_steps

print(m, k, A_d, x_min, x_max)
# Expected: 0.2, 70, 5e-5, 0.005, 0.032

print(f"m = {m}")
print(f"k = {k}")
print(f"A_d = {A_d}")
print(f"dt = {dt}")
print(f"kappa = {kappa}")
print(f"P_0 = {P_0}")
print(f"P_t_avg = {P_t_avg}")
print(f"P_t_amp = {P_t_amp}")

print("Predicted equilibrium:",
      x_min + (P_0-P_t_avg)*A_d/k)

for i in range(n_steps):
    t_next = (i+1)*dt

    P_t = P_t_t_case(t_next)
    dot_P_t = dot_P_t_t_case(t_next)
    dot_dot_P_t = dot_dot_P_t_t_case(t_next)

    A = dot_P_t / (lam * P_t)
    dot_A = (dot_dot_P_t / P_t - (dot_P_t / P_t)**2) / lam

    rho_t = rho_0 * (P_t / P_0) ** (1 / lam)
    delta_P = P_0 - P_t - (rho_f * g * (L - del_h_f))

    x_next, v_next, w_next = be_slide(dt, u_vals[-1], A, dot_A,
                                      P_0, P_t, A_d, m, k, x_min,
                                      x_max, h_d_0, kappa, rho_t)

    r_nj = r_nj_x(x_next, x_max, x_min, r_nj_open,
                  r_nj_closed)
    
    I_f = I_f_x(I_0, L_nj, r_nj)
    R_f = R_f_x(R_0, R_1, R_2, r_nj)

    z_next = be_fuel(dt, u_vals[-1][3], delta_P, R_f, I_f)
    q_next = z_next/I_f

    A_t = A_t_x(x_next, r_t)
    dot_m_a_next = dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t)

    u_vals.append(np.array([P_t, x_next, v_next, z_next, w_next, q_next, dot_m_a_next]))

    if (20*(i+1))//n_steps > (20*i)//n_steps:
        print(f"Steady 1 Progress: {100*(i+1)/n_steps:.0f}%")

u_vals = np.array(u_vals)
t_vals = np.linspace(0, t_end, n_steps+1)

print("Initial state:", u_vals[0])
print("First timestep:", u_vals[1])
print("Minimum x:", np.min(u_vals[:, 1]))
print("Maximum x:", np.max(u_vals[:, 1]))
print("Final x:", u_vals[-1, 1])

P_t_vals = u_vals[:, 0]
x_vals = u_vals[:, 1]
q_vals = u_vals[:, 5]
dot_m_a_vals = u_vals[:, 6]

f = N_0 / 120   # Frequency of the engine in Hz (N_0 is in RPM)
window = round(1 / (f * dt))    # Number of timesteps in one engine cycle

x_min_vals, x_avg_vals, x_max_vals = rolling_stats(
    x_vals * 1000, window
)

f_vals = np.full_like(t_vals, f)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[x_vals*1000, x_min_vals, x_avg_vals, x_max_vals],
    filename="steady_cruise_slide.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Slide Position (mm)",
    labels=["Engine Frequency", r"Slide Position $x$", "Minimum", "Average", "Maximum"],
    title="Slide Position"
)

q_min_vals, q_avg_vals, q_max_vals = rolling_stats(
    q_vals * 1000, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[q_vals*1000, q_min_vals, q_avg_vals, q_max_vals],
    filename="steady_cruise_flow.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Flow Rate (g/s)",
    labels=["Engine Frequency", r"Flow Rate $q$", "Minimum", "Average", "Maximum"],
    title="Flow Rate"
)

Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals = rolling_stats(
    dot_m_a_vals / q_vals, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[dot_m_a_vals / q_vals, Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals],
    filename="steady_cruise_air_fuel.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Air-Fuel Ratio",
    labels=["Engine Frequency", r"Air-Fuel Ratio $\dot{m}_a/q$", "Minimum", "Average", "Maximum"],
    title="Air-Fuel Ratio",
    y_right_extent=[0, 100]
)

#initial values
N_0 = N_vals[2]
x_0 = x_min
v_0 = 0
z_0 = 0
P_t_0 = P_t_avg + P_t_amp * np.sin(np.pi * N_0 * 0 / 60)
dot_P_t_0 = P_t_amp * np.pi * N_0 / 60
w_0 = v_0 + dot_P_t_0 / (lam * P_t_0) * (x_0 - h_d_0)
q_0 = 0
A_t_0 = A_t_x(x_0, r_t)
dot_m_a_0 = dot_m_a(A_t_0, P_t_0, P_0, rho_0, lam, C_D_t)

u_vals = [np.array([P_t_0, x_0, v_0, z_0, w_0, q_0, dot_m_a_0])]
P_t_t_case = lambda t: P_t_t_steady(t, P_t_avg, P_t_amp, N_0)
dot_P_t_t_case = lambda t: dot_P_t_t_steady(t, P_t_amp, N_0)
dot_dot_P_t_t_case = lambda t: dot_dot_P_t_steady(t, P_t_amp, N_0)

n_steps = 100000
t_end = 2
dt = t_end / n_steps

print(m, k, A_d, x_min, x_max)
# Expected: 0.2, 70, 5e-5, 0.005, 0.032

print(f"m = {m}")
print(f"k = {k}")
print(f"A_d = {A_d}")
print(f"dt = {dt}")
print(f"kappa = {kappa}")
print(f"P_0 = {P_0}")
print(f"P_t_avg = {P_t_avg}")
print(f"P_t_amp = {P_t_amp}")

print("Predicted equilibrium:",
      x_min + (P_0-P_t_avg)*A_d/k)

for i in range(n_steps):
    t_next = (i+1)*dt

    P_t = P_t_t_case(t_next)
    dot_P_t = dot_P_t_t_case(t_next)
    dot_dot_P_t = dot_dot_P_t_t_case(t_next)

    A = dot_P_t / (lam * P_t)
    dot_A = (dot_dot_P_t / P_t - (dot_P_t / P_t)**2) / lam

    rho_t = rho_0 * (P_t / P_0) ** (1 / lam)
    delta_P = P_0 - P_t - (rho_f * g * (L - del_h_f))

    x_next, v_next, w_next = be_slide(dt, u_vals[-1], A, dot_A,
                                      P_0, P_t, A_d, m, k, x_min,
                                      x_max, h_d_0, kappa, rho_t)

    r_nj = r_nj_x(x_next, x_max, x_min, r_nj_open,
                  r_nj_closed)
    
    I_f = I_f_x(I_0, L_nj, r_nj)
    R_f = R_f_x(R_0, R_1, R_2, r_nj)

    z_next = be_fuel(dt, u_vals[-1][3], delta_P, R_f, I_f)
    q_next = z_next/I_f

    A_t = A_t_x(x_next, r_t)
    dot_m_a_next = dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t)

    u_vals.append(np.array([P_t, x_next, v_next, z_next, w_next, q_next, dot_m_a_next]))

    if (20*(i+1))//n_steps > (20*i)//n_steps:
        print(f"Steady 1 Progress: {100*(i+1)/n_steps:.0f}%")

u_vals = np.array(u_vals)
t_vals = np.linspace(0, t_end, n_steps+1)

print("Initial state:", u_vals[0])
print("First timestep:", u_vals[1])
print("Minimum x:", np.min(u_vals[:, 1]))
print("Maximum x:", np.max(u_vals[:, 1]))
print("Final x:", u_vals[-1, 1])

P_t_vals = u_vals[:, 0]
x_vals = u_vals[:, 1]
q_vals = u_vals[:, 5]
dot_m_a_vals = u_vals[:, 6]

f = N_0 / 120   # Frequency of the engine in Hz (N_0 is in RPM)
window = round(1 / (f * dt))    # Number of timesteps in one engine cycle

x_min_vals, x_avg_vals, x_max_vals = rolling_stats(
    x_vals * 1000, window
)

f_vals = np.full_like(t_vals, f)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[x_vals*1000, x_min_vals, x_avg_vals, x_max_vals],
    filename="steady_highway_slide.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Slide Position (mm)",
    labels=["Engine Frequency", r"Slide Position $x$", "Minimum", "Average", "Maximum"],
    title="Slide Position"
)

q_min_vals, q_avg_vals, q_max_vals = rolling_stats(
    q_vals * 1000, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[q_vals*1000, q_min_vals, q_avg_vals, q_max_vals],
    filename="steady_highway_flow.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Flow Rate (g/s)",
    labels=["Engine Frequency", r"Flow Rate $q$", "Minimum", "Average", "Maximum"],
    title="Flow Rate"
)

Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals = rolling_stats(
    dot_m_a_vals / q_vals, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[dot_m_a_vals / q_vals, Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals],
    filename="steady_highway_air_fuel.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Air-Fuel Ratio",
    labels=["Engine Frequency", r"Air-Fuel Ratio $\dot{m}_a/q$", "Minimum", "Average", "Maximum"],
    title="Air-Fuel Ratio",
    y_right_extent=[0, 100]
)

#initial values
N_0 = N_vals[3]
x_0 = x_min
v_0 = 0
z_0 = 0
P_t_0 = P_t_avg + P_t_amp * np.sin(np.pi * N_0 * 0 / 60)
dot_P_t_0 = P_t_amp * np.pi * N_0 / 60
w_0 = v_0 + dot_P_t_0 / (lam * P_t_0) * (x_0 - h_d_0)
q_0 = 0
A_t_0 = A_t_x(x_0, r_t)
dot_m_a_0 = dot_m_a(A_t_0, P_t_0, P_0, rho_0, lam, C_D_t)

u_vals = [np.array([P_t_0, x_0, v_0, z_0, w_0, q_0, dot_m_a_0])]
P_t_t_case = lambda t: P_t_t_steady(t, P_t_avg, P_t_amp, N_0)
dot_P_t_t_case = lambda t: dot_P_t_t_steady(t, P_t_amp, N_0)
dot_dot_P_t_t_case = lambda t: dot_dot_P_t_steady(t, P_t_amp, N_0)

n_steps = 100000
t_end = 2
dt = t_end / n_steps

print(m, k, A_d, x_min, x_max)
# Expected: 0.2, 70, 5e-5, 0.005, 0.032

print(f"m = {m}")
print(f"k = {k}")
print(f"A_d = {A_d}")
print(f"dt = {dt}")
print(f"kappa = {kappa}")
print(f"P_0 = {P_0}")
print(f"P_t_avg = {P_t_avg}")
print(f"P_t_amp = {P_t_amp}")

print("Predicted equilibrium:",
      x_min + (P_0-P_t_avg)*A_d/k)

for i in range(n_steps):
    t_next = (i+1)*dt

    P_t = P_t_t_case(t_next)
    dot_P_t = dot_P_t_t_case(t_next)
    dot_dot_P_t = dot_dot_P_t_t_case(t_next)

    A = dot_P_t / (lam * P_t)
    dot_A = (dot_dot_P_t / P_t - (dot_P_t / P_t)**2) / lam

    rho_t = rho_0 * (P_t / P_0) ** (1 / lam)
    delta_P = P_0 - P_t - (rho_f * g * (L - del_h_f))

    x_next, v_next, w_next = be_slide(dt, u_vals[-1], A, dot_A,
                                      P_0, P_t, A_d, m, k, x_min,
                                      x_max, h_d_0, kappa, rho_t)

    r_nj = r_nj_x(x_next, x_max, x_min, r_nj_open,
                  r_nj_closed)
    
    I_f = I_f_x(I_0, L_nj, r_nj)
    R_f = R_f_x(R_0, R_1, R_2, r_nj)

    z_next = be_fuel(dt, u_vals[-1][3], delta_P, R_f, I_f)
    q_next = z_next/I_f

    A_t = A_t_x(x_next, r_t)
    dot_m_a_next = dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t)

    u_vals.append(np.array([P_t, x_next, v_next, z_next, w_next, q_next, dot_m_a_next]))

    if (20*(i+1))//n_steps > (20*i)//n_steps:
        print(f"Steady 1 Progress: {100*(i+1)/n_steps:.0f}%")

u_vals = np.array(u_vals)
t_vals = np.linspace(0, t_end, n_steps+1)

print("Initial state:", u_vals[0])
print("First timestep:", u_vals[1])
print("Minimum x:", np.min(u_vals[:, 1]))
print("Maximum x:", np.max(u_vals[:, 1]))
print("Final x:", u_vals[-1, 1])

P_t_vals = u_vals[:, 0]
x_vals = u_vals[:, 1]
q_vals = u_vals[:, 5]
dot_m_a_vals = u_vals[:, 6]

f = N_0 / 120   # Frequency of the engine in Hz (N_0 is in RPM)
window = round(1 / (f * dt))    # Number of timesteps in one engine cycle

x_min_vals, x_avg_vals, x_max_vals = rolling_stats(
    x_vals * 1000, window
)

f_vals = np.full_like(t_vals, f)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[x_vals*1000, x_min_vals, x_avg_vals, x_max_vals],
    filename="steady_hard_slide.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Slide Position (mm)",
    labels=["Engine Frequency", r"Slide Position $x$", "Minimum", "Average", "Maximum"],
    title="Slide Position"
)

q_min_vals, q_avg_vals, q_max_vals = rolling_stats(
    q_vals * 1000, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[q_vals*1000, q_min_vals, q_avg_vals, q_max_vals],
    filename="steady_hard_flow.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Flow Rate (g/s)",
    labels=["Engine Frequency", r"Flow Rate $q$", "Minimum", "Average", "Maximum"],
    title="Flow Rate"
)

Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals = rolling_stats(
    dot_m_a_vals / q_vals, window
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[dot_m_a_vals / q_vals, Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals],
    filename="steady_hard_air_fuel.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Air-Fuel Ratio",
    labels=["Engine Frequency", r"Air-Fuel Ratio $\dot{m}_a/q$", "Minimum", "Average", "Maximum"],
    title="Air-Fuel Ratio",
    y_right_extent=[0, 100]
)



#For revved engine case

from scipy.special import erf

def N_t_revved(t, N_0, max_N, t_c, sigma):
    del_N = max_N - N_0
    return N_0 + del_N * np.exp(-(t-t_c)**2/(2*sigma**2))

def phase_revved(t, N_0, max_N, t_c, sigma):
    del_N = max_N - N_0
    a = np.sqrt(2) * sigma
    integral = N_0*t + del_N*sigma*np.sqrt(np.pi/2) * (
        erf((t-t_c)/(a)) - erf((-t_c)/(a))
    )
    return np.pi/60 * integral

def P_t_t_revved(t, P_t_avg, P_t_amp, N_0, max_N, t_c, sigma):
    phase = phase_revved(t, N_0, max_N, t_c, sigma)
    return P_t_avg + P_t_amp * np.sin(phase)

def dot_P_t_revved(t, P_t_amp, N_0, max_N, t_c, sigma):
    phase = phase_revved(t, N_0, max_N, t_c, sigma)
    N = N_t_revved(t, N_0, max_N, t_c, sigma)
    return P_t_amp * np.pi * N / 60 * np.cos(phase)

def dot_N_t_revved(t, N_0, max_N, t_c, sigma):
    del_N = max_N - N_0
    return -del_N * (t-t_c)/sigma**2 * np.exp(
        -(t-t_c)**2/(2*sigma**2))

def dot_dot_P_t_revved(t, P_t_amp, N_0, max_N, t_c, sigma):
    phase = phase_revved(t, N_0, max_N, t_c, sigma)
    N = N_t_revved(t, N_0, max_N, t_c, sigma)
    dot_N = dot_N_t_revved(t, N_0, max_N, t_c, sigma)

    return P_t_amp * (
        np.pi * dot_N / 60 * np.cos(phase)
        - (np.pi * N / 60)**2 * np.sin(phase))


t_c = 1 #Time at peak revved engine frequency
sigma = 0.25 # Width of the Gaussian frequency change
min_N = N_vals[0]
max_N = N_vals[1]
P_t_t_case = lambda t: P_t_t_revved(t, P_t_avg, P_t_amp, min_N, max_N, t_c, sigma)
dot_P_t_t_case = lambda t: dot_P_t_revved(t, P_t_amp, min_N, max_N, t_c, sigma)
dot_dot_P_t_t_case = lambda t: dot_dot_P_t_revved(t, P_t_amp, min_N, max_N, t_c, sigma)
f_0 = N_t_revved(0, min_N, max_N, t_c, sigma) / 120
x_0 = x_min
v_0 = 0
z_0 = 0
P_t_0 = P_t_t_case(0)
dot_P_t_0 = dot_P_t_t_case(0)
w_0 = v_0 + dot_P_t_0 / (lam * P_t_0) * (x_0 - h_d_0)
q_0 = 0
A_t_0 = A_t_x(x_0, r_t)
dot_m_a_0 = dot_m_a(A_t_0, P_t_0, P_0, rho_0, lam, C_D_t)

u_vals = [np.array([P_t_0, x_0, v_0, z_0, w_0, q_0, dot_m_a_0, f_0])]

n_steps = 100000
t_end = 2
dt = t_end / n_steps

for i in range(n_steps):
    t_next = (i+1)*dt

    P_t = P_t_t_case(t_next)
    dot_P_t = dot_P_t_t_case(t_next)
    dot_dot_P_t = dot_dot_P_t_t_case(t_next)

    A = dot_P_t / (lam * P_t)
    dot_A = (dot_dot_P_t / P_t - (dot_P_t / P_t)**2) / lam

    rho_t = rho_0 * (P_t / P_0) ** (1 / lam)
    delta_P = P_0 - P_t - (rho_f * g * (L - del_h_f))

    x_next, v_next, w_next = be_slide(dt, u_vals[-1], A, dot_A,
                                      P_0, P_t, A_d, m, k, x_min,
                                      x_max, h_d_0, kappa, rho_t)

    r_nj = r_nj_x(x_next, x_max, x_min, r_nj_open,
                  r_nj_closed)
    
    I_f = I_f_x(I_0, L_nj, r_nj)
    R_f = R_f_x(R_0, R_1, R_2, r_nj)

    z_next = be_fuel(dt, u_vals[-1][3], delta_P, R_f, I_f)
    q_next = z_next/I_f

    A_t = A_t_x(x_next, r_t)
    dot_m_a_next = dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t)
    f_next = N_t_revved(t_next, min_N, max_N, t_c, sigma) / 120

    u_vals.append(np.array([P_t, x_next, v_next, z_next, w_next, q_next, dot_m_a_next, f_next]))

    if (20*(i+1))//n_steps > (20*i)//n_steps:
        print(f"Revving Progress: {100*(i+1)/n_steps:.0f}%")

u_vals = np.array(u_vals)
t_vals = np.linspace(0, t_end, n_steps+1)

print("Initial state:", u_vals[0])
print("First timestep:", u_vals[1])
print("Minimum x:", np.min(u_vals[:, 1]))
print("Maximum x:", np.max(u_vals[:, 1]))
print("Final x:", u_vals[-1, 1])

P_t_vals = u_vals[:, 0]
x_vals = u_vals[:, 1]
q_vals = u_vals[:, 5]
dot_m_a_vals = u_vals[:, 6]
f_vals = u_vals[:, 7]

def rolling_stats_variable(y, phase):
    left = np.searchsorted(phase, phase - np.pi)    # Find index of left boundary of window
    right = np.searchsorted(phase, phase + np.pi, side='right')    # Find index of right boundary of window

    y_min = np.full(len(y), np.nan)
    y_avg = np.full(len(y), np.nan)
    y_max = np.full(len(y), np.nan)

    for i in range(len(y)):
        if phase[i] - np.pi < phase[0]: #Don't care if half phase hasn't occured yet
            continue
        if phase[i] + np.pi > phase[-1]:    #Don't care if too close to end
            continue

        segment = y[left[i]:right[i]]

        y_min[i] = np.min(segment)
        y_avg[i] = np.mean(segment)
        y_max[i] = np.max(segment)

    return y_min, y_avg, y_max

phase_vals = phase_revved(t_vals, min_N, max_N, t_c, sigma)

phase_vals = phase_revved(t_vals, min_N, max_N, t_c, sigma)

x_min_vals, x_avg_vals, x_max_vals = rolling_stats_variable(
    x_vals * 1000, phase_vals
)

q_min_vals, q_avg_vals, q_max_vals = rolling_stats_variable(
    q_vals * 1000, phase_vals
)

ratio_vals = dot_m_a_vals / q_vals
Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals = rolling_stats_variable(
    ratio_vals, phase_vals
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[x_vals*1000, x_min_vals, x_avg_vals, x_max_vals],
    filename="revved_med_slide.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Slide Position (mm)",
    labels=["Engine Frequency", r"Slide Position $x$", "Minimum", "Average", "Maximum"],
    title="Slide Position"
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[q_vals*1000, q_min_vals, q_avg_vals, q_max_vals],
    filename="revved_med_flow.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Flow Rate (g/s)",
    labels=["Engine Frequency", r"Flow Rate $q$", "Minimum", "Average", "Maximum"],
    title="Flow Rate"
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[dot_m_a_vals / q_vals, Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals],
    filename="revved_med_air_fuel.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Air-Fuel Ratio",
    labels=["Engine Frequency", r"Air-Fuel Ratio $\dot{m}_a/q$", "Minimum", "Average", "Maximum"],
    title="Air-Fuel Ratio",
    y_right_extent=[0, 100]
)

t_c = 1 #Time at peak revved engine frequency
sigma = 0.25 # Width of the Gaussian frequency change
min_N = N_vals[0]
max_N = N_vals[2]
P_t_t_case = lambda t: P_t_t_revved(t, P_t_avg, P_t_amp, min_N, max_N, t_c, sigma)
dot_P_t_t_case = lambda t: dot_P_t_revved(t, P_t_amp, min_N, max_N, t_c, sigma)
dot_dot_P_t_t_case = lambda t: dot_dot_P_t_revved(t, P_t_amp, min_N, max_N, t_c, sigma)
f_0 = N_t_revved(0, min_N, max_N, t_c, sigma) / 120
x_0 = x_min
v_0 = 0
z_0 = 0
P_t_0 = P_t_t_case(0)
dot_P_t_0 = dot_P_t_t_case(0)
w_0 = v_0 + dot_P_t_0 / (lam * P_t_0) * (x_0 - h_d_0)
q_0 = 0
A_t_0 = A_t_x(x_0, r_t)
dot_m_a_0 = dot_m_a(A_t_0, P_t_0, P_0, rho_0, lam, C_D_t)

u_vals = [np.array([P_t_0, x_0, v_0, z_0, w_0, q_0, dot_m_a_0, f_0])]

n_steps = 100000
t_end = 2
dt = t_end / n_steps

for i in range(n_steps):
    t_next = (i+1)*dt

    P_t = P_t_t_case(t_next)
    dot_P_t = dot_P_t_t_case(t_next)
    dot_dot_P_t = dot_dot_P_t_t_case(t_next)

    A = dot_P_t / (lam * P_t)
    dot_A = (dot_dot_P_t / P_t - (dot_P_t / P_t)**2) / lam

    rho_t = rho_0 * (P_t / P_0) ** (1 / lam)
    delta_P = P_0 - P_t - (rho_f * g * (L - del_h_f))

    x_next, v_next, w_next = be_slide(dt, u_vals[-1], A, dot_A,
                                      P_0, P_t, A_d, m, k, x_min,
                                      x_max, h_d_0, kappa, rho_t)

    r_nj = r_nj_x(x_next, x_max, x_min, r_nj_open,
                  r_nj_closed)
    
    I_f = I_f_x(I_0, L_nj, r_nj)
    R_f = R_f_x(R_0, R_1, R_2, r_nj)

    z_next = be_fuel(dt, u_vals[-1][3], delta_P, R_f, I_f)
    q_next = z_next/I_f

    A_t = A_t_x(x_next, r_t)
    dot_m_a_next = dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t)
    f_next = N_t_revved(t_next, min_N, max_N, t_c, sigma) / 120

    u_vals.append(np.array([P_t, x_next, v_next, z_next, w_next, q_next, dot_m_a_next, f_next]))

    if (20*(i+1))//n_steps > (20*i)//n_steps:
        print(f"Revving Progress: {100*(i+1)/n_steps:.0f}%")

u_vals = np.array(u_vals)
t_vals = np.linspace(0, t_end, n_steps+1)

print("Initial state:", u_vals[0])
print("First timestep:", u_vals[1])
print("Minimum x:", np.min(u_vals[:, 1]))
print("Maximum x:", np.max(u_vals[:, 1]))
print("Final x:", u_vals[-1, 1])

P_t_vals = u_vals[:, 0]
x_vals = u_vals[:, 1]
q_vals = u_vals[:, 5]
dot_m_a_vals = u_vals[:, 6]
f_vals = u_vals[:, 7]

def rolling_stats_variable(y, phase):
    left = np.searchsorted(phase, phase - np.pi)    # Find index of left boundary of window
    right = np.searchsorted(phase, phase + np.pi, side='right')    # Find index of right boundary of window

    y_min = np.full(len(y), np.nan)
    y_avg = np.full(len(y), np.nan)
    y_max = np.full(len(y), np.nan)

    for i in range(len(y)):
        if phase[i] - np.pi < phase[0]: #Don't care if half phase hasn't occured yet
            continue
        if phase[i] + np.pi > phase[-1]:    #Don't care if too close to end
            continue

        segment = y[left[i]:right[i]]

        y_min[i] = np.min(segment)
        y_avg[i] = np.mean(segment)
        y_max[i] = np.max(segment)

    return y_min, y_avg, y_max

phase_vals = phase_revved(t_vals, min_N, max_N, t_c, sigma)

phase_vals = phase_revved(t_vals, min_N, max_N, t_c, sigma)

x_min_vals, x_avg_vals, x_max_vals = rolling_stats_variable(
    x_vals * 1000, phase_vals
)

q_min_vals, q_avg_vals, q_max_vals = rolling_stats_variable(
    q_vals * 1000, phase_vals
)

ratio_vals = dot_m_a_vals / q_vals
Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals = rolling_stats_variable(
    ratio_vals, phase_vals
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[x_vals*1000, x_min_vals, x_avg_vals, x_max_vals],
    filename="revved_high_slide.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Slide Position (mm)",
    labels=["Engine Frequency", r"Slide Position $x$", "Minimum", "Average", "Maximum"],
    title="Slide Position"
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[q_vals*1000, q_min_vals, q_avg_vals, q_max_vals],
    filename="revved_high_flow.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Flow Rate (g/s)",
    labels=["Engine Frequency", r"Flow Rate $q$", "Minimum", "Average", "Maximum"],
    title="Flow Rate"
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[dot_m_a_vals / q_vals, Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals],
    filename="revved_high_air_fuel.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Air-Fuel Ratio",
    labels=["Engine Frequency", r"Air-Fuel Ratio $\dot{m}_a/q$", "Minimum", "Average", "Maximum"],
    title="Air-Fuel Ratio",
    y_right_extent=[0, 100]
)
t_c = 1 #Time at peak revved engine frequency
sigma = 0.25 # Width of the Gaussian frequency change
min_N = N_vals[0]
max_N = N_vals[3]
P_t_t_case = lambda t: P_t_t_revved(t, P_t_avg, P_t_amp, min_N, max_N, t_c, sigma)
dot_P_t_t_case = lambda t: dot_P_t_revved(t, P_t_amp, min_N, max_N, t_c, sigma)
dot_dot_P_t_t_case = lambda t: dot_dot_P_t_revved(t, P_t_amp, min_N, max_N, t_c, sigma)
f_0 = N_t_revved(0, min_N, max_N, t_c, sigma) / 120
x_0 = x_min
v_0 = 0
z_0 = 0
P_t_0 = P_t_t_case(0)
dot_P_t_0 = dot_P_t_t_case(0)
w_0 = v_0 + dot_P_t_0 / (lam * P_t_0) * (x_0 - h_d_0)
q_0 = 0
A_t_0 = A_t_x(x_0, r_t)
dot_m_a_0 = dot_m_a(A_t_0, P_t_0, P_0, rho_0, lam, C_D_t)

u_vals = [np.array([P_t_0, x_0, v_0, z_0, w_0, q_0, dot_m_a_0, f_0])]

n_steps = 100000
t_end = 2
dt = t_end / n_steps

for i in range(n_steps):
    t_next = (i+1)*dt

    P_t = P_t_t_case(t_next)
    dot_P_t = dot_P_t_t_case(t_next)
    dot_dot_P_t = dot_dot_P_t_t_case(t_next)

    A = dot_P_t / (lam * P_t)
    dot_A = (dot_dot_P_t / P_t - (dot_P_t / P_t)**2) / lam

    rho_t = rho_0 * (P_t / P_0) ** (1 / lam)
    delta_P = P_0 - P_t - (rho_f * g * (L - del_h_f))

    x_next, v_next, w_next = be_slide(dt, u_vals[-1], A, dot_A,
                                      P_0, P_t, A_d, m, k, x_min,
                                      x_max, h_d_0, kappa, rho_t)

    r_nj = r_nj_x(x_next, x_max, x_min, r_nj_open,
                  r_nj_closed)
    
    I_f = I_f_x(I_0, L_nj, r_nj)
    R_f = R_f_x(R_0, R_1, R_2, r_nj)

    z_next = be_fuel(dt, u_vals[-1][3], delta_P, R_f, I_f)
    q_next = z_next/I_f

    A_t = A_t_x(x_next, r_t)
    dot_m_a_next = dot_m_a(A_t, P_t, P_0, rho_0, lam, C_D_t)
    f_next = N_t_revved(t_next, min_N, max_N, t_c, sigma) / 120

    u_vals.append(np.array([P_t, x_next, v_next, z_next, w_next, q_next, dot_m_a_next, f_next]))

    if (20*(i+1))//n_steps > (20*i)//n_steps:
        print(f"Revving Progress: {100*(i+1)/n_steps:.0f}%")

u_vals = np.array(u_vals)
t_vals = np.linspace(0, t_end, n_steps+1)

print("Initial state:", u_vals[0])
print("First timestep:", u_vals[1])
print("Minimum x:", np.min(u_vals[:, 1]))
print("Maximum x:", np.max(u_vals[:, 1]))
print("Final x:", u_vals[-1, 1])

P_t_vals = u_vals[:, 0]
x_vals = u_vals[:, 1]
q_vals = u_vals[:, 5]
dot_m_a_vals = u_vals[:, 6]
f_vals = u_vals[:, 7]

def rolling_stats_variable(y, phase):
    left = np.searchsorted(phase, phase - np.pi)    # Find index of left boundary of window
    right = np.searchsorted(phase, phase + np.pi, side='right')    # Find index of right boundary of window

    y_min = np.full(len(y), np.nan)
    y_avg = np.full(len(y), np.nan)
    y_max = np.full(len(y), np.nan)

    for i in range(len(y)):
        if phase[i] - np.pi < phase[0]: #Don't care if half phase hasn't occured yet
            continue
        if phase[i] + np.pi > phase[-1]:    #Don't care if too close to end
            continue

        segment = y[left[i]:right[i]]

        y_min[i] = np.min(segment)
        y_avg[i] = np.mean(segment)
        y_max[i] = np.max(segment)

    return y_min, y_avg, y_max

phase_vals = phase_revved(t_vals, min_N, max_N, t_c, sigma)

phase_vals = phase_revved(t_vals, min_N, max_N, t_c, sigma)

x_min_vals, x_avg_vals, x_max_vals = rolling_stats_variable(
    x_vals * 1000, phase_vals
)

q_min_vals, q_avg_vals, q_max_vals = rolling_stats_variable(
    q_vals * 1000, phase_vals
)

ratio_vals = dot_m_a_vals / q_vals
Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals = rolling_stats_variable(
    ratio_vals, phase_vals
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[x_vals*1000, x_min_vals, x_avg_vals, x_max_vals],
    filename="revved_max_slide.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Slide Position (mm)",
    labels=["Engine Frequency", r"Slide Position $x$", "Minimum", "Average", "Maximum"],
    title="Slide Position"
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[q_vals*1000, q_min_vals, q_avg_vals, q_max_vals],
    filename="revved_max_flow.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Flow Rate (g/s)",
    labels=["Engine Frequency", r"Flow Rate $q$", "Minimum", "Average", "Maximum"],
    title="Flow Rate"
)

show_plot_twin(
    x=[t_vals]*5,
    y_left=[f_vals],
    y_right=[dot_m_a_vals / q_vals, Ratio_min_vals, Ratio_avg_vals, Ratio_max_vals],
    filename="revved_max_air_fuel.pdf",
    show=True,
    colors=['black', colorado_red, light_blue, dark_blue, blaster_blue],
    linestyle=['--', '-', '-', '-', '-'],
    linewidth=[3, 1, 3, 3, 3],
    x_label="Time (s)",
    y_left_label="Frequency (Hz)",
    y_right_label="Air-Fuel Ratio",
    labels=["Engine Frequency", r"Air-Fuel Ratio $\dot{m}_a/q$", "Minimum", "Average", "Maximum"],
    title="Air-Fuel Ratio",
    y_right_extent=[0, 100]
)

input("Press Enter to close all figures and continue...")

plt.close('all')
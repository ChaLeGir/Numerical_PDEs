from basic_packages import *
from icosphere import icosphere as ico
import igl
import trimesh as tri
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import pickle as pkl
import pymeshlab as ml
from meshlib import mrmeshpy as mr
from meshlib import mrmeshnumpy as mrnp

def solve_poisson_on_sphere(V, T):
    print("Vertices:", V)
    print("Triangles:", T)

    S = -igl.cotmatrix(V, T)
    print("Stiffness matrix:", S)
    M = igl.massmatrix(V, T, igl.MASSMATRIX_TYPE_FULL)
    print("Mass matrix:", M)

    print("Computing forcing function for Poisson equation on a sphere")
    f = -2 * V[:, 2]
    print("Forcing function:", f)

    print("Computing Weak Poisson RHS")
    rhs = -M @ f
    print("Weak Poisson RHS:", rhs)

    print("Computing u_exact")
    u_exact = V[:, 2]
    print("u_exact:", u_exact)

    print("Setting epsilon for minimal norm solution")
    eps = 1e-8
    print("Epsilon:", eps)

    print("Computing minimal norm left hand side")
    lhs = S + eps * sp.eye(len(V), format='csr')
    print("Minimal norm left hand side:", lhs)

    print("Solving minimal norm system")
    u = spsolve(lhs, rhs)
    print("Solution u:", u)

    print("Computing error between numerical and exact solution")
    e = u_exact - u
    error = np.sqrt(e @ (M @ e))
    print("Error:", error)
    return error, u

error_vals = []
nu_vals = [1, 2, 4, 8, 16, 32, 50, 64]
h_vals = []
V_for_plot = None
T_for_plot = None
u_for_plot = None
nu_for_plot = 50

for nu in nu_vals:
    print("Solving Poisson equation for nu =", nu)
    print("Generating icosphere with nu =", nu)
    V, T = ico(nu=nu)
    error, u = solve_poisson_on_sphere(V, T)
    error_vals.append(error)
    print("Error for nu =", nu, "is", error)
    print("Getting mesh spacing")
    edges = V[T[:, [1, 2, 0]]] - V[T]
    h = np.linalg.norm(edges, axis=2).min()
    h_vals.append(h)
    print("Mesh spacing h for nu =", nu, "is", h)
    if nu==nu_for_plot:
        V_for_plot = V
        T_for_plot = T
        u_for_plot = u

print("All errors:", error_vals)

with open("sphere_data.pkl", "wb") as f:
    sphere_data = {
        "error_vals": error_vals,
        "nu_vals": nu_vals,
        "h_vals": h_vals,
        "V_for_plot": V_for_plot,
        "T_for_plot": T_for_plot,
        "u_for_plot": u_for_plot
    }
    pkl.dump(sphere_data, f)

print("Getting Donkey")
blaster_mesh = tri.load("donkey_13.glb", force='mesh')
V = blaster_mesh.vertices
T = blaster_mesh.faces
print("Donkey vertices:", V)
print("Donkey faces:", T)

print("Checking if mesh is watertight")
print("Is watertight:", blaster_mesh.is_watertight)
print("Attempting to repair mesh")
blaster_mesh.merge_vertices(merge_tex=True, merge_norm=True)
blaster_mesh.fill_holes()
blaster_mesh.fix_normals()
print("Checking if mesh is watertight after repair")
print("Is watertight after repair:", blaster_mesh.is_watertight)
V = blaster_mesh.vertices.copy()
T = blaster_mesh.faces.copy()
print("Donkey vertices after repair:", V)
print("Donkey faces after repair:", T)

def remesh(mesh, min_area=1e-10, q_min=1e-3,
           max_attempts=3):

    def diagnose(mesh, label):

        A = mesh.area_faces
        E = mesh.vertices[mesh.faces[:, [1, 2, 0]]] - \
            mesh.vertices[mesh.faces]

        q = 4 * np.sqrt(3) * A / np.maximum(
            np.sum(E**2, axis=(1, 2)), 1e-30
        )

        counts = np.bincount(mesh.edges_unique_inverse)

        print(f"\n{label}")
        print("Vertices:", len(mesh.vertices))
        print("Faces:", len(mesh.faces))
        print("Minimum area:", A.min())
        print("Minimum quality:", q.min())
        print("Small-area faces:", np.sum(A < min_area))
        print("Poor-quality faces:", np.sum(q < q_min))
        print("Boundary edges:", np.sum(counts == 1))
        print("Non-manifold edges:", np.sum(counts > 2))
        print("Watertight:", mesh.is_watertight)

        return (
            A.min() >= min_area
            and q.min() >= q_min
            and mesh.is_watertight
            and mesh.is_winding_consistent
        )

    # Avoid modifying an already satisfactory mesh
    if diagnose(mesh, "Before repair"):
        print("No repair necessary.")
        return mesh.copy()

    V = np.asarray(mesh.vertices, dtype=np.float32)
    T = np.asarray(mesh.faces, dtype=np.int32)

    for attempt in range(max_attempts):

        print(f"\nRepair attempt {attempt+1}/{max_attempts}",
              flush=True)

        # Start from original geometry
        m = mrnp.meshFromFacesVerts(T.copy(), V.copy())

        params = mr.FixMeshDegeneraciesParams()

        params.maxDeviation = 1e-4 * 2**attempt
        params.tinyEdgeLength = 2e-5 * 2**attempt
        params.criticalTriAspectRatio = 1000

        # Permit local retriangulation if collapse fails
        params.mode = mr.FixMeshDegeneraciesParams.Mode.RemeshPatch

        print("Maximum deviation:", params.maxDeviation)
        print("Tiny edge threshold:", params.tinyEdgeLength)

        try:
            mr.fixMeshDegeneracies(m, params)
            m.pack()

        except RuntimeError as e:
            print("Repair failed:", e)
            continue

        mesh_new = tri.Trimesh(
            vertices=mrnp.getNumpyVerts(m).astype(np.float64),
            faces=mrnp.getNumpyFaces(m.topology),
            process=False
        )

        mesh_new.fix_normals()

        if diagnose(mesh_new, "After repair"):
            print("Repair successful.")
            return mesh_new

        print("Rejecting repair.", flush=True)

    raise RuntimeError("Degenerate triangle repair failed")

def stiffness_matrix(V, T):

    # Opposing edges for each vertex
    E = V[T[:, [2, 0, 1]]] - V[T[:, [1, 2, 0]]]

    # Triangle areas via cross product
    A = 0.5 * np.linalg.norm(
        np.cross(E[:, 0], E[:, 1]), axis=1
    )

    assert np.all(A > 0), "Zero-area triangles detected"

    # Local stiffness matrices
    S_local = (E @ E.transpose(0, 2, 1)) / (4 * A[:, None, None])

    # Global row and column indices
    rows = np.repeat(T, 3, axis=1).ravel()
    cols = np.tile(T, (1, 3)).ravel()

    # Assemble global sparse matrix
    S = sp.coo_matrix(
        (S_local.ravel(), (rows, cols)),
        shape=(len(V), len(V))
    ).tocsr()

    return S

blaster_mesh = remesh(blaster_mesh)

print("Watertight:", blaster_mesh.is_watertight)
print("Minimum triangle area after remesh:", blaster_mesh.area_faces.min())
assert blaster_mesh.area_faces.min() > 1e-10, "Degenerate triangles detected after remesh"

print(f"Donkey Dims: {np.ptp(blaster_mesh.vertices, axis=0)}")

print("Getting original donkey volume")
vol_0 = abs(blaster_mesh.volume)
print("Original donkey volume:", vol_0)

from skimage.measure import marching_cubes

def mean_curve_timestep(mesh, dt, vol_0):
    V = mesh.vertices
    T = mesh.faces

    S = stiffness_matrix(V, T)
    M = igl.massmatrix(V, T, igl.MASSMATRIX_TYPE_FULL)

    print("Minimum triangle area:", mesh.area_faces.min())
    print("Minimum mass diagonal:", M.diagonal().min())

    assert np.isfinite(S.data).all(), "Invalid stiffness"
    assert np.isfinite(M.data).all(), "Invalid mass"

    # Mean curvature flow
    V_new = spsolve(M + dt * S, M @ V)
    assert np.isfinite(V_new).all(), "Linear solve failed"

    # Remeshing
    mesh_new = mesh.copy()
    mesh_new.vertices = V_new
    mesh_new = remesh(mesh_new)

    print("Min area:", mesh_new.area_faces.min())
    print("Zero-area faces:", np.sum(mesh_new.area_faces == 0))

    S_remesh = stiffness_matrix(mesh_new.vertices, mesh_new.faces)

    assert np.isfinite(S_remesh.data).all(), "Invalid stiffness after remeshing"

    if not mesh_new.is_watertight:
        print("Attempting to repair mesh")
        mesh_new.merge_vertices(merge_tex=True, merge_norm=True)
        print("Before filling:", mesh_new.area_faces.min())
        mesh_new.fill_holes()
        print("After filling:", mesh_new.area_faces.min())
        mesh_new.fix_normals()
        print("Checking if mesh is watertight after repair")
        print("Is watertight after repair:", mesh_new.is_watertight)

    assert mesh_new.is_watertight, "Mesh is not watertight after repair"

    # Volume normalization
    vol_new = abs(mesh_new.volume)
    assert np.isfinite(vol_new) and vol_new > 0, "Invalid volume"

    scale = (vol_0 / vol_new)**(1/3)
    center = mesh_new.center_mass

    mesh_new.vertices = center + scale * (mesh_new.vertices - center)

    assert np.isfinite(mesh_new.vertices).all(), "Normalization failed"

    S_final = stiffness_matrix(mesh_new.vertices, mesh_new.faces)

    assert np.isfinite(S_final.data).all(), "Final stiffness invalid"

    return mesh_new

print("Setting Parameters to Melt Blaster")
from scipy.optimize import brentq

dt_0 = 1e-5
t_end = 0.05
n_steps = 100
n_frames = 34

r = brentq(
    lambda r: dt_0 * np.sum(r**np.arange(n_steps)) - t_end,
    1, 2
)

dt_vals = dt_0 * r**np.arange(n_steps)

save_steps = np.round(
    np.linspace(0, n_steps, n_frames)
).astype(int)

print("Starting mean curvature flow")
t = 0
t_vals = [0]
mesh_vals_for_ani = [blaster_mesh]
mesh_current = blaster_mesh

for step, dt in enumerate(dt_vals, start=1):

    print(f"Step {step}/{n_steps} | dt = {dt:.3e}")

    mesh_current = mean_curve_timestep(mesh_current, dt, vol_0)
    t += dt

    if step in save_steps:
        mesh_vals_for_ani.append(mesh_current)
        t_vals.append(t)
        print(f"Saved mesh at t = {t:.6f}")

with open("blaster_data.pkl", "wb") as f:
    blaster_data = {
        "t_vals": t_vals,
        "vol_0": vol_0,
        "mesh_vals_for_ani": mesh_vals_for_ani
    }
    pkl.dump(blaster_data, f)


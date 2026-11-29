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

t_end = 50 #Given in HW pdf
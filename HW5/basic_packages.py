import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy as sp
from datetime import datetime, date, time, timedelta
import gurobipy
import copy
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.colors as mcolors

blaster_blue = "#09396C"
dark_blue = "#21314d"
light_blue = "#879EC3"
colorado_red = "#CC4628"
pale_blue = "#CFDCE9"

mines_colors = [
    blaster_blue,
    dark_blue,
    light_blue,
    colorado_red,
    pale_blue
]

def color_name(color):
    if color == blaster_blue:
        return "blaster_blue"
    elif color == dark_blue:
        return "dark_blue"
    elif color == light_blue:
        return "light_blue"
    elif color == colorado_red:
        return "colorado_red"
    elif color == pale_blue:
        return "pale_blue"
    else:
        return "unknown"


cream = "#FAF8ED"

mines_colors_vel_u=[
    cream,
    pale_blue,
    light_blue,
    blaster_blue,
    dark_blue
]

mines_cmap_vel_u = LinearSegmentedColormap.from_list(
    "mines_cmap_vel_u",
    mines_colors_vel_u
)

mines_colors_vel_v=[
    cream,
    colorado_red
]

mines_cmap_vel_v = LinearSegmentedColormap.from_list(
    "mines_cmap_vel_v",
    mines_colors_vel_v
)

red_shades = LinearSegmentedColormap.from_list(
    "red_shades",
    [cream, colorado_red]
)

pale_red = red_shades(0.25)

mines_colors_div=[
    colorado_red,
    red_shades(0.5),
    red_shades(0.2),
    red_shades(0.1),
    cream,
    pale_blue,
    light_blue,
    blaster_blue,
    dark_blue
]

mines_cmap_div = LinearSegmentedColormap.from_list(
    "mines_cmap_div",
    mines_colors_div
)

def show_grid(grid, a, b, cmap, title=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(grid, extent=(a, b, a, b), origin='lower', cmap=cmap)
    if title is not None:
        ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.show(block=False)
             
def save_grid_fig(grid, a, b, cmap, filename, title=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(grid, extent=(a, b, a, b), origin='lower', cmap=cmap)
    if title is not None:
        ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.savefig(filename)
    plt.close(fig)
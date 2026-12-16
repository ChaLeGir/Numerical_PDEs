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
             

def save_grid_fig(grid, a, b, cmap, filename, title=None, show=True, x_label=None, y_label=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(grid, extent=(a, b, a, b),
                   origin='lower', cmap=cmap)

    if title is not None:
        ax.set_title(title)
    if x_label is not None:
        ax.set_xlabel(x_label, fontsize=14)
    if y_label is not None:
        ax.set_ylabel(y_label, fontsize=14)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(im, cax=cax)

    plt.savefig(filename+'.pdf', bbox_inches='tight')
    if show:
        plt.show(block=False)
    plt.close(fig)

from mpl_toolkits.axes_grid1 import make_axes_locatable

from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

def save_grid_2ax_grid_plot(
    grid, x, y, a, b, cmap, colors, filename,
    title=None, show=True, x_label=None, y_label=None,
    linewidth=1.5, linestyle='-', marker=None,
    markersize=5, markerfacecolor=None, markeredgewidth=1,
    markeredgecolor=None, labels=None,
    grid_x_label=None, grid_y_label=None,
    x_major_spacing=None, y_major_spacing=None,
    y_extent=None,
    minor_linewidth=0.1, minor_color='silver'
):
    assert len(x) == len(y), "Number of datasets must match"

    def get_style(style, i):
        if isinstance(style, list):
            assert len(style) == len(x)
            return style[i]
        return style

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # Left: grid
    im0 = ax[0].imshow(
        grid, extent=(a, b, a, b),
        origin='lower', cmap=cmap
    )

    ax[0].set_xlabel(grid_x_label)
    ax[0].set_ylabel(grid_y_label)

    divider = make_axes_locatable(ax[0])
    cax = divider.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(im0, cax=cax)

    # Right: plot
    for i in range(len(x)):
        ax[1].plot(
            x[i], y[i],
            color=get_style(colors, i),
            linewidth=get_style(linewidth, i),
            linestyle=get_style(linestyle, i),
            marker=get_style(marker, i),
            markersize=get_style(markersize, i),
            markerfacecolor=get_style(markerfacecolor, i),
            markeredgewidth=get_style(markeredgewidth, i),
            markeredgecolor=get_style(markeredgecolor, i),
            label=get_style(labels, i)
        )

    ax[1].set_xlabel(x_label)
    ax[1].set_ylabel(y_label)

    # Axis limits
    ax[1].set_xlim(
        min(np.min(xi) for xi in x),
        max(np.max(xi) for xi in x)
    )

    # Major ticks
    if x_major_spacing is not None:
        ax[1].xaxis.set_major_locator(
            MultipleLocator(x_major_spacing)
        )

    if y_major_spacing is not None:
        ax[1].yaxis.set_major_locator(
            MultipleLocator(y_major_spacing)
        )

    # Minor ticks
    ax[1].xaxis.set_minor_locator(AutoMinorLocator())
    ax[1].yaxis.set_minor_locator(AutoMinorLocator())

    ax[1].tick_params(
        which='minor', width=minor_linewidth,
        color=minor_color
    )

    # Gridlines
    ax[1].set_axisbelow(True)
    ax[1].grid(which='major', linewidth=0.5, color='gray')
    ax[1].grid(which='minor', linewidth=minor_linewidth,
               color=minor_color)

    # y extent
    if y_extent is not None:
        ax[1].set_ylim(y_extent)

    if labels is not None:
        ax[1].legend()

    if isinstance(title, list):
        for i in range(2):
            ax[i].set_title(title[i])
    elif title is not None:
            fig.suptitle(title)

    fig.tight_layout()
    fig.savefig(filename, bbox_inches='tight')

    if show:
        plt.show()

    plt.close(fig)

def show_plot(
    x, y, colors=None, filename=None,
    title=None, show=True, x_label=None, y_label=None,
    linewidth=1.5, linestyle='-', marker=None,
    markersize=5, markerfacecolor=None, markeredgewidth=1,
    markeredgecolor=None, labels=None,
    x_major_spacing=None, y_major_spacing=None,
    x_extent=None, y_extent=None, n_markers=None,
    minor_linewidth=0.1, minor_color='silver',
    figsize=(8, 6)
):
    assert len(x) == len(y), "Number of datasets must match"

    def get_style(style, i):
        if isinstance(style, list):
            assert len(style) == len(x)
            return style[i]
        return style

    fig, ax = plt.subplots(figsize=figsize)

    # Plot datasets
    for i in range(len(x)):
        nm = get_style(n_markers, i)
        markevery = (
            np.linspace(0, len(x[i])-1, nm, dtype=int).tolist()
            if nm is not None else None
        )
        ax.plot(
            x[i], y[i],
            markevery=markevery,
            color=get_style(colors, i),
            linewidth=get_style(linewidth, i),
            linestyle=get_style(linestyle, i),
            marker=get_style(marker, i),
            markersize=get_style(markersize, i),
            markerfacecolor=get_style(markerfacecolor, i),
            markeredgewidth=get_style(markeredgewidth, i),
            markeredgecolor=get_style(markeredgecolor, i),
            label=get_style(labels, i)
        )

    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)

    # Axis limits
    if x_extent is not None:
        ax.set_xlim(x_extent)
    else:
        ax.set_xlim(
            min(np.min(xi) for xi in x),
            max(np.max(xi) for xi in x)
        )

    if y_extent is not None:
        ax.set_ylim(y_extent)

    # Major ticks
    if x_major_spacing is not None:
        ax.xaxis.set_major_locator(
            MultipleLocator(x_major_spacing)
        )

    if y_major_spacing is not None:
        ax.yaxis.set_major_locator(
            MultipleLocator(y_major_spacing)
        )

    # Minor ticks
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax.tick_params(
        which='minor', width=minor_linewidth,
        color=minor_color,
        labelsize=14
    )

    # Gridlines
    ax.set_axisbelow(True)
    ax.grid(which='major', linewidth=0.5, color='gray')
    ax.grid(which='minor', linewidth=minor_linewidth,
            color=minor_color)

    if labels is not None:
        ax.legend()

    if title is not None:
        ax.set_title(title, fontsize=16)

    fig.tight_layout()

    if filename is not None:
        fig.savefig(filename, bbox_inches='tight')

    if show:
        plt.show()

    plt.close(fig)

from matplotlib.ticker import LogLocator

def show_plot_loglog(
    x, y, colors=None, filename=None,
    title=None, show=True, x_label=None, y_label=None,
    linewidth=1.5, linestyle='-', marker=None,
    markersize=5, markerfacecolor=None, markeredgewidth=1,
    markeredgecolor=None, labels=None,
    x_major_spacing=None, y_major_spacing=None,
    x_extent=None, y_extent=None, n_markers=None,
    minor_linewidth=0.1, minor_color='silver',
    figsize=(8, 6)
):
    print("Creating log-log plot")
    
    assert len(x) == len(y), "Number of datasets must match"

    def get_style(style, i):
        if isinstance(style, list):
            assert len(style) == len(x)
            return style[i]
        return style

    fig, ax = plt.subplots(figsize=figsize)

    # Plot datasets
    for i in range(len(x)):
        nm = get_style(n_markers, i)
        markevery = (
            np.linspace(0, len(x[i])-1, nm, dtype=int).tolist()
            if nm is not None else None
        )
        ax.loglog(
            x[i], y[i],
            markevery=markevery,
            color=get_style(colors, i),
            linewidth=get_style(linewidth, i),
            linestyle=get_style(linestyle, i),
            marker=get_style(marker, i),
            markersize=get_style(markersize, i),
            markerfacecolor=get_style(markerfacecolor, i),
            markeredgewidth=get_style(markeredgewidth, i),
            markeredgecolor=get_style(markeredgecolor, i),
            label=get_style(labels, i)
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    # Axis limits
    if x_extent is not None:
        ax.set_xlim(x_extent)
    else:
        ax.set_xlim(
            min(np.min(xi) for xi in x),
            max(np.max(xi) for xi in x)
        )

    if y_extent is not None:
        ax.set_ylim(y_extent)

    # Major ticks
    if x_major_spacing is not None:
        ax.xaxis.set_major_locator(LogLocator(base=10))

    if y_major_spacing is not None:
        ax.yaxis.set_major_locator(
            LogLocator(base=10)
        )

    # Minor ticks
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2,10)))
    # ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2,10)))

    ax.tick_params(
        which='minor', width=minor_linewidth,
        color=minor_color
    )

    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.xaxis.label.set_fontsize(14)
    ax.yaxis.label.set_fontsize(14)
    ax.title.set_fontsize(16)

    # Gridlines
    ax.set_axisbelow(True)
    ax.grid(which='major', linewidth=0.5, color='gray')
    ax.grid(which='minor', linewidth=minor_linewidth,
            color=minor_color)

    if labels is not None:
        ax.legend()

    if title is not None:
        ax.set_title(title)

    fig.tight_layout()

    if filename is not None:
        fig.savefig(filename, bbox_inches='tight')

    if show:
        plt.show()

    plt.close(fig)

def show_plot_twin(
    x, y_left, y_right,
    colors=('black', 'tab:blue'),
    filename=None, title=None, show=True,
    x_label=None, y_left_label=None, y_right_label=None,
    linewidth=1.5, linestyle='-', marker=None,
    markersize=5, markerfacecolor=None,
    markeredgewidth=1, markeredgecolor=None,
    n_markers=None, labels=None,
    x_extent=None, y_left_extent=None, y_right_extent=None,
    x_major_spacing=None,
    y_left_major_spacing=None, y_right_major_spacing=None,
    minor_linewidth=0.1, minor_color='silver',
    figsize=(8, 6)
):
    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    datasets = y_left + y_right

    assert len(x) == len(datasets)

    def get_style(style, i):
        if isinstance(style, (list, tuple)):
            assert len(style) == len(datasets)
            return style[i]
        return style

    # Plot datasets
    for i, yi in enumerate(datasets):

        ax = ax1 if i < len(y_left) else ax2

        nm = get_style(n_markers, i)
        markevery = (
            np.linspace(0, len(x[i])-1, nm, dtype=int).tolist()
            if nm is not None else None
        )

        ax.plot(
            x[i], yi,
            color=get_style(colors, i),
            linewidth=get_style(linewidth, i),
            linestyle=get_style(linestyle, i),
            marker=get_style(marker, i),
            markersize=get_style(markersize, i),
            markerfacecolor=get_style(markerfacecolor, i),
            markeredgewidth=get_style(markeredgewidth, i),
            markeredgecolor=get_style(markeredgecolor, i),
            markevery=markevery,
            label=get_style(labels, i)
        )

    # Axis labels
    ax1.set_xlabel(x_label, fontsize=14)
    ax1.set_ylabel(y_left_label, fontsize=14)
    ax2.set_ylabel(y_right_label, fontsize=14)

    ax1.yaxis.label.set_color('black')
    ax2.yaxis.label.set_color('black')

    ax1.tick_params(axis='y', colors='black', labelsize=14)
    ax2.tick_params(axis='y', colors='black', labelsize=14)

    # Axis limits
    if x_extent is not None:
        ax1.set_xlim(x_extent)
    else:
        ax1.set_xlim(
            min(np.min(xi) for xi in x),
            max(np.max(xi) for xi in x)
        )

    if y_left_extent is not None:
        ax1.set_ylim(y_left_extent)

    if y_right_extent is not None:
        ax2.set_ylim(y_right_extent)

    # Major ticks
    if x_major_spacing is not None:
        ax1.xaxis.set_major_locator(
            MultipleLocator(x_major_spacing)
        )

    if y_left_major_spacing is not None:
        ax1.yaxis.set_major_locator(
            MultipleLocator(y_left_major_spacing)
        )

    if y_right_major_spacing is not None:
        ax2.yaxis.set_major_locator(
            MultipleLocator(y_right_major_spacing)
        )

    # Minor ticks
    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    for ax in [ax1, ax2]:
        ax.tick_params(
            which='minor',
            width=minor_linewidth,
            color=minor_color
        )

    # Gridlines (left axis only)
    ax1.set_axisbelow(True)
    ax1.grid(which='major', linewidth=0.5, color='gray')
    ax1.grid(which='minor', linewidth=minor_linewidth,
             color=minor_color)

    # Combined legend
    if labels is not None:
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()

        ax2.legend(lines1 + lines2, labels1 + labels2,
           loc = 'lower right', framealpha=1)

    if title is not None:
        ax1.set_title(title, fontsize=16)

    fig.tight_layout()

    if filename is not None:
        fig.savefig(filename, bbox_inches='tight')

    if show:
        plt.show()

    plt.close(fig)

def combine_figures(plot_file_names, outfilename):
    import pymupdf as fitz
    docs = [fitz.open(f) for f in plot_file_names]

    width = sum(doc[0].rect.width for doc in docs)
    height = max(doc[0].rect.height for doc in docs)

    out = fitz.open()
    page = out.new_page(width=width, height=height)

    x=0
    for doc in docs:
        w = doc[0].rect.width
        h = doc[0].rect.height
        page.show_pdf_page(fitz.Rect(x, 0, x+w, h), doc, 0)
        x += w
    out.save(outfilename)
"""Two figures for the exercise. Fonts fall back to English off Windows."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D
from matplotlib.collections import PatchCollection
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

NAVY, TEAL, ORANGE, BLUE = "#183653", "#007D79", "#CD4C23", "#185E9A"
SLATE, GRID, PALE = "#486477", "#D9E3E9", "#EEF4F7"


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    names = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei",
             "Source Han Sans SC", "WenQuanYi Micro Hei")
    chosen = next((f for f in names if f in available), None)
    plt.rcParams.update({
        "font.family": chosen or "DejaVu Sans", "font.size": 10.5,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": "#9DB3BF",
        "axes.unicode_minus": False, "xtick.color": SLATE, "ytick.color": SLATE,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})
    return lambda zh, en: zh if chosen else en


def _cylinder_mesh(ax, cylinders):
    faces, shade = [], []
    theta = np.linspace(0, 2*np.pi, 17)
    for x, y, h, r in cylinders:
        bottom = np.stack((x+r*np.cos(theta), y+r*np.sin(theta), np.zeros_like(theta)), axis=1)
        top = bottom + [0., 0., h]
        for j, light in enumerate(0.84+0.13*np.cos(theta[:-1]+2.1)):
            faces.append([bottom[j], bottom[j+1], top[j+1], top[j]])
            shade.append(np.array(colors.to_rgb("#9ABDCF"))*light)
        faces.append(top[:-1])
        shade.append(colors.to_rgb("#648DA4"))
    if faces:
        coll = Poly3DCollection(faces, facecolors=shade, edgecolors="none",
                                linewidths=0, alpha=0.72, zorder=1)
        ax.add_collection3d(coll)


def spatial_figure(env, path, trajectory, epsilon):
    tr = style()
    fig = plt.figure(figsize=(11.4, 5.85), facecolor="white")
    ax = fig.add_axes([0.005, .10, .49, .83], projection="3d", computed_zorder=False)
    top = fig.add_axes([.55, .17, .416, .73])
    X, Y, Z = env.space_size
    ax.set(xlim=(0, X), ylim=(0, Y), zlim=(0, Z), xlabel="x (m)", ylabel="y (m)")
    ax.set_zlabel("z (m)", labelpad=1)
    ax.set_box_aspect((X, Y, 1.50*Z))
    ax.view_init(elev=28, azim=-63)
    ax.set_proj_type("ortho")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#F7FAFB")
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"].update(color=GRID, linewidth=.65)
        axis.set_tick_params(pad=0, labelsize=9)
    ax.set_xticks(np.arange(0, X+1, 5))
    ax.set_yticks(np.arange(0, Y+1, 5))
    ax.set_zticks([0., 2.5, Z])
    _cylinder_mesh(ax, env.cylinders)
    top.set(xlim=(0, X), ylim=(0, Y), xlabel="x (m)", ylabel="y (m)")
    top.set_xticks(np.arange(0, X+1, 4))
    top.set_yticks(np.arange(0, Y+1, 4))
    top.set_aspect("equal")
    top.set_axisbelow(True)
    top.grid(color=GRID, linewidth=.6, zorder=0)
    for extra, fill, edge in [(epsilon, "#E1EDF3", "#93B3C3"), (0., "#668EA3", "#668EA3")]:
        circles = [Circle((x, y), r+extra) for x, y, h, r in env.cylinders]
        top.add_collection(PatchCollection(circles, facecolor=fill, edgecolor=edge,
                                           linewidth=.55, zorder=1 if extra else 2))
    handles = [Patch(facecolor="#668EA3", label=tr("圆柱", "Cylinder")),
               Patch(facecolor="#E1EDF3", edgecolor="#93B3C3",
                     label=tr("安全区", "Margin")+" (+%.2f m)" % epsilon)]
    if path is not None:
        p = np.asarray(path)
        ax.plot(*p.T, color="white", lw=4.2, zorder=5)
        ax.plot(*p.T, color=ORANGE, lw=2.2, zorder=6)
        top.plot(*p[[0, -1], :2].T, color="#75808A", ls=(0, (4, 3)), lw=1.25, zorder=3)
        top.plot(*p[:, :2].T, color=ORANGE, lw=2.0, zorder=4)
        if trajectory is not None:
            top.plot(*np.asarray(trajectory)[:, :2].T, color=NAVY, lw=.9, zorder=5)
        for points, fill, stroke, size, mark in (
            (p[1:-1], "white", ORANGE, 28, "o"), (p[:1], TEAL, "white", 72, "o"),
            (p[-1:], NAVY, "white", 82, "D")):
            opts = dict(facecolor=fill, s=size, marker=mark, edgecolor=stroke, lw=1.25, zorder=8)
            ax.scatter(*points.T, depthshade=False, **opts)
            top.scatter(*points[:, :2].T, **opts)
        handles += [
            Line2D([], [], color="#75808A", ls="--", label=tr("起终点连线", "Direct line")),
            Line2D([], [], color=ORANGE, lw=2, marker="o", mfc="white",
                   label=tr("规划路径", "Path"))]
        if trajectory is not None:
            handles.append(Line2D([], [], color=NAVY, lw=1, label=tr("平滑轨迹", "Trajectory")))
        for marker, col, label in [("o", TEAL, tr("起点", "Start")), ("D", NAVY, tr("终点", "Goal"))]:
            handles.append(Line2D([], [], marker=marker, markersize=7, color=col, ls="", label=label))
    fig.text(.25, .958, tr("三维路径", "3-D path"), ha="center", va="top",
             weight="bold", fontsize=13)
    fig.text(.758, .958, tr("俯视图与安全区", "Top view and safety margins"),
             ha="center", va="top", weight="bold", fontsize=13)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=10, handlelength=1.7, columnspacing=1.6, bbox_to_anchor=(.5, .005))
    return fig


def time_figure(curve):
    tr = style()
    t, q = curve.sample(150)
    fig, axes = plt.subplots(3, 1, figsize=(9., 6.35), sharex=True)
    fig.subplots_adjust(left=.105, right=.967, bottom=.115, top=.90, hspace=.21)
    for k, (ax, label) in enumerate(zip(axes, "xyz")):
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(axis="y", color=GRID, lw=.7)
        for tk in curve.knots:
            ax.axvline(tk, color="#B0C1CB", ls=(0, (3, 3)), lw=.85)
        ax.plot(t, q[:, k], lw=2.25, color=BLUE, label=tr("连续轨迹", "Trajectory"))
        ax.scatter(curve.knots, curve.path[:, k], s=39., facecolor="white", edgecolor=ORANGE,
                   lw=1.65, zorder=5, label=tr("路径点", "Waypoints"))
        ax.set_ylabel(label+" (m)", size=11)
        ax.margins(x=.018, y=.12)
    axes[-1].set_xlabel(tr("时间", "Time")+" t (s)", size=11)
    axes[-1].xaxis.set_major_locator(MaxNLocator(10))
    fig.text(.105, .955, tr("三轴位置随时间的变化", "Position histories"), size=14,
             weight="bold", va="center")
    axes[0].legend(loc="center right", bbox_to_anchor=(.982, .954), ncol=2,
                   frameon=False, borderaxespad=0., bbox_transform=fig.transFigure)
    return fig

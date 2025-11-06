import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import matplotlib.animation as animation

# ---- Backend setup ----
# Force TkAgg backend so we can do interactive stuff (sliders, buttons, fullscreen)
try:
    matplotlib.use("TkAgg")
except Exception:
    pass  # if it fails, matplotlib will just use the default backend

# ---- Dark theme for the whole GUI ----
# We want everything black-ish for that cinematic sci-fi vibe.
plt.rcParams.update({
    "figure.facecolor": "black",   # figure background
    "axes.facecolor": "black",     # plot area
    "axes.edgecolor": "white",     # axes lines (not really used but ok)
    "axes.labelcolor": "white",    # any axis labels (none used here)
    "xtick.color": "white",
    "ytick.color": "white",
    "text.color": "white",         # title & any text
    "figure.edgecolor": "black",
    "savefig.facecolor": "black",
    "savefig.edgecolor": "black"
})

# ---- Build the tesseract ----
# A tesseract is just a 4D hypercube. So all 16 vertices in 4D space.
verts4 = np.array([[x, y, z, w]
                   for x in (-1, 1)
                   for y in (-1, 1)
                   for z in (-1, 1)
                   for w in (-1, 1)], dtype=float)

# Connect vertices with edges if they differ by exactly one coordinate
edges = []
for i in range(len(verts4)):
    for j in range(i + 1, len(verts4)):
        if np.sum(np.abs(verts4[i] - verts4[j]) > 1e-6) == 1:
            edges.append((i, j))

# ---- Rotation helper ----
def rotation_matrix_4d(a, b, theta):
    """
    4D rotation matrix around plane defined by axes a and b.
    a,b = indices 0..3
    theta = rotation angle in radians
    """
    R = np.eye(4)
    c, s = math.cos(theta), math.sin(theta)
    R[a, a] = c
    R[b, b] = c
    R[a, b] = -s
    R[b, a] = s
    return R

# ---- Projection helpers ----
def project_4d_to_3d(pts4, perspective=5.5, w_offset=1.0):
    """
    Perspective projection from 4D to 3D.
    The further the w coordinate, the smaller the projected 3D points.
    """
    w = pts4[:, 3] + w_offset
    factor = perspective / (perspective - w)
    return pts4[:, :3] * factor[:, None]

def project_3d_to_2d(pts3, perspective=8.0, z_offset=3.5):
    """
    Perspective projection from 3D to 2D (screen coords).
    The further the z coordinate, the smaller the 2D points.
    """
    z = pts3[:, 2] + z_offset
    factor = perspective / (perspective - z)
    return pts3[:, :2] * factor[:, None]

# ---- Rotation planes ----
# (axis1, axis2, name)
planes = [
    (0, 1, "xy"),
    (0, 2, "xz"),
    (0, 3, "xw"),
    (1, 2, "yz"),
    (1, 3, "yw"),
    (2, 3, "zw"),
]

current_plane = [0]       # using list to make it mutable inside functions
speed = [0.58]            # initial rotation speed

# ---- Figure setup ----
fig, ax = plt.subplots(figsize=(6, 6))
plt.subplots_adjust(bottom=0.25)
ax.set_aspect("equal")
ax.set_facecolor("black")  # plot background
ax.set_xticks([])
ax.set_yticks([])

# ---- Plot elements ----
cmap = plt.cm.turbo                  # super colorful edges
lines = [ax.plot([], [], lw=2.0)[0] for _ in edges]  # empty lines, will update each frame
dots = ax.scatter([], [], s=30, color="white")       # vertices
title = ax.set_title(f"Rotation plane: {planes[current_plane[0]][2]}  |  Speed: {speed[0]:.2f}x",
                     color="white")

theta = [0.0]  # rotation angle accumulator

# ---- Control toggle ----
controls_visible = [True]  # flag to show/hide UI elements

def toggle_controls(event):
    """Press 'h' to hide/show buttons and slider"""
    if event.key.lower() == 'h':
        controls_visible[0] = not controls_visible[0]
        ax_button.set_visible(controls_visible[0])
        ax_slider.set_visible(controls_visible[0])
        fig.canvas.draw_idle()  # force redraw

# ---- Animation update ----
def update(_):
    """Called each frame to rotate, project, color, and redraw the tesseract"""
    a, b, name = planes[current_plane[0]]
    theta[0] += 0.05 * speed[0]   # rotation increment per frame

    # base tilt to make 4D rotation visible from all sides
    R = rotation_matrix_4d(0, 2, math.radians(20)) @ rotation_matrix_4d(1, 3, math.radians(15))
    R = rotation_matrix_4d(a, b, theta[0]) @ R
    pts4 = verts4 @ R.T

    pts3 = project_4d_to_3d(pts4)
    pts2 = project_3d_to_2d(pts3)

    # smooth, rainbow-ish color animation along edges
    t = (math.sin(theta[0] / 2) + 1) / 2
    colors = [cmap((t + i / len(edges)) % 1.0) for i in range(len(edges))]

    for (line, (i, j)), col in zip(zip(lines, edges), colors):
        line.set_data([pts2[i, 0], pts2[j, 0]], [pts2[i, 1], pts2[j, 1]])
        line.set_color(col)

    dots.set_offsets(pts2[:, :2])
    title.set_text(f"Rotation plane: {planes[current_plane[0]][2]}  |  Speed: {speed[0]:.2f}x")
    title.set_color("white")

    # dynamic contour: keep tesseract fully visible
    margin = 0.7
    x_min, x_max = pts2[:, 0].min(), pts2[:, 0].max()
    y_min, y_max = pts2[:, 1].min(), pts2[:, 1].max()
    size = max(x_max - x_min, y_max - y_min) / 2 + margin
    cx, cy = (x_max + x_min) / 2, (y_max + y_min) / 2
    ax.set_xlim(cx - size, cx + size)
    ax.set_ylim(cy - size, cy + size)

    return lines + [dots]

ani = animation.FuncAnimation(fig, update, interval=30, blit=True, cache_frame_data=False)

# ---- UI Controls ----
ax_button = plt.axes([0.1, 0.1, 0.3, 0.075], facecolor="black")
btn = Button(ax_button, "Next Plane", color="dimgray", hovercolor="gray")

def next_plane(_):
    """Switch to the next rotation plane and update the title instantly"""
    current_plane[0] = (current_plane[0] + 1) % len(planes)
    name = planes[current_plane[0]][2]
    title.set_text(f"Rotation plane: {name}  |  Speed: {speed[0]:.2f}x")
    fig.canvas.draw_idle()  # redraw immediately

btn.on_clicked(next_plane)

ax_slider = plt.axes([0.55, 0.1, 0.3, 0.05], facecolor="black")
slider = Slider(ax_slider, "Speed", 0.1, 3.0, valinit=speed[0],
                facecolor="dimgray", handle_style={"facecolor": "white"})

def update_speed(val):
    """Change rotation speed from the slider"""
    speed[0] = val

slider.on_changed(update_speed)

# ---- Keyboard control ----
fig.canvas.mpl_connect("key_press_event", toggle_controls)

# ---- Fullscreen & hide toolbar ----
fig.canvas.manager.toolbar.pack_forget()       # get rid of that annoying bar
figManager = plt.get_current_fig_manager()
figManager.window.attributes('-fullscreen', True)  # fullscreen

plt.show()

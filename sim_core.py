"""
sim_core.py - motion planning (timelines) + 3-D renderer shared by the
interactive simulator (simulate.py) and the video exporter (make_video.py).
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import robot as R

FPS = 25

# ----------------------------------------------------------------------------
# TIMELINE BUILDER
# ----------------------------------------------------------------------------
TUCK_RADIUS = 0.45   # tool radius used when the arm swings between zones


class Timeline:
    """
    Builds a list of frames.  Each frame is a dict describing everything the
    renderer needs: joint vector, cube positions, gripper state, captions...
    """

    def __init__(self, q0=R.Q_HOME, fps=FPS, speed=1.0):
        self.fps = fps
        self.speed = speed
        self.q = np.array(q0, dtype=float)
        self.cubes = np.array([o["pos"] for o in R.OBJECTS], dtype=float)
        self.carry = None
        self.gripper_closed = False
        self.caption = ""
        self.section = ""
        self.show_frames = False
        self.highlight = None
        self.target = None
        self.trace = True
        self.azim = -60.0
        self.azim_rate = 0.0       # deg per second of camera orbit
        self.elev = 22.0
        self.panel = "dh"          # what the right-hand panel shows
        self.frames = []

    # -- helpers -------------------------------------------------------------
    def _n(self, secs):
        return max(2, int(round(secs * self.fps / self.speed)))

    def _push(self, q):
        self.q = np.array(q, dtype=float)
        if self.carry is not None:
            tip = R.fk(self.q)[:3, 3]
            self.cubes[self.carry] = tip - np.array([0, 0, R.CUBE / 2])
        self.azim += self.azim_rate / self.fps
        self.frames.append(dict(
            q=self.q.copy(), cubes=self.cubes.copy(), carry=self.carry,
            gripper_closed=self.gripper_closed, caption=self.caption,
            section=self.section, show_frames=self.show_frames,
            highlight=self.highlight, target=None if self.target is None else np.array(self.target),
            trace=self.trace, azim=self.azim, elev=self.elev, panel=self.panel))

    def tip(self):
        return R.fk(self.q)[:3, 3]

    # -- motion primitives ---------------------------------------------------
    def hold(self, secs):
        for _ in range(self._n(secs)):
            self._push(self.q)

    def move_joints(self, q_goal, secs):
        for q in R.joint_trajectory(self.q, q_goal, self._n(secs))[1:]:
            self._push(q)

    def move_line(self, p_goal, secs):
        for q in R.cartesian_trajectory(self.tip(), p_goal, self._n(secs), self.q)[1:]:
            self._push(q)

    def transfer(self, p_goal, secs=6.0):
        """
        Collision-aware move between work zones: retract the arm to a small
        radius, swing the base + slide the lift, then reach out again.  With
        the arm tucked in (r = 0.45 m) nothing can hit the shelf boards,
        which all start at r > 0.7 m.
        """
        p_cur = self.tip()
        yaw_c = np.arctan2(p_cur[1], p_cur[0])
        yaw_g = np.arctan2(p_goal[1], p_goal[0])
        dyaw = abs((yaw_g - yaw_c + np.pi) % (2 * np.pi) - np.pi)
        if dyaw < np.radians(25):
            self.move_joints(R.ik(p_goal), secs * 0.6)
            return
        z_travel = max(p_cur[2], p_goal[2])
        tuck_c = np.array([TUCK_RADIUS * np.cos(yaw_c), TUCK_RADIUS * np.sin(yaw_c), z_travel])
        tuck_g = np.array([TUCK_RADIUS * np.cos(yaw_g), TUCK_RADIUS * np.sin(yaw_g), z_travel])
        self.move_joints(R.ik(tuck_c), secs * 0.25)
        self.move_joints(R.ik(tuck_g), secs * 0.45)
        self.move_joints(R.ik(p_goal), secs * 0.30)

    def grip(self, idx, secs=1.0):
        self.gripper_closed = True
        self.carry = idx
        self.hold(secs)

    def release(self, secs=1.0):
        self.gripper_closed = False
        self.carry = None
        self.hold(secs)

    # -- high level ----------------------------------------------------------
    def pick_and_place(self, i, shelf_i, k=1.0, label=None):
        obj, shelf = R.OBJECTS[i], R.SHELVES[shelf_i]
        tag = label or f"Cycle {i + 1}/3"
        up = np.array([0, 0, R.APPROACH])
        g = R.grip_point(self.cubes[i])
        s = R.grip_point(R.place_centre(shelf))

        self.target = g
        self.caption = f"{tag}: IK -> move above the {obj['name'].lower()} on the floor"
        self.transfer(g + up, 6.0 * k)
        self.caption = f"{tag}: straight-line vertical descent (Cartesian path + IK every frame)"
        self.move_line(g, 2.2 * k)
        self.caption = f"{tag}: close gripper - {obj['name'].lower()} picked"
        self.grip(i, 1.0 * k)
        self.caption = f"{tag}: vertical lift-off"
        self.move_line(g + up, 2.0 * k)
        self.target = s
        self.caption = f"{tag}: tuck arm, rotate base & raise lift towards {shelf['name']}"
        self.transfer(s + up, 7.0 * k)
        self.caption = f"{tag}: lower onto {shelf['name']} (h = {shelf['h']:.2f} m)"
        self.move_line(s, 2.2 * k)
        self.caption = f"{tag}: open gripper - {obj['name'].lower()} placed"
        self.release(1.0 * k)
        self.caption = f"{tag}: retreat"
        self.move_line(s + up, 1.8 * k)
        self.target = None


def task_timeline(speed=1.0):
    """The complete pick-and-place job (used by the GUI 'Run full task')."""
    tl = Timeline(speed=speed)
    tl.section = "Full pick-and-place task"
    for i in range(3):
        tl.pick_and_place(i, i)
    tl.caption = "Task complete - returning home"
    tl.move_joints(R.Q_HOME, 3.0)
    return tl


# ----------------------------------------------------------------------------
# DRAWING HELPERS
# ----------------------------------------------------------------------------
def box_faces(c, sx, sy, sz):
    x0, x1 = c[0] - sx / 2, c[0] + sx / 2
    y0, y1 = c[1] - sy / 2, c[1] + sy / 2
    z0, z1 = c[2] - sz / 2, c[2] + sz / 2
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    idx = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    return [v[f] for f in idx]


def rotated_box_faces(c, yaw, sx, sy, sz):
    faces = box_faces(np.zeros(3), sx, sy, sz)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return [f @ Rz.T + c for f in faces]


JOINT_COLOURS = ["#9467bd", "#ff7f0e", "#17becf", "#e377c2", "#8c564b"]


# ----------------------------------------------------------------------------
# RENDERER
# ----------------------------------------------------------------------------
class Renderer:
    def __init__(self, fig, rect3d=(0.0, 0.08, 0.62, 0.86), panel=True,
                 rect_table=(0.62, 0.50, 0.37, 0.44), rect_plot=(0.67, 0.17, 0.30, 0.27), caption_y=0.035):
        self.fig = fig
        self.ax = fig.add_axes(rect3d, projection="3d")
        self.history = []
        self.trace_pts = []
        self._build_scene()
        self.has_panel = panel
        if panel:
            self._build_panel(rect_table, rect_plot)
        self.caption = fig.text(rect3d[0] + rect3d[2] / 2, caption_y, "", ha="center", va="center",
                                fontsize=12.5, color="#222",
                                bbox=dict(boxstyle="round,pad=0.4", fc="#fff8dc", ec="#c9b46b"))
        self.section = fig.text(0.015, 0.965, "", ha="left", va="top", fontsize=16,
                                weight="bold", color="#1a3c6e")

    # -- static scene --------------------------------------------------------
    def _build_scene(self):
        ax = self.ax
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_zlim(0, 1.9)
        ax.set_box_aspect((2.4, 2.4, 1.9))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.xaxis.pane.set_facecolor((0.93, 0.93, 0.93, 1))
        ax.yaxis.pane.set_facecolor((0.96, 0.96, 0.96, 1))
        ax.zaxis.pane.set_facecolor((0.96, 0.96, 0.96, 1))

        # floor grid
        g = np.linspace(-1.2, 1.2, 13)
        for v in g:
            ax.plot([v, v], [-1.2, 1.2], [0, 0], color="#d0d0d0", lw=0.6, zorder=0)
            ax.plot([-1.2, 1.2], [v, v], [0, 0], color="#d0d0d0", lw=0.6, zorder=0)

        # base plate
        t = np.linspace(0, 2 * np.pi, 40)
        ax.plot(0.18 * np.cos(t), 0.18 * np.sin(t), np.zeros_like(t), color="#444", lw=2)
        ax.add_collection3d(Poly3DCollection(box_faces([0, 0, 0.02], 0.3, 0.3, 0.04),
                                             facecolor="#777", edgecolor="#333", alpha=0.9))

        # shelves (board + one post at the far edge so the robot side is open)
        for s in R.SHELVES:
            yaw = np.arctan2(s["xy"][1], s["xy"][0])
            c = np.array([*s["xy"], s["h"] - 0.015])
            ax.add_collection3d(Poly3DCollection(
                rotated_box_faces(c, yaw, R.SHELF_SIZE[0], R.SHELF_SIZE[1], 0.03),
                facecolor="#c8a165", edgecolor="#7a5a2b", alpha=0.85))
            post = s["xy"] + 0.15 * np.array([np.cos(yaw), np.sin(yaw)])
            ax.plot([post[0]] * 2, [post[1]] * 2, [0, s["h"] - 0.03], color="#7a5a2b", lw=4)
            ax.text(*(s["xy"] + 0.28 * np.array([np.cos(yaw), np.sin(yaw)])), s["h"] + 0.05,
                    s["name"], fontsize=8, color="#5a3d12", ha="center")

        # floor pick-up markers
        for o in R.OBJECTS:
            p = o["pos"]
            sq = 0.07
            ax.plot([p[0] - sq, p[0] + sq, p[0] + sq, p[0] - sq, p[0] - sq],
                    [p[1] - sq, p[1] - sq, p[1] + sq, p[1] + sq, p[1] - sq],
                    [0.001] * 5, color=o["colour"], lw=1, ls="--")

        # dynamic artists
        self.column_outer, = ax.plot([], [], [], color="#555", lw=11, solid_capstyle="butt")
        self.column_inner, = ax.plot([], [], [], color=JOINT_COLOURS[1], lw=7, solid_capstyle="butt")
        self.arm, = ax.plot([], [], [], color="#2a5599", lw=6, solid_capstyle="round")
        self.wrist, = ax.plot([], [], [], color="#3d7dd8", lw=4, solid_capstyle="round")
        self.joints, = ax.plot([], [], [], "o", ms=9, mfc="white", mec="#1a1a1a", mew=2)
        self.fingers = [ax.plot([], [], [], color="#333", lw=3)[0] for _ in range(2)]
        self.trace, = ax.plot([], [], [], color="#ff7f0e", lw=1.2, alpha=0.7)
        self.target_mk, = ax.plot([], [], [], "x", color="#d62728", ms=11, mew=2.5)
        self.cube_polys = []
        for o in R.OBJECTS:
            pc = Poly3DCollection(box_faces(o["pos"], R.CUBE, R.CUBE, R.CUBE),
                                  facecolor=o["colour"], edgecolor="#111", alpha=0.95)
            ax.add_collection3d(pc)
            self.cube_polys.append(pc)
        self.triads = [[ax.plot([], [], [], color=c, lw=1.8)[0] for c in ("#e41a1c", "#4daf4a", "#377eb8")]
                       for _ in range(R.N_JOINTS + 1)]
        self.triad_labels = [ax.text(0, 0, 0, "", fontsize=8, color="#333") for _ in range(R.N_JOINTS + 1)]

    # -- side panel ----------------------------------------------------------
    def _build_panel(self, rect_table, rect_plot):
        ax = self.fig.add_axes(rect_table)
        ax.axis("off")
        self.panel_ax = ax
        ax.text(0.0, 1.0, "Denavit-Hartenberg parameters (standard)", fontsize=12,
                weight="bold", transform=ax.transAxes, va="top")
        hdr = f"{'link':<5}{'type':<6}{'theta_i':>10}{'d_i [m]':>10}{'a_i [m]':>9}{'alpha_i':>9}"
        ax.text(0.0, 0.89, hdr, family="monospace", fontsize=9.5, transform=ax.transAxes, va="top",
                weight="bold")
        self.dh_rows = [ax.text(0.0, 0.81 - 0.075 * i, "", family="monospace", fontsize=9.5,
                                transform=ax.transAxes, va="top") for i in range(R.N_JOINTS)]
        self.info = ax.text(0.0, 0.40, "", family="monospace", fontsize=9.5, transform=ax.transAxes,
                            va="top", linespacing=1.45)

        p = self.fig.add_axes(rect_plot)
        self.plot_ax = p
        p.set_title("Joint trajectories", fontsize=10)
        p.set_xlabel("time [s]", fontsize=8)
        p.set_ylabel("angle [deg] / d2 [cm]", fontsize=8)
        p.tick_params(labelsize=7)
        p.grid(alpha=0.3)
        labels = ["theta1", "d2 (cm)", "theta3", "theta4", "theta5"]
        self.hist_lines = [p.plot([], [], color=JOINT_COLOURS[i], lw=1.4, label=labels[i])[0]
                           for i in range(R.N_JOINTS)]
        p.legend(fontsize=7, loc="upper left", ncol=5, handlelength=1.0, columnspacing=0.8,
                 bbox_to_anchor=(0, -0.22))
        p.set_ylim(-200, 200)
        p.set_xlim(0, 10)

    def reset_history(self):
        self.history = []
        self.trace_pts = []

    # -- per-frame update ----------------------------------------------------
    def draw(self, f, t=None):
        q = f["q"]
        frames = R.fk_all(q)
        P = np.array([T[:3, 3] for T in frames])

        self.column_outer.set_data_3d([0, 0], [0, 0], [0.04, R.L0])
        self.column_inner.set_data_3d([0, 0], [0, 0], [R.L0, P[2, 2]])
        self.arm.set_data_3d(P[2:5, 0], P[2:5, 1], P[2:5, 2])
        self.wrist.set_data_3d(P[4:6, 0], P[4:6, 1], P[4:6, 2])
        self.joints.set_data_3d(P[1:5, 0], P[1:5, 1], P[1:5, 2])

        # gripper fingers (in the plane perpendicular to the arm)
        T5 = frames[-1]
        tip, xdir, ydir = T5[:3, 3], T5[:3, 0], T5[:3, 2]
        w = (R.CUBE / 2 + 0.005) if f["gripper_closed"] else 0.08
        for k, s in enumerate((-1, 1)):
            base = tip - 0.02 * xdir + s * w * ydir
            end = tip + 0.06 * xdir + s * w * ydir
            root = tip - 0.02 * xdir
            pts = np.array([root, base, end])
            self.fingers[k].set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])

        tip_draw = tip
        if f["trace"]:
            self.trace_pts.append(tip_draw.copy())
            tp = np.array(self.trace_pts[-900:])
            self.trace.set_data_3d(tp[:, 0], tp[:, 1], tp[:, 2])
        else:
            self.trace.set_data_3d([], [], [])

        if f["target"] is not None:
            self.target_mk.set_data_3d([f["target"][0]], [f["target"][1]], [f["target"][2]])
        else:
            self.target_mk.set_data_3d([], [], [])

        for pc, c in zip(self.cube_polys, f["cubes"]):
            pc.set_verts(box_faces(c, R.CUBE, R.CUBE, R.CUBE))

        L = 0.14
        for i, (T, tri, lab) in enumerate(zip(frames, self.triads, self.triad_labels)):
            vis = f["show_frames"]
            o = T[:3, 3]
            for k, line in enumerate(tri):
                e = o + L * T[:3, k]
                line.set_data_3d([o[0], e[0]], [o[1], e[1]], [o[2], e[2]])
                line.set_visible(vis)
            lab.set_position_3d(o + np.array([0.03, 0.03, 0.03]))
            lab.set_text(f"{{{i}}}" if vis else "")

        self.ax.view_init(elev=f["elev"], azim=f["azim"])
        self.caption.set_text(f["caption"])
        self.caption.set_visible(bool(f["caption"]))
        self.section.set_text(f["section"])

        if self.has_panel:
            self._draw_panel(f, q, P, t)

    def _draw_panel(self, f, q, P, t):
        names = ["1", "2", "3", "4", "5"]
        for i, (row, txt) in enumerate(zip(R.DH_TABLE, self.dh_rows)):
            if row["type"] == "R":
                th = f"{np.degrees(row['theta'] + q[i]):+7.1f}*"
                d = f"{row['d']:.2f}"
            else:
                th = f"{np.degrees(row['theta']):+7.1f}"
                d = f"{row['d'] + q[i]:.3f}*"
            txt.set_text(f"{names[i]:<5}{row['type']:<6}{th:>10}{d:>10}{row['a']:>9.2f}"
                         f"{np.degrees(row['alpha']):>8.0f}")
            hl = f["highlight"] == i
            txt.set_color(JOINT_COLOURS[i] if hl else "#222")
            txt.set_weight("bold" if hl else "normal")
            txt.set_bbox(dict(fc="#fff2cc", ec="none", pad=1.5) if hl else None)

        tip = P[-1]
        held = "-" if f["carry"] is None else R.OBJECTS[f["carry"]]["name"]
        self.info.set_text(
            "* = joint variable\n"
            f"Tool tip  x={tip[0]:+.3f}  y={tip[1]:+.3f}  z={tip[2]:+.3f} m\n"
            f"Tool pitch {np.degrees(R.tool_pitch(q)):+.1f} deg   "
            f"manipulability w={R.manipulability(q):.3f}\n"
            f"Gripper {'CLOSED' if f['gripper_closed'] else 'open'}   holding: {held}")

        if t is not None:
            self.history.append((t, *np.degrees(q[[0]]), q[1] * 100, *np.degrees(q[2:])))
            h = np.array(self.history)
            for i, line in enumerate(self.hist_lines):
                line.set_data(h[:, 0], h[:, i + 1])
            t0 = max(0, t - 20)
            self.plot_ax.set_xlim(t0, max(t0 + 20, t + 0.5))

"""
simulate.py - interactive front panel for the R-P-R-R-R manipulator.

    python simulate.py

Buttons
    Home / Floor / Shelf 1 / Shelf 2 / Shelf 3 : animate the robot (inverse
        kinematics + smooth quintic trajectory) to each required position
    Run full task   : pick the three cubes off the floor and place one on
                      each shelf
    Frames on/off   : show the D-H coordinate frames {0}..{5}
    Reset           : put the cubes back on the floor, robot home
Sliders
    Drive each joint directly (forward kinematics).
Target box
    Type "x, y, z" (metres) and press Enter: the IK solver moves the tool
    tip there with the gripper pointing down (or reports it is unreachable).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, TextBox

import robot as R
from sim_core import Timeline, Renderer, task_timeline, FPS


class App:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 8.2))
        try:
            self.fig.canvas.manager.set_window_title("PDE4431 CW2 - R-P-R-R-R manipulator simulator")
        except Exception:
            pass
        self.r = Renderer(self.fig, rect3d=(0.0, 0.25, 0.60, 0.70),
                          rect_table=(0.62, 0.58, 0.37, 0.38),
                          rect_plot=(0.66, 0.33, 0.31, 0.20), caption_y=0.235)
        self.queue = []
        self.t = 0.0
        self.show_frames = False
        self._sync = False

        base = Timeline()
        base.section = "Interactive simulator"
        base.caption = "Click a button, move a slider, or type a target"
        base.hold(0.04)
        self.state = base.frames[-1]

        # ---------- buttons ---------------------------------------------------
        labels = [("Home", self.go_home), ("Floor", lambda e: self.go_target(-1)),
                  ("Shelf 1", lambda e: self.go_target(0)), ("Shelf 2", lambda e: self.go_target(1)),
                  ("Shelf 3", lambda e: self.go_target(2)), ("Run full task", self.run_task),
                  ("Frames on/off", self.toggle_frames), ("Reset", self.reset)]
        self.buttons = []
        w, gap, x = 0.105, 0.012, 0.02
        for text, cb in labels:
            ax = self.fig.add_axes([x, 0.155, w, 0.05])
            b = Button(ax, text, color="#e8eef7" if "task" not in text else "#ffd9a8",
                       hovercolor="#c5d5ee")
            b.on_clicked(cb)
            self.buttons.append(b)
            x += w + gap

        # ---------- joint sliders -------------------------------------------
        names = ["theta1 [deg]", "d2 [m]", "theta3 [deg]", "theta4 [deg]", "theta5 [deg]"]
        self.sliders = []
        for i, nm in enumerate(names):
            col, row = i % 3, i // 3
            ax = self.fig.add_axes([0.07 + col * 0.31, 0.085 - row * 0.05, 0.2, 0.03])
            lo, hi = R.JOINT_LIMITS[i]
            if R.DH_TABLE[i]["type"] == "R":
                s = Slider(ax, nm, np.degrees(lo), np.degrees(hi), valinit=np.degrees(R.Q_HOME[i]))
            else:
                s = Slider(ax, nm, lo, hi, valinit=R.Q_HOME[i])
            s.on_changed(self.on_slider)
            self.sliders.append(s)

        ax = self.fig.add_axes([0.72, 0.035, 0.16, 0.04])
        self.box = TextBox(ax, "IK target x, y, z  ", initial="0.7, 0.3, 0.6")
        self.box.on_submit(self.on_target)

        self.timer = self.fig.canvas.new_timer(interval=int(1000 / FPS))
        self.timer.add_callback(self.tick)
        self.timer.start()
        self.render(self.state)

    # ---------------------------------------------------------------------
    def timeline(self):
        tl = Timeline(q0=self.state["q"])
        tl.cubes = self.state["cubes"].copy()
        tl.show_frames = self.show_frames
        tl.azim, tl.elev = self.r.ax.azim, self.r.ax.elev   # keep the user's camera
        tl.section = "Interactive simulator"
        return tl

    def play(self, tl):
        self.queue = list(tl.frames)

    def go_home(self, _=None):
        tl = self.timeline()
        tl.caption = "Returning to home pose"
        tl.move_joints(R.Q_HOME, 2.5)
        self.play(tl)

    def go_target(self, k):
        tl = self.timeline()
        if k < 0:
            p, name = R.grip_point(R.OBJECTS[1]["pos"]), "Floor"
        else:
            s = R.SHELVES[k]
            p, name = R.grip_point(R.place_centre(s)), s["name"]
        q = R.ik(p)
        tl.target = p
        tl.caption = (f"{name}: th1={np.degrees(q[0]):.0f}  d2={q[1]:.2f} m  th3={np.degrees(q[2]):.0f}  "
                      f"th4={np.degrees(q[3]):.0f}  th5={np.degrees(q[4]):.0f} deg")
        tl.transfer(p, 5.0)
        tl.hold(0.5)
        self.play(tl)

    def run_task(self, _=None):
        tl = self.timeline()
        tl.cubes = np.array([o["pos"] for o in R.OBJECTS], dtype=float)
        tl.section = "Full pick-and-place task"
        for i in range(3):
            tl.pick_and_place(i, i)
        tl.caption = "Task complete - returning home"
        tl.move_joints(R.Q_HOME, 3.0)
        self.r.trace_pts = []
        self.play(tl)

    def toggle_frames(self, _=None):
        self.show_frames = not self.show_frames
        for f in self.queue:
            f["show_frames"] = self.show_frames
        self.state = dict(self.state, show_frames=self.show_frames)
        self.render(self.state)

    def reset(self, _=None):
        tl = Timeline()
        tl.section = "Interactive simulator"
        tl.caption = "Scene reset"
        tl.show_frames = self.show_frames
        tl.azim, tl.elev = self.r.ax.azim, self.r.ax.elev
        tl.hold(0.04)
        self.queue = []
        self.r.reset_history()
        self.t = 0.0
        self.state = tl.frames[-1]
        self.render(self.state)

    def on_target(self, text):
        try:
            p = np.array([float(v) for v in text.replace(";", ",").split(",")])
            assert p.size == 3
            tl = self.timeline()
            q = R.ik(p)
            tl.target = p
            tl.caption = (f"IK target {np.round(p, 3)} -> th1={np.degrees(q[0]):.0f}  d2={q[1]:.2f}  "
                          f"th3={np.degrees(q[2]):.0f}  th4={np.degrees(q[3]):.0f}  th5={np.degrees(q[4]):.0f}")
            tl.transfer(p, 4.0)
            self.play(tl)
        except R.IKError as e:
            self.state = dict(self.state, caption=f"Unreachable: {e}")
            self.render(self.state)
        except Exception:
            self.state = dict(self.state, caption="Type three numbers, e.g. 0.7, 0.3, 0.6")
            self.render(self.state)

    def on_slider(self, _):
        if self._sync:
            return
        self.queue = []
        q = np.array([np.radians(s.val) if R.DH_TABLE[i]["type"] == "R" else s.val
                      for i, s in enumerate(self.sliders)])
        st = dict(self.state, q=q, target=None, carry=None,
                  caption="Forward kinematics: joints set by the sliders")
        self.state = st
        self.render(st)

    # ---------------------------------------------------------------------
    def tick(self):
        if not self.queue:
            return
        f = self.queue.pop(0)
        f["azim"], f["elev"] = self.r.ax.azim, self.r.ax.elev    # user may rotate with the mouse
        self.state = f
        self.render(f)

    def render(self, f):
        self.t += 1.0 / FPS
        self.r.draw(f, t=self.t)
        self._sync = True
        for i, s in enumerate(self.sliders):
            v = np.degrees(f["q"][i]) if R.DH_TABLE[i]["type"] == "R" else f["q"][i]
            s.set_val(v)
        self._sync = False
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    app = App()
    plt.show()

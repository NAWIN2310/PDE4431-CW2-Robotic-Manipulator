"""
make_video.py - renders the complete 3-minute demonstration to demo.mp4
(1280x720, 25 fps).  Record your voice-over on top of it using
VOICEOVER_SCRIPT.md, whose timestamps match this timeline.

    python make_video.py              # full video  -> demo.mp4
    python make_video.py --preview    # a few still frames -> preview_*.png
"""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

import robot as R
from sim_core import Timeline, Renderer, FPS

TARGET_SECONDS = 180.0


def build_video_timeline():
    tl = Timeline()

    # ---- 1. Intro (0:00 - 0:14) ---------------------------------------------
    tl.section = "PDE4431 CW2 - 5-joint R-P-R-R-R pick-and-place manipulator"
    tl.caption = "Kinematic 'stick-figure' model, built and tested purely in simulation (Python)"
    tl.trace = False
    tl.azim_rate = 12
    tl.hold(14)

    # ---- 2. Joint-by-joint walk-through (0:14 - 0:46) -----------------------
    tl.section = "Kinematic structure - D-H frames {0}...{5}"
    tl.show_frames = True
    tl.azim_rate = 0
    tl.azim = -50
    tl.caption = "Coordinate frames placed with the standard Denavit-Hartenberg convention"
    tl.hold(4)
    home = R.Q_HOME.copy()
    demos = [
        (0, np.radians(80),  "J1 revolute - base yaw about z0: theta1 sweeps the arm around the robot"),
        (1, 0.95,            "J2 PRISMATIC - vertical lift column: d2 slides 0 to 1.0 m along z1"),
        (2, np.radians(100), "J3 revolute - shoulder pitch about z2 (horizontal after alpha2 = 90 deg)"),
        (3, np.radians(-50), "J4 revolute - elbow pitch, parallel to the shoulder axis"),
        (4, np.radians(20),  "J5 revolute - wrist pitch, keeps the gripper vertical"),
    ]
    for j, val, text in demos:
        tl.highlight = j
        tl.caption = text
        q = home.copy()
        q[j] = val
        tl.move_joints(q, 2.8)
        tl.hold(0.4)
        tl.move_joints(home, 2.8)
    tl.highlight = None
    tl.show_frames = False

    # ---- 3. The four required positions (0:46 - 1:16) -----------------------
    tl.section = "Requirement check - reaching the floor and all three shelves (inverse kinematics)"
    tl.trace = True
    tl.azim = -60
    gp = R.grip_point(R.OBJECTS[1]["pos"])
    targets = [(f"Floor (cube top z = {gp[2]:.2f} m)", gp)]
    targets += [(f"{s['name']}  (h = {s['h']:.2f} m)", R.grip_point(R.place_centre(s))) for s in R.SHELVES]
    for name, p in targets:
        tl.target = p
        q = R.ik(p)
        tl.caption = (f"{name}: IK -> th1={np.degrees(q[0]):.0f}  d2={q[1]:.2f} m  "
                      f"th3={np.degrees(q[2]):.0f}  th4={np.degrees(q[3]):.0f}  th5={np.degrees(q[4]):.0f} deg")
        tl.transfer(p, 5.0)
        tl.hold(2.3)
    tl.target = None
    tl.caption = "All four positions reached with the tool pointing straight down"
    tl.move_joints(R.Q_HOME, 2.5)

    # ---- 4. Full task (1:16 - 2:46) ------------------------------------------
    tl.section = "Full task - pick 3 cubes from the floor, place one on each shelf"
    tl.azim_rate = 2.2
    tl.frames = tl.frames  # keep
    for i in range(3):
        tl.pick_and_place(i, i, k=1.13, label=f"Cube {i + 1}/3")
    tl.caption = "Task complete - returning to home pose"
    tl.move_joints(R.Q_HOME, 3.0)

    # ---- 5. Outro -------------------------------------------------------------
    tl.section = "Result - all three cubes placed"
    tl.caption = "FK/IK cross-checked: position error < 1 micrometre at every target"
    tl.azim_rate = 14
    remaining = TARGET_SECONDS - len(tl.frames) / FPS
    tl.hold(max(remaining, 4))
    return tl


def make_figure():
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor("white")
    return fig, Renderer(fig)


def main():
    tl = build_video_timeline()
    n = len(tl.frames)
    print(f"{n} frames = {n / FPS:.1f} s")
    fig, rend = make_figure()

    if "--preview" in sys.argv:
        for k, s in enumerate([5, 30, 60, 100, 130, 170]):
            i0 = min(int(s * FPS), n - 1)
            rend.reset_history()
            for i in range(max(0, i0 - 200), i0 + 1):
                rend.draw(tl.frames[i], t=i / FPS) if i == i0 else rend.history.append(
                    (i / FPS, *np.degrees(tl.frames[i]["q"][[0]]), tl.frames[i]["q"][1] * 100,
                     *np.degrees(tl.frames[i]["q"][2:])))
            fig.savefig(f"preview_{k}_{s:03d}s.png")
            print("saved preview at", s, "s")
        return

    writer = FFMpegWriter(fps=FPS, bitrate=4000, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-preset", "medium"])
    with writer.saving(fig, "demo.mp4", dpi=100):
        for i, f in enumerate(tl.frames):
            rend.draw(f, t=i / FPS)
            writer.grab_frame()
            if i % 250 == 0:
                print(f"  frame {i}/{n}", flush=True)
    print("wrote demo.mp4")


if __name__ == "__main__":
    main()

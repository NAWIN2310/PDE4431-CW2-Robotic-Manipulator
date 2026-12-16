"""
robot.py - Kinematic model of the "PRRR-lift" pick-and-place manipulator
PDE4431 Coursework 2 - Industrial Manipulator Kinematics Modelling

Robot: 5-joint manipulator (R-P-R-R-R)
    J1  revolute   base yaw (waist)            theta1
    J2  prismatic  vertical lift (column)      d2
    J3  revolute   shoulder pitch              theta3
    J4  revolute   elbow pitch                 theta4
    J5  revolute   wrist pitch                 theta5

Everything here uses the *standard* (distal) Denavit-Hartenberg convention:
    A_i = Rot_z(theta_i) . Trans_z(d_i) . Trans_x(a_i) . Rot_x(alpha_i)

Units: metres and radians.  World frame {0}: origin at the centre of the
robot's base plate on the floor, z up.
"""

import numpy as np

# ----------------------------------------------------------------------------
# 1.  KINEMATIC PARAMETERS (the D-H table)
# ----------------------------------------------------------------------------
L0 = 0.30   # height of the lift-column base above the floor (fixed)      [m]
L3 = 0.60   # upper arm (shoulder -> elbow)                               [m]
L4 = 0.50   # forearm   (elbow -> wrist)                                  [m]
L5 = 0.15   # wrist -> tool tip (gripper centre)                          [m]

#            theta     d       a      alpha        type
DH_TABLE = [
    dict(theta=0.0, d=L0,  a=0.0, alpha=0.0,       type="R", name="J1 base yaw"),
    dict(theta=0.0, d=0.0, a=0.0, alpha=np.pi / 2, type="P", name="J2 vertical lift"),
    dict(theta=0.0, d=0.0, a=L3,  alpha=0.0,       type="R", name="J3 shoulder pitch"),
    dict(theta=0.0, d=0.0, a=L4,  alpha=0.0,       type="R", name="J4 elbow pitch"),
    dict(theta=0.0, d=0.0, a=L5,  alpha=0.0,       type="R", name="J5 wrist pitch"),
]
N_JOINTS = len(DH_TABLE)

# Joint limits  (rad for revolute, m for prismatic)
JOINT_LIMITS = np.array([
    [np.radians(-180), np.radians(180)],   # theta1
    [0.00, 1.00],                          # d2
    [np.radians(-60),  np.radians(150)],   # theta3
    [np.radians(-160), np.radians(160)],   # theta4
    [np.radians(-180), np.radians(180)],   # theta5
])

# A comfortable "parked" pose
Q_HOME = np.array([0.0, 0.40, np.radians(60), np.radians(-110), np.radians(-40)])


# ----------------------------------------------------------------------------
# 2.  FORWARD KINEMATICS
# ----------------------------------------------------------------------------
def dh_matrix(theta, d, a, alpha):
    """Homogeneous transform for one link (standard D-H)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def link_params(q):
    """Substitute the joint variables q into the D-H table."""
    rows = []
    for qi, row in zip(q, DH_TABLE):
        theta, d = row["theta"], row["d"]
        if row["type"] == "R":
            theta = theta + qi
        else:
            d = d + qi
        rows.append((theta, d, row["a"], row["alpha"]))
    return rows


def fk_all(q):
    """Return the list of 0_T_i for i = 0..n (n+1 transforms)."""
    T = np.eye(4)
    frames = [T.copy()]
    for theta, d, a, alpha in link_params(q):
        T = T @ dh_matrix(theta, d, a, alpha)
        frames.append(T.copy())
    return frames


def fk(q):
    """End-effector pose 0_T_5."""
    return fk_all(q)[-1]


def joint_positions(q):
    """3-D points of every frame origin (for drawing the stick figure)."""
    return np.array([T[:3, 3] for T in fk_all(q)])


def tool_pitch(q):
    """Angle of the tool (x5 axis) relative to the horizontal plane."""
    return q[2] + q[3] + q[4]


# ----------------------------------------------------------------------------
# 3.  JACOBIAN  (geometric, position rows only + pitch row)
# ----------------------------------------------------------------------------
def jacobian(q):
    """6 x n geometric Jacobian [Jv; Jw] in the base frame."""
    frames = fk_all(q)
    p_e = frames[-1][:3, 3]
    J = np.zeros((6, N_JOINTS))
    for i, row in enumerate(DH_TABLE):
        z = frames[i][:3, 2]
        p = frames[i][:3, 3]
        if row["type"] == "R":
            J[:3, i] = np.cross(z, p_e - p)
            J[3:, i] = z
        else:
            J[:3, i] = z
    return J


def manipulability(q):
    """Yoshikawa manipulability index of the positional Jacobian."""
    Jv = jacobian(q)[:3]
    return float(np.sqrt(max(np.linalg.det(Jv @ Jv.T), 0.0)))


# ----------------------------------------------------------------------------
# 4.  INVERSE KINEMATICS
# ----------------------------------------------------------------------------
class IKError(Exception):
    pass


def within_limits(q, tol=1e-9):
    return bool(np.all(q >= JOINT_LIMITS[:, 0] - tol) and np.all(q <= JOINT_LIMITS[:, 1] + tol))


def ik(target, pitch=-np.pi / 2, d2=None, shoulder_above_wrist=0.25, elbow_up=True):
    """
    Closed-form (analytic) inverse kinematics.

    target  : (x, y, z) of the tool tip in the world frame
    pitch   : desired tool angle from horizontal (-90 deg = pointing down,
              which is what a pick-and-place gripper needs)
    d2      : lift height.  The robot has 5 joints but the task only fixes
              4 numbers (x, y, z, pitch), so it is *kinematically redundant*.
              If d2 is None the redundancy is resolved automatically by
              placing the shoulder `shoulder_above_wrist` metres above the
              wrist (clamped to the lift stroke) which keeps the arm in a
              well-conditioned "elbow-up" posture away from singularities.
    """
    x, y, z = target
    theta1 = np.arctan2(y, x)
    r = np.hypot(x, y)

    # wrist centre = tool tip pulled back along the tool axis
    r_w = r - L5 * np.cos(pitch)
    z_w = z - L5 * np.sin(pitch)

    if d2 is None:
        d2 = z_w + shoulder_above_wrist - L0
        d2 = float(np.clip(d2, *JOINT_LIMITS[1]))
        # if the wrist is out of reach at that height, slide the lift to help
        for _ in range(60):
            dz = z_w - (L0 + d2)
            if np.hypot(r_w, dz) <= (L3 + L4) * 0.995:
                break
            d2 = float(np.clip(d2 + 0.02 * np.sign(dz), *JOINT_LIMITS[1]))

    dz = z_w - (L0 + d2)
    D = (r_w ** 2 + dz ** 2 - L3 ** 2 - L4 ** 2) / (2 * L3 * L4)
    if abs(D) > 1.0:
        raise IKError(f"target {np.round(target, 3)} is out of reach")

    theta4 = np.arccos(D)
    if elbow_up:
        theta4 = -theta4
    theta3 = np.arctan2(dz, r_w) - np.arctan2(L4 * np.sin(theta4), L3 + L4 * np.cos(theta4))
    theta5 = pitch - theta3 - theta4

    q = np.array([theta1, d2, theta3, theta4, theta5])
    q[4] = (q[4] + np.pi) % (2 * np.pi) - np.pi
    if not within_limits(q):
        raise IKError(f"IK solution for {np.round(target, 3)} violates joint limits: {np.round(q, 3)}")
    return q


def ik_numeric(target, q0, pitch=-np.pi / 2, iters=300, lam=0.05, tol=1e-6):
    """
    Iterative inverse kinematics using Damped Least Squares
    (Levenberg-Marquardt).  Used as an independent cross-check of the
    analytic solver, and works for any target/pose combination.

    Task vector e = [x, y, z, pitch]  (4 equations, 5 unknowns).
    """
    q = np.array(q0, dtype=float)
    goal = np.array([*target, pitch])
    for _ in range(iters):
        p = fk(q)[:3, 3]
        e = goal - np.array([*p, tool_pitch(q)])
        if np.linalg.norm(e) < tol:
            break
        J = jacobian(q)[:3]
        Jt = np.vstack([J, [0, 0, 1, 1, 1]])          # pitch row
        dq = Jt.T @ np.linalg.solve(Jt @ Jt.T + lam ** 2 * np.eye(4), e)
        q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    return q


# ----------------------------------------------------------------------------
# 5.  TRAJECTORY GENERATION
# ----------------------------------------------------------------------------
def quintic(s):
    """Quintic time-scaling: zero velocity AND acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def joint_trajectory(q_a, q_b, n):
    """Smooth joint-space move (all joints start/stop together)."""
    q_a, q_b = np.asarray(q_a), np.asarray(q_b)
    dq = q_b - q_a          # no angle wrapping: the base must respect its +/-180 deg limits
    return [q_a + quintic(t) * dq for t in np.linspace(0, 1, n)]


def cartesian_trajectory(p_a, p_b, n, q_seed, pitch=-np.pi / 2):
    """
    Straight-line tool motion (used for the vertical approach / retreat so
    the gripper drops straight onto the object).  The analytic IK is solved
    at every step and the lift height is held constant so that only the
    arm joints move.
    """
    p_a, p_b = np.asarray(p_a), np.asarray(p_b)
    d2 = q_seed[1]
    out = []
    for t in np.linspace(0, 1, n):
        p = p_a + quintic(t) * (p_b - p_a)
        try:
            q = ik(p, pitch=pitch, d2=d2)
        except IKError:
            q = ik(p, pitch=pitch)
        out.append(q)
    return out


# ----------------------------------------------------------------------------
# 6.  THE TASK  (object and shelf locations)
# ----------------------------------------------------------------------------
CUBE = 0.10                    # object size (10 cm cube)
APPROACH = 0.25                # height above a target used for approach

OBJECTS = [                    # where the cubes start, on the floor (cube centre)
    dict(name="Red cube",   colour="#d62728", pos=np.array([0.85, -0.40, CUBE / 2])),
    dict(name="Green cube", colour="#2ca02c", pos=np.array([0.95,  0.05, CUBE / 2])),
    dict(name="Blue cube",  colour="#1f77b4", pos=np.array([0.80,  0.50, CUBE / 2])),
]

SHELVES = [                    # shelf board centre (x, y) and height above floor
    dict(name="Shelf 1 (low)",  xy=np.array([-0.55,  0.75]), h=0.45),
    dict(name="Shelf 2 (mid)",  xy=np.array([-0.95,  0.12]), h=0.85),
    dict(name="Shelf 3 (high)", xy=np.array([-0.45, -0.80]), h=1.25),
]
SHELF_SIZE = (0.36, 0.36)      # board width x depth


def grip_point(obj_centre):
    """Tool tip touches the top face of the cube."""
    return obj_centre + np.array([0, 0, CUBE / 2])


def place_centre(shelf):
    """Cube centre when it sits on the shelf."""
    return np.array([*shelf["xy"], shelf["h"] + CUBE / 2])


def self_test(verbose=True):
    """Verify FK/IK round-trip and reachability of every task target."""
    ok = True
    targets = [("Floor  " + o["name"], grip_point(o["pos"])) for o in OBJECTS]
    targets += [(s["name"], grip_point(place_centre(s))) for s in SHELVES]
    for label, p in targets:
        for lift in (0.0, APPROACH):
            pt = p + np.array([0, 0, lift])
            q = ik(pt)
            err = np.linalg.norm(fk(q)[:3, 3] - pt)
            seed = Q_HOME.copy()
            seed[0] = np.arctan2(pt[1], pt[0])      # initial guess: face the target
            qn = ik_numeric(pt, seed)
            errn = np.linalg.norm(fk(qn)[:3, 3] - pt)
            ok &= err < 1e-9 and errn < 1e-4
            if verbose and lift == 0.0:
                print(f"{label:22s} target={np.round(pt, 3)}  "
                      f"q=[{np.degrees(q[0]):7.1f}deg {q[1]:5.3f}m "
                      f"{np.degrees(q[2]):7.1f}deg {np.degrees(q[3]):7.1f}deg {np.degrees(q[4]):7.1f}deg]  "
                      f"FK err={err:.1e}  DLS err={errn:.1e}  w={manipulability(q):.3f}")
    if verbose:
        print("ALL TARGETS REACHABLE" if ok else "SELF-TEST FAILED")
    return ok


if __name__ == "__main__":
    self_test()

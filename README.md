# PDE4431 Coursework 2 – Industrial Manipulator Kinematics Modelling

**A 5-joint R-P-R-R-R pick-and-place manipulator, designed and validated purely in simulation (Python)**

▶️ **Video demonstration (YouTube):** [https://youtu.be/REPLACE_WITH_YOUR_VIDEO_ID](https://youtu.be/REPLACE_WITH_YOUR_VIDEO_ID)

![Full pick-and-place task](images/task.png)

---

## 1. The task

Pick up three objects (10 cm cubes) from the floor and place one on each of three shelves at different heights and positions around the robot. The robot is bolted to the floor and is modelled as a kinematic "stick figure". The simulation shows that the end-effector (tool tip) reaches every required position with the correct orientation (gripper pointing straight down).

| Item | Position (x, y) [m] | Height [m] |
|---|---|---|
| Red cube (floor) | (0.85, −0.40) | 0 (floor) |
| Green cube (floor) | (0.95, 0.05) | 0 (floor) |
| Blue cube (floor) | (0.80, 0.50) | 0 (floor) |
| Shelf 1 – low | (−0.55, 0.75) | 0.45 |
| Shelf 2 – mid | (−0.95, 0.12) | 0.85 |
| Shelf 3 – high | (−0.45, −0.80) | 1.25 |

The floor pick-ups are in front of the robot and the shelves are behind it and to its sides, so the robot must use its full working envelope: about 300° of base rotation and 1.25 m of height difference.

## 2. Robot design

The robot is a **cylindrical-style manipulator with an articulated arm**, similar to a palletising or warehouse-picking robot:

| Joint | Type | Function | Range |
|---|---|---|---|
| J1 | Revolute | Base yaw (waist) – rotates the whole robot about the vertical axis | ±180° |
| J2 | **Prismatic** | Vertical lift column – raises the arm | 0 – 1.00 m |
| J3 | Revolute | Shoulder pitch | −60° to +150° |
| J4 | Revolute | Elbow pitch | ±160° |
| J5 | Revolute | Wrist pitch – keeps the gripper vertical | ±180° |

**Why this layout?**

* The **prismatic lift** separates *height* from *reach*: the same arm posture can be used at floor level and at 1.25 m, so the arm always works in a well-conditioned region (manipulability w ≈ 0.48–0.71 at every target, far from singular).
* The **three parallel pitch joints** (J3, J4, J5) form a planar 3R arm. Shoulder and elbow position the wrist, and the wrist sets the tool angle. The gripper can therefore stay vertical for a straight-down approach, which is essential for placing an object on a shelf.
* With the base yaw the robot can serve targets all around it.

**Link lengths:** column base L0 = 0.30 m, upper arm L3 = 0.60 m, forearm L4 = 0.50 m, wrist-to-tool L5 = 0.15 m. The horizontal reach is about 1.2 m and the maximum tool height is about 2.4 m. This is a realistic size for an industrial cell.

### 2.1 Coordinate frames and origin

* World / base frame {0}: origin at the centre of the base plate **on the floor**, z₀ pointing **up**, x₀ pointing towards the floor pick-up area.
* Frame {1} sits on top of the fixed column base (z = 0.30 m). Frame {2} slides along z₁ with the lift. α₂ = 90° turns z₂ horizontal so that it becomes the shoulder axis.
* Frames {3}, {4} and {5} lie at the elbow, wrist and tool tip, with all their z-axes parallel (horizontal pitch axes).

### 2.2 Denavit–Hartenberg parameters (standard / distal convention)

Aᵢ = Rot_z(θᵢ) · Trans_z(dᵢ) · Trans_x(aᵢ) · Rot_x(αᵢ)    (* = joint variable)

| Link i | Joint type | θᵢ | dᵢ [m] | aᵢ [m] | αᵢ |
|---|---|---|---|---|---|
| 1 | R | θ₁* | 0.30 | 0 | 0° |
| 2 | P | 0 | d₂* | 0 | +90° |
| 3 | R | θ₃* | 0 | 0.60 | 0° |
| 4 | R | θ₄* | 0 | 0.50 | 0° |
| 5 | R | θ₅* | 0 | 0.15 | 0° |

Forward kinematics: ⁰T₅ = A₁ A₂ A₃ A₄ A₅. These are the "Kinematic Parameters" input to the code (`DH_TABLE` in `robot.py`). Change a value there and the FK, IK, Jacobian, GUI and video all update.

![D-H frames](images/frames.png)

## 3. Kinematics implemented

### 3.1 Forward kinematics
`fk_all(q)` multiplies the link transforms and returns every frame. The frames are used to draw the stick figure and the D-H coordinate frames.

### 3.2 Inverse kinematics (closed form)
For a tool-tip target (x, y, z) and tool pitch φ (−90° = pointing down):

1. θ₁ = atan2(y, x), r = √(x² + y²)
2. Wrist centre: r_w = r − L5 cos φ, z_w = z − L5 sin φ
3. **Redundancy resolution:** the robot has 5 joints but the task fixes only 4 values (x, y, z, φ). The extra degree of freedom is used to choose d₂ so that the shoulder sits 0.25 m above the wrist, clamped to the stroke of the lift. If the target would otherwise be out of reach, the lift slides to bring it in reach. This keeps the arm in the same comfortable elbow-up posture at every height.
4. Planar 2R solution (law of cosines):
   D = (r_w² + Δz² − L3² − L4²)/(2 L3 L4), θ₄ = −acos D (elbow up),
   θ₃ = atan2(Δz, r_w) − atan2(L4 sin θ₄, L3 + L4 cos θ₄), with Δz = z_w − (L0 + d₂)
5. θ₅ = φ − θ₃ − θ₄

Unreachable targets and joint-limit violations raise an `IKError`.

### 3.3 Numerical IK – Damped Least Squares (independent study)
`ik_numeric()` solves the same problem iteratively with the Levenberg–Marquardt / damped-least-squares update
Δq = Jᵀ(JJᵀ + λ²I)⁻¹ e, using the geometric Jacobian. It cross-checks the analytic solver: both agree to below 1 µm at every target.

### 3.4 Jacobian and manipulability (independent study)
`jacobian(q)` builds the 6×5 geometric Jacobian from the frame z-axes. The Yoshikawa manipulability w = √det(JJᵀ) is shown live in the simulator, so you can see how far the arm is from a singularity.

### 3.5 Trajectory planning (independent study)
* **Quintic time-scaling** s(t) = 10t³ − 15t⁴ + 6t⁵ gives zero velocity *and* zero acceleration at the start and end of every move, so there are no jerky starts.
* **Joint-space moves** for large transfers: all joints start and stop together.
* **Cartesian straight-line moves** for the final approach and retreat. IK is solved at every frame so the cube is lowered *vertically* onto the shelf and lifted vertically off the floor.
* **Collision-aware transfer:** before swinging between zones, the arm tucks in to a 0.45 m radius. Every shelf board starts beyond 0.7 m, so the arm or the carried cube never sweeps through a shelf. All 4,500 video frames were checked automatically: no joint-limit violations, no link below the floor and no link inside a shelf board.

## 4. Verification (`python robot.py`)

```
Floor  Red cube    target=[ 0.85 -0.40 0.10]  q=[ -25.2° 0.200m  10.4° -56.1° -44.3°]  FK err=1e-16  DLS err=8e-07  w=0.714
Floor  Green cube  target=[ 0.95  0.05 0.10]  q=[   3.0° 0.200m   9.4° -53.4° -45.9°]  FK err=9e-17  DLS err=6e-08  w=0.713
Floor  Blue cube   target=[ 0.80  0.50 0.10]  q=[  32.0° 0.200m  10.0° -55.2° -44.8°]  FK err=6e-17  DLS err=9e-07  w=0.714
Shelf 1 (low)      target=[-0.55  0.75 0.55]  q=[ 126.3° 0.650m  11.1° -58.1° -43.0°]  FK err=1e-16  DLS err=4e-07  w=0.713
Shelf 2 (mid)      target=[-0.95  0.12 0.95]  q=[ 172.8° 1.000m  12.9° -54.7° -48.2°]  FK err=7e-17  DLS err=7e-07  w=0.686
Shelf 3 (high)     target=[-0.45 -0.80 1.35]  q=[-119.4° 1.000m  40.6° -63.0° -67.6°]  FK err=0      DLS err=1e-06  w=0.483
ALL TARGETS REACHABLE
```
(The target is the top face of the cube, i.e. where the gripper grips it.)

## 5. Running the code

```bash
pip install -r requirements.txt
python simulate.py      # interactive simulator (front panel)
python robot.py         # kinematics self-test
python make_video.py    # renders the 3-minute demo video -> demo.mp4 (needs ffmpeg)
```

**Simulator front panel (`simulate.py`):**

* **Home / Floor / Shelf 1 / Shelf 2 / Shelf 3**: the robot animates (IK + quintic trajectory) to each required position.
* **Run full task**: the complete pick-and-place sequence for all three cubes.
* **Frames on/off**: shows the D-H coordinate frames {0}–{5}.
* **Joint sliders**: drive each joint directly (forward kinematics).
* **IK target box**: type `x, y, z` and press Enter. The robot moves there, or reports that the target is unreachable.
* Drag with the mouse to rotate the 3-D view. The right-hand panel shows the live D-H table, tool pose, manipulability and joint trajectory plots.

![Simulator](images/gui.png)

## 6. Files

| File | Contents |
|---|---|
| `robot.py` | D-H parameters, FK, analytic and numerical IK, Jacobian, manipulability, trajectory generation, task layout, self-test |
| `sim_core.py` | Motion planner (timeline of pick/place moves) and 3-D renderer |
| `simulate.py` | Interactive front panel (buttons, sliders, IK target box) |
| `make_video.py` | Renders the 3-minute scripted demonstration video |
| `requirements.txt` | Python dependencies (numpy, matplotlib) |

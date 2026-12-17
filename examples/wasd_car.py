"""Simple WASD Car Control in Pure MuJoCo (no ROS2).

What students learn from this script:
1. How MuJoCo separates static robot description (`MjModel`, loaded from XML)
   from live simulation state (`MjData`: positions, velocities, motor commands).
2. How the core robotics control loop works:
       read input -> compute motor commands (`data.ctrl`) -> step physics (`mj_step`) -> render
3. How a 4-wheel differential-drive (skid-steer) car turns using ONLY wheel speeds
   (real wheel-floor friction moves the car — we never teleport or set the car's velocity!).
4. How to read live held keyboard keys (W/A/S/D) with GLFW + MuJoCo rendering.

Controls:
  W / S       Drive forward / backward  (or Up / Down arrows)
  A / D       Turn left / right         (or Left / Right arrows)
  Shift       Speed boost
  Space       Brake (sets all wheel target speeds to 0)
  C           Toggle chase camera / top-down camera
  R           Reset car to starting position
  Q / Esc     Quit

Run (works the same on macOS, Linux, and Windows — no `mjpython` needed):
  uv run python examples/wasd_car.py

Quick non-GUI physics check:
  uv run python examples/wasd_car.py --headless
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import glfw
import mujoco

# Path to the MuJoCo XML (MJCF) robot description file
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "simple_car.xml"

# ---------------------------------------------------------------------------
# Tuning parameters (try editing these to see how the car's handling changes!)
# ---------------------------------------------------------------------------
# Wheel target angular velocity in rad/s.
# Since each wheel has radius R = 0.10 m, linear speed is roughly v = omega * R:
#   16.0 rad/s * 0.10 m ≈ 1.6 m/s
DRIVE_SPEED = 16.0
BOOST_MULTIPLIER = 1.8
TURN_SPEED = 12.0


def set_wheel_commands(data: mujoco.MjData, forward: float, turn: float) -> None:
    """Differential-drive mixing: convert (forward, turn) into 4 wheel speeds.

    In models/simple_car.xml, the 4 <velocity> actuators are defined in order:
      data.ctrl[0] = front-left  wheel speed (rad/s)
      data.ctrl[1] = front-right wheel speed (rad/s)
      data.ctrl[2] = rear-left   wheel speed (rad/s)
      data.ctrl[3] = rear-right  wheel speed (rad/s)

    How differential-drive turning works:
      - Go straight (forward=+16, turn=0)  -> left=+16, right=+16
      - Turn left   (forward=0,   turn=+12)-> left=-12, right=+12 (right pushes forward, left pulls back)
      - Curve right (forward=+16, turn=-12)-> left=+28, right=+4  (left spins faster than right)

    NOTE: We only command wheel joint speeds! MuJoCo's physics engine computes
    motor torques and tire-floor contact friction to move the chassis.
    """
    left_speed = forward - turn
    right_speed = forward + turn

    data.ctrl[0] = left_speed   # front-left
    data.ctrl[1] = right_speed  # front-right
    data.ctrl[2] = left_speed   # rear-left
    data.ctrl[3] = right_speed  # rear-right


def car_yaw(data: mujoco.MjData, car_body_id: int) -> float:
    """Extract the car's 2D heading angle (yaw, in radians) from its 3D orientation.

    MuJoCo stores each body's orientation in `data.xquat[body_id]` as a unit
    quaternion [w, x, y, z]. This standard formula converts it to yaw around +Z:
      yaw = 0       -> facing +X
      yaw = +pi/2   -> facing +Y (turned left)
      yaw = -pi/2   -> facing -Y (turned right)
    """
    w, x, y, z = data.xquat[car_body_id]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def run_headless() -> None:
    """Run a short scripted driving test without opening a window (useful for verification)."""
    # 1. Load static robot model from XML and allocate mutable simulation state
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    # Look up the integer ID of the "car" body so we can read its world position/orientation
    car_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "car")

    # Test sequence: (label, forward_speed, turn_speed, duration_seconds)
    phases = [
        ("W (forward)", DRIVE_SPEED, 0.0, 1.5),
        ("A (turn left)", 0.0, TURN_SPEED, 1.0),
        ("W+D (fwd+right)", DRIVE_SPEED, -TURN_SPEED * 0.6, 1.5),
        ("S (reverse)", -DRIVE_SPEED, 0.0, 1.0),
    ]
    for label, fwd, turn, dur in phases:
        end_t = data.time + dur
        while data.time < end_t:
            set_wheel_commands(data, fwd, turn)
            mujoco.mj_step(model, data)  # advance physics by 1 timestep (0.002 s)
        pos = data.xpos[car_id]
        yaw_deg = math.degrees(car_yaw(data, car_id))
        print(f"{label:16s} -> pos=({pos[0]:+5.2f}, {pos[1]:+5.2f}) m | yaw={yaw_deg:+6.1f} deg")


def run_interactive() -> None:
    """Open a real-time interactive MuJoCo + GLFW window with WASD driving controls."""
    # -----------------------------------------------------------------------
    # 1. Load the MuJoCo model (blueprint) and create data (live physics state)
    # -----------------------------------------------------------------------
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    car_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "car")

    # -----------------------------------------------------------------------
    # 2. Create a GLFW OpenGL window
    #    We use GLFW directly (instead of `mujoco.viewer.launch_passive`) for
    #    two reasons:
    #      a) `glfw.get_key()` tells us whether a key is currently HELD down,
    #         so holding W + D simultaneously drives forward while turning.
    #      b) MuJoCo's built-in Simulate viewer binds W (wireframe), S (shadow),
    #         and D (hide floor), which would conflict with WASD driving.
    # -----------------------------------------------------------------------
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW.")

    window = glfw.create_window(1100, 720, "MuJoCo WASD Car Control", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window.")

    glfw.make_context_current(window)
    glfw.swap_interval(1)  # VSync: sync rendering to display refresh rate (~60 Hz)

    # -----------------------------------------------------------------------
    # 3. Initialize MuJoCo's 3D visualization objects
    #    - MjvCamera  : camera viewpoint (where we look from and look at)
    #    - MjvOption  : visualization flags (contacts, joints, etc.)
    #    - MjvScene   : abstract 3D list of geometries to draw each frame
    #    - MjrContext : OpenGL GPU resources (shaders, textures, fonts)
    # -----------------------------------------------------------------------
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    scene = mujoco.MjvScene(model, maxgeom=2000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

    mujoco.mjv_defaultCamera(cam)
    mujoco.mjv_defaultOption(opt)
    cam.azimuth = 0.0      # start directly behind the car, looking toward +X
    cam.distance = 3.2     # meters away from the car
    cam.elevation = -25.0  # tilted downward 25 degrees

    camera_mode = "chase"  # "chase" (behind car) or "top" (bird's-eye view)

    # Mouse wheel callback: zoom camera in/out
    def scroll_callback(_window, _xoffset, yoffset) -> None:
        cam.distance = max(1.2, min(15.0, cam.distance * (0.9 if yoffset > 0 else 1.1)))

    # One-shot keyboard callback: ideal for toggle/reset actions (fires once per press)
    def key_callback(win, key, _scancode, action, _mods) -> None:
        nonlocal camera_mode
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_R:
            # Reset all positions, velocities, and time back to initial XML state
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
        elif key == glfw.KEY_C:
            camera_mode = "top" if camera_mode == "chase" else "chase"

    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_key_callback(window, key_callback)

    print("WASD Car running! Focus the MuJoCo window and press W/A/S/D to drive (Esc/Q to quit).")

    last_wall = time.perf_counter()

    # -----------------------------------------------------------------------
    # 4. Main real-time control + physics + rendering loop
    # -----------------------------------------------------------------------
    try:
        while not glfw.window_should_close(window):
            # Measure how much real wall-clock time passed since the previous frame
            now = time.perf_counter()
            dt = min(now - last_wall, 0.05)  # clamp to 50 ms to stay stable if window lags
            last_wall = now

            # --- Step A: Read live keyboard state (supports multi-key combos!) ---
            w = glfw.get_key(window, glfw.KEY_W) == glfw.PRESS or glfw.get_key(window, glfw.KEY_UP) == glfw.PRESS
            s = glfw.get_key(window, glfw.KEY_S) == glfw.PRESS or glfw.get_key(window, glfw.KEY_DOWN) == glfw.PRESS
            a = glfw.get_key(window, glfw.KEY_A) == glfw.PRESS or glfw.get_key(window, glfw.KEY_LEFT) == glfw.PRESS
            d = glfw.get_key(window, glfw.KEY_D) == glfw.PRESS or glfw.get_key(window, glfw.KEY_RIGHT) == glfw.PRESS
            space = glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS
            boost = (
                glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
                or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
            )

            # Convert key presses into desired forward speed and turning speed
            speed = DRIVE_SPEED * (BOOST_MULTIPLIER if boost else 1.0)
            forward = 0.0 if space else (speed if w else 0.0) - (speed if s else 0.0)
            turn = 0.0 if space else (TURN_SPEED if a else 0.0) - (TURN_SPEED if d else 0.0)

            # --- Step B: Send wheel speed commands to MuJoCo actuators ---
            set_wheel_commands(data, forward, turn)

            # --- Step C: Step physics multiple times to match real-time `dt` ---
            # Example: at 60 FPS (dt ≈ 0.0167 s) with timestep = 0.002 s, this runs ~8 physics steps per frame.
            target_sim_time = data.time + dt
            while data.time < target_sim_time:
                mujoco.mj_step(model, data)

            # --- Step D: Update camera to follow the car ---
            pos = data.xpos[car_id]  # car's current [x, y, z] position in world coordinates
            yaw_deg = math.degrees(car_yaw(data, car_id))
            cam.lookat[:] = [pos[0], pos[1], pos[2] + 0.1]
            if camera_mode == "chase":
                cam.elevation = -25.0
                # Smoothly rotate camera azimuth behind the car's heading (shortest-angle wrap)
                diff = (yaw_deg - cam.azimuth + 180.0) % 360.0 - 180.0
                cam.azimuth += diff * min(1.0, 6.0 * dt)
            else:
                cam.elevation = -85.0  # almost straight down

            # --- Step E: Render the 3D scene and HUD overlay ---
            # Use framebuffer size (not window size) so HiDPI / macOS Retina screens render full-size
            fb_w, fb_h = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)

            mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
            mujoco.mjr_render(viewport, scene, context)

            # Read car's linear velocity (first 2 entries of qvel belong to the car's freejoint: vx, vy)
            vx, vy = data.qvel[0], data.qvel[1]
            linear_speed = math.hypot(vx, vy)

            hud_left = (
                "W / S\n"
                "A / D\n"
                "Shift / Space\n"
                "C / R / Esc\n"
                "Speed\n"
                "Position"
            )
            hud_right = (
                "Forward / Reverse\n"
                "Turn Left / Right\n"
                "Boost / Brake\n"
                f"Camera ({camera_mode}) / Reset / Quit\n"
                f"{linear_speed:.2f} m/s\n"
                f"({pos[0]:+.2f}, {pos[1]:+.2f}) m"
            )
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport,
                hud_left,
                hud_right,
                context,
            )

            # Present the rendered image and process OS window/keyboard events
            glfw.swap_buffers(window)
            glfw.poll_events()
    finally:
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WASD-controlled differential-drive car in MuJoCo.")
    parser.add_argument("--headless", action="store_true", help="Run a short non-GUI physics test.")
    args = parser.parse_args()
    if args.headless:
        run_headless()
    else:
        run_interactive()

# Simple MuJoCo Robot Control — WASD Car

A minimal, beginner-friendly Pure MuJoCo (no ROS2) example showing how to control a 4-wheel differential-drive robot car in real time with **WASD**.

## Project Structure

- `models/simple_car.xml` — Fully commented MuJoCo MJCF robot model (chassis, 4 hinge-joint wheels, `<velocity>` motors, obstacles, and pushable crates).
- `examples/wasd_car.py` — Fully commented Python script that maps `W`/`A`/`S`/`D` keys to left/right wheel angular speeds via `data.ctrl` and renders live in a MuJoCo + GLFW window.

## Setup

```bash
uv sync
```

## Run

Works the same on macOS, Linux, and Windows:

```bash
uv run python examples/wasd_car.py
```

Non-GUI physics verification:

```bash
uv run python examples/wasd_car.py --headless
```

## Controls

| Key | Action |
| --- | --- |
| `W` / `S` (or `↑` / `↓`) | Drive forward / reverse |
| `A` / `D` (or `←` / `→`) | Turn left / right |
| `Shift` | Speed boost |
| `Space` | Brake |
| `C` | Toggle chase camera / top-down camera |
| Mouse Scroll | Zoom in / out |
| `R` | Reset car to start |
| `Q` / `Esc` | Quit |

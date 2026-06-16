# Advanced Finger Counter Pro

Real-time finger counter supporting **up to 4 hands** (2 people), any orientation.

## Features

| Feature | Details |
|---|---|
| Multi-hand | Up to 4 hands simultaneously |
| Orientation | Vertical, inverted, horizontal-left, horizontal-right |
| Facing | Palm vs back-of-hand detection via z-depth |
| HUD | Live count, per-hand breakdown, orientation badges |
| Sparkline | 60-frame count history graph |
| Indicators | Glowing arcs on raised fingers, dim on folded |
| Screenshot | Press S to save current frame |

## Setup

```bash
py -3.10 -m pip install -r requirements.txt
py -3.10 finger_counter_pro.py
```

## Controls

| Key | Action |
|-----|--------|
| Q | Quit |
| S | Save screenshot |

## How orientation is detected

```
Vertical        →  wrist→middle_mcp vector points up   (angle 45°–135°)
Inverted        →  vector points down                   (angle >135° or <-135°)
Horizontal-right→  vector points right                  (angle -45°–45°)
Horizontal-left →  vector points left                   (angle -45°– -135°)

Palm vs back    →  index_mcp.z < pinky_mcp.z  →  palm facing camera
```

## Counting logic per orientation

- **Vertical**: tip.y < pip.y (tip above knuckle)
- **Inverted**: tip.y > pip.y (tip below knuckle)
- **Horizontal**: tip.x compared to mcp.x based on pointing direction
- **Thumb**: always uses x-axis, corrected for hand side + facing direction
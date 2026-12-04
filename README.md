# SO-101 Hand Teleop

Control an [SO-101 robot arm](https://github.com/TheRobotStudio/SO-ARM100) with your bare hands in front of a webcam. No gloves, no leader arm, no markers: hand tracking runs on the CPU with Google MediaPipe, and the arm is driven through [LeRobot](https://github.com/huggingface/lerobot).

**▶ [Watch the demo video](https://youtu.be/NZrKkhR3_HY)**

[![SO-101 hand teleop demo video](https://img.youtube.com/vi/NZrKkhR3_HY/hqdefault.jpg)](https://youtu.be/NZrKkhR3_HY)

- **One or two arms**: drive the follower with either hand, or use `--arms both` to drive the follower with your left hand and the leader arm (as a second robot) with your right.
- **Taught poses, no kinematics**: you show the arm a few poses by hand (rest, plus "down" and "up" at near, mid and far reach). Hand movements blend between them, so a low hand puts the jaws at table height at any reach.
- **Hand calibration**: a 9-step on-screen routine maps your own comfortable hand range to the arm's full range.
- **Steady control**: One Euro filtering, dead bands and per-axis speed limits; `--steadiness` and `--speed` let you tune it.
- **Proportional gripper with grasp detection**: the jaws open as far as your hand is open, and the gripper servo's load tells you when an object is held, so a slightly relaxed hand doesn't drop it.

## Gestures

| Hand | Arm |
|---|---|
| Lower / raise | Jaws down to the table / up |
| Toward / away from the camera | Reach forward / pull back |
| Left / right | Base turns (mirrored) |
| Lean your fingers toward the camera | Jaws tip down (wrist flex) |
| Tilt your fingers sideways | Wrist rotates |
| Open → closed | Jaws open → closed, gradually |

To pick something up, start with your hand low and open over the object, close it, then raise it.

## Install

Python 3.10+.

```bash
git clone https://github.com/filipgluszak/so101-hand-teleop.git
cd so101-hand-teleop
pip install -r requirements.txt
```

The MediaPipe hand model (`models/hand_landmarker.task`, ~8 MB) is downloaded automatically on first run.

Your arms must already be calibrated with LeRobot (`lerobot-calibrate`). The default calibration ids are `my_awesome_follower_arm` and `my_awesome_leader_arm`; change them with `--id` and `--leader-id`.

## Run

Check hand tracking first, without any arm:

```bash
python so101_hand_teleop.py --no-robot
```

Then with the follower arm:

```bash
python so101_hand_teleop.py --camera 0 --port /dev/ttyACM0      # Linux
python so101_hand_teleop.py --camera 0 --port /dev/cu.usbmodemXXXX   # macOS
```

Instead of `--port` you can give the USB serial number of each arm's adapter (`--follower-serial`, `--leader-serial`), so the arm is found on any USB socket. To list them:

```bash
python -c "from serial.tools import list_ports; [print(p.device, p.serial_number) for p in list_ports.comports()]"
```

On the first run with an arm, the script asks you to teach its poses: the motors turn **off**, so hold the arm and press Enter after each pose (folded rest; jaws just above the table and lifted ~15 cm at a near, middle and far spot; then the start pose). They are saved next to the script; re-teach with `--teach`.

On macOS the terminal app needs camera permission (System Settings → Privacy & Security → Camera).

### Keys (in the video window)

| Key | Action |
|---|---|
| `q` / Esc | Quit: the arm glides home and keeps holding (`--release` to let go) |
| `p` / space | Pause |
| `k` | Calibrate your hand (middle, high, low, near, far, left, right, open, fist) |
| `h` | Arm home |
| `r` | Re-centre (3 s countdown) |
| `g` | Gripper mode: proportional ↔ snap open/closed |
| `c` | Next camera |

### Useful options

| Option | Effect |
|---|---|
| `--arms both` | Left hand = follower, right hand = leader |
| `--steadiness 2` | Steadier, a little slower to react |
| `--speed 0.5` | Slower, gentler arm moves |
| `--lift-max 1` | Lower maximum height, jaws stay pointing down |
| `--pitch-gain -1` | Flip the finger-lean direction (`0` turns it off) |
| `--grip-closed-at 0.45` | Jaws close with a looser hand |
| `--release-at 0.95` | Harder to drop a held object |
| `--swap-hands` | Swap which hand drives which arm |
| `--log run.csv` | Log hand state and joint goals per frame |

Run `python so101_hand_teleop.py --help` for everything.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "No cameras found" / "not authorized to capture video" | Give your terminal camera permission. |
| Port busy / "could not open port" | Another program is using the arm; close it. |
| Arm shaky | `--steadiness 2`, or recalibrate your hand with `k` |
| Arm reaches the wrong area | Press `k` to recalibrate your hand, or re-teach with `--teach` |
| Base or wrist turns the wrong way | Flip the sign: `--pan-range 60` / `--twist-gain 1.5` |

## Safety

This drives a real robot arm from a camera. Keep clear of the arm when it starts (it moves to its start pose ~2 s after the camera opens), start with `--speed 0.5`, and keep a hand near the power switch.

## License

MIT, see [LICENSE](LICENSE). The MediaPipe hand landmarker model is © Google, Apache-2.0, and is downloaded at runtime, not distributed here.

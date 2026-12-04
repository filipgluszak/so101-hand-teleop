#!/usr/bin/env python3
"""
so101_hand_teleop.py - Drive SO-101 arms with your hands in front of a webcam.

By default only the follower is driven, by whichever hand is in view. --arms both drives both arms:
your LEFT hand drives the follower, your RIGHT hand drives the leader (the leader's motors are used as a
second robot arm). --arms leader drives just the leader.

HAND CALIBRATION (recommended): press k in the video window, or start with --calibrate-hands. The arms
hold still while you show, in turn, a neutral middle position, then HIGH / LOW, NEAR / FAR (to the
camera), LEFT / RIGHT, OPEN / FIST (3 s to get there, 1 s measured each). After that those hand
positions mean arm fully up / down, forward / back, base left / right, gripper open / closed - absolute,
so the same hand position always gives the same arm position. Saved in hand_calib.json per arm.

STEADINESS: the hand signal is filtered (One Euro filter), small changes are ignored (dead band) and each
axis is speed-limited. --steadiness 2 is steadier but slower to react; --speed 0.5 halves the arm speed
for careful lifting. The jaws open as far as your hand is open (a half-closed hand = half-open jaws,
and a looser hand grips more gently). A loosely closed hand already closes them fully (--grip-closed-at) and a
mostly open hand opens them fully (--grip-open-at). While an object is held, the jaws only let go once the
hand opens clearly (--release-at), so relaxing your hand a little while carrying does not drop it; key g or --grip-mode snap makes them snap fully open / closed with
hysteresis instead. A fully raised hand lifts the arm --lift-max (1.6) times the taught down->up move. With a
calibrated hand, an arm whose hand leaves view holds where it is (--on-lost return to glide back instead).

OBJECT HELD: the bottom of the window says "OBJECT HELD" or "no object held", from the gripper servo itself -
held = jaws stopped short of their goal (> --held-gap) while still pushing (load > --held-load). The line
below shows jaw position, goal, load and current, to tune those two values.

At startup the arms ease into a start pose you show each arm by hand once (saved with its poses), and
wherever each hand is first held steady counts as that pose, so gestures start from there.

Hand tracking is Google MediaPipe Hands (HandLandmarker task, runs on CPU). Per hand:
  * Raise / lower your hand          -> arm goes up / down
  * Move hand toward / away from cam -> arm reaches forward / pulls back
  * Move hand right / left           -> arm swings the opposite way, like a mirror (base rotation)
  * Twist your hand (tilt fingers)   -> wrist rotates
  * Open / close your hand           -> gripper opens / closes
  * Lean your fingers toward the cam  -> jaws tip down / up (wrist flex), for the last bit of a pick

Up/down and forward/back blend between arm poses you teach by hand with --teach: a rest pose, then at
three spots on the table (near, mid, far) the jaws open just above the table ("down") and the same spot
lifted ("up"). So a low hand puts the jaws at table height at any reach, and raising the hand lifts
straight up. (Older pose files with only down/up near/far still work, but their in-between poses arc
up into the air - re-teach for picking things off the table.) No arm geometry is assumed. Right/left, toward/away and twist are relative to
where that hand was first seen (press r to re-centre). An arm whose hand goes out of view glides
back to its start pose (gripper unchanged) and picks up again from there when the hand returns.
On quit (q, Esc, window X or Ctrl+C) the arms move smoothly back to their down-near pose and the
motors keep holding them (--release to let go).

SETUP (once)
  pip install -r requirements.txt
  The hand model (models/hand_landmarker.task) is downloaded automatically on first run from
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

USAGE
  Camera only, no arms (check tracking):
    python so101_hand_teleop.py --no-robot

  The first run with an arm teaches its four poses (torque off, you place the arm by hand) and saves
  them (hand_teleop_poses.json for the follower, hand_teleop_poses_leader.json for the
  leader). Re-teach with --teach:
    python so101_hand_teleop.py
    python so101_hand_teleop.py --teach

Without --camera you get a menu of cameras at startup.
Keys in the video window:  q / Esc / close button = quit,  p / space = pause/resume,  c = next camera,
                           k = calibrate your hand positions,  g = gripper snap / proportional,
                           r = after a 3 s countdown (arms hold still), re-centre right/left,
                               toward/away and twist on where your hands are then,
                           h or the RESET button = arms back home; where each hand is next seen
                           becomes home, so gestures start from there (up = lift, toward cam = reach)
If a base or wrist turns the wrong way, flip the sign: --pan-range 60 / --twist-gain 1.5.
If the hands are swapped, use --swap-hands.
"""

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
WINDOW = "SO-101 hand teleop"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
POSE_NAMES = ["down_near", "down_far", "up_near", "up_far"]  # needed; down_mid / up_mid / rest are optional
REACH_LEVELS = ["near", "mid", "far"]  # reach points along the table, blended piecewise
FRAME_TOP, FRAME_BOTTOM = 0.08, 0.95  # palm heights still comfortably tracked at the top / bottom of the frame
ARM_HAND = {"follower": "Left", "leader": "Right"}  # which of your hands drives which arm
# USB serial numbers of the arms' serial adapters, so each arm is found on any OS (Linux also has the
# /dev/so101_* names from the udev rule, macOS has /dev/cu.usbmodem... names that differ per port).
# Set yours with --follower-serial / --leader-serial (see README: list_ports shows them), or pass --port.
ARM_SERIALS = {"follower": None, "leader": None}
ARM_FALLBACK_PORTS = {"follower": "/dev/so101_follower", "leader": "/dev/so101_leader"}
CAMERA_BACKEND = {"linux": cv2.CAP_V4L2, "darwin": cv2.CAP_AVFOUNDATION, "win32": cv2.CAP_DSHOW}.get(
    "linux" if sys.platform.startswith("linux") else sys.platform, cv2.CAP_ANY)

# Stabilising the hand signal, per axis. lift / reach / grip are 0..1, side is -1..1, twist is in degrees.
# FILTER: One Euro (min_cutoff Hz at rest, beta). Reach comes from palm size, the noisiest measure, and the
# taught poses turn a small reach change into a big shoulder/elbow move, so it gets the strongest smoothing.
FILTER = {"lift": (0.8, 2.0), "reach": (0.3, 0.6), "side": (0.8, 2.0), "twist": (0.8, 0.03), "grip": (3.0, 5.0),
          "pitch": (0.6, 0.03)}
DEADBAND = {"lift": 0.012, "reach": 0.025, "side": 0.012, "twist": 2.5, "grip": 0.03,
            "pitch": 3.0}  # changes smaller are ignored
MAX_RATE = {"lift": 0.9, "reach": 0.7, "side": 1.2, "twist": 120.0, "grip": 4.0,
            "pitch": 90.0}  # per second, at --speed 1
GRIP_CLOSE_BELOW, GRIP_OPEN_ABOVE = 0.35, 0.65  # snap gripper hysteresis

# MediaPipe hand landmark indices
WRIST, MIDDLE_MCP = 0, 9
FINGERTIPS = [8, 12, 16, 20]
INDEX_MCP, PINKY_MCP = 5, 17
PALM_SEGMENTS = [(WRIST, MIDDLE_MCP), (WRIST, INDEX_MCP), (WRIST, PINKY_MCP), (INDEX_MCP, PINKY_MCP)]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


# --------------------------------------------------------------------------- #
# Hand tracking
# --------------------------------------------------------------------------- #

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/latest/hand_landmarker.task")


def download_model(path: Path):
    """Fetch the MediaPipe hand landmarker model (Apache-2.0, by Google) on first run."""
    import urllib.request

    print(f"Downloading the hand model to {path} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
    except OSError as e:
        raise SystemExit(f"Could not download the hand model ({e}). Get it from {MODEL_URL} "
                         f"and save it as {path}")
    tmp.replace(path)


def make_hand_tracker(model_path: Path, num_hands: int):
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def hand_measures(landmarks):
    """Return (x, height, openness, palm_len, twist, pitch) for one hand, all raw (not yet normalised).

    x, height: image position of the palm centre, 0..1 (x: left -> right, height: top -> bottom)
    openness:  mean fingertip-to-wrist distance divided by palm length (wrist -> middle knuckle),
               so it does not change with how far the hand is from the camera.
               Roughly ~0.9 for a fist and ~1.9 for a flat open hand.
    palm_len:  palm size in image units (mean of four palm segments); grows as the hand comes toward the camera.
    twist:     tilt of the palm (wrist -> middle knuckle) from straight up, in degrees;
               positive when the fingers lean to the right.
    pitch:     forward tilt in degrees, positive when the fingers lean toward the camera (0 without 3D data).
    """
    pts = np.array([[lm.x, lm.y] for lm in landmarks])
    palm = pts[MIDDLE_MCP] - pts[WRIST]
    # Palm size from four segments (length, both sides, knuckle width) instead of one: it shakes much less
    # and changes less when the hand tilts, which matters because it drives reach.
    palm_len = float(np.mean([np.linalg.norm(pts[a] - pts[b]) for a, b in PALM_SEGMENTS])) + 1e-6
    tips = np.linalg.norm(pts[FINGERTIPS] - pts[WRIST], axis=1).mean()
    x, height = (pts[WRIST] + pts[MIDDLE_MCP]) / 2
    twist = math.degrees(math.atan2(palm[0], -palm[1]))
    # pitch: how far the fingers lean toward the camera, from MediaPipe's 3D (world) landmarks; 0 = fingers up
    pitch = 0.0
    world = getattr(landmarks, "world", None)
    if world:
        v = np.array([world[MIDDLE_MCP].x - world[WRIST].x, world[MIDDLE_MCP].y - world[WRIST].y,
                      world[MIDDLE_MCP].z - world[WRIST].z])
        pitch = math.degrees(math.atan2(-v[2], -v[1]))
    # openness keeps the single wrist -> middle knuckle length, so --open-range keeps its meaning
    return x, height, tips / (np.linalg.norm(palm) + 1e-6), palm_len, twist, pitch


class OneEuroFilter:
    """One Euro filter (Casiez et al. 2012): heavy smoothing while the hand is still, little lag when it moves.

    min_cutoff (Hz) sets the smoothing at rest (lower = steadier); beta raises the cutoff with speed
    (higher = less lag on fast moves). Speeds are in the signal's own units per second.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, dt: float) -> float:
        if self.x is None:
            self.x, self.dx = x, 0.0
            return x
        dx = (x - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(cutoff, dt) * (x - self.x)
        return self.x


def deadband(value: float, held: float, band: float) -> float:
    """Ignore changes smaller than band: the output only follows once value moves band away from it."""
    if abs(value - held) <= band:
        return held
    return value - math.copysign(band, value - held)


# --------------------------------------------------------------------------- #
# Hand calibration: where YOUR hand is when you mean low / high / near / far / left / right / open / fist
# --------------------------------------------------------------------------- #

# (step, what to show, which measure it records) - every step records all measures, these are the ones used
CAL_STEPS = [
    ("neutral", "comfortable MIDDLE position, palm to camera, fingers up", None),
    ("high", "hand(s) HIGH - as high as you want the arm fully UP", "height"),
    ("low", "hand(s) LOW - as low as you want the arm fully DOWN", "height"),
    ("near", "hand(s) CLOSE to the camera - arm reaches fully FORWARD", "palm"),
    ("far", "hand(s) FAR from the camera - arm pulls fully BACK", "palm"),
    ("left", "hand(s) to the LEFT - base fully one way", "x"),
    ("right", "hand(s) to the RIGHT - base fully the other way", "x"),
    ("open", "hand(s) wide OPEN", "openness"),
    ("fist", "hand(s) closed in a FIST", "openness"),
]
MEASURE_INDEX = {"x": 0, "height": 1, "openness": 2, "palm": 3, "twist": 4, "pitch": 5}


class HandCalibrator:
    """Runs the calibration steps inside the video loop: countdown, then samples each hand for a moment."""

    def __init__(self, prep_s: float, sample_s: float):
        self.prep_s, self.sample_s = prep_s, sample_s
        self.step = 0
        self.step_start = time.monotonic()
        self.started = False
        self.samples: dict[str, list] = {}  # arm -> samples of its hand in the current step
        self.result: dict[str, dict] = {}   # arm -> {step: [x, height, openness, palm, twist]}

    def feed(self, hands: dict[str, tuple]) -> str | None:
        """hands: arm -> raw measures of its hand this frame. Returns a message to show, or None when finished."""
        name, prompt, _ = CAL_STEPS[self.step]
        if not self.started:
            # Don't start the countdown until a hand is actually in view, so nothing runs past unnoticed.
            if not hands:
                self.step_start = time.monotonic()
                return "Hand calibration: show your hand to the camera to begin (arm holds still)"
            self.started = True
            self.step_start = time.monotonic()
        elapsed = time.monotonic() - self.step_start
        if elapsed < self.prep_s:
            return f"[{self.step + 1}/{len(CAL_STEPS)}] {prompt}  - {math.ceil(self.prep_s - elapsed)}"
        for side, measures in hands.items():
            self.samples.setdefault(side, []).append(measures)
        if elapsed < self.prep_s + self.sample_s:
            return f"[{self.step + 1}/{len(CAL_STEPS)}] {prompt}  - HOLD STILL"
        for side, samples in self.samples.items():
            if len(samples) >= 5:
                self.result.setdefault(side, {})[name] = np.median(np.array(samples), axis=0).tolist()
        missing = [k for k, v in self.samples.items() if len(v) < 5]
        if missing:
            print(f"  {name}: hand seen too briefly for {', '.join(missing)} - that step is skipped for it")
        self.samples = {}
        self.step += 1
        self.step_start = time.monotonic()
        return None if self.step >= len(CAL_STEPS) else ""


def check_hand_calibration(cal: dict) -> dict:
    """Keep only the axes whose two ends were recorded and are far enough apart; report the rest."""
    good = {}
    pairs = {"height": ("high", "low", 0.08), "palm": ("near", "far", 0.01),
             "x": ("left", "right", 0.08), "openness": ("open", "fist", 0.2)}
    for side, steps in cal.items():
        if "neutral" not in steps:
            print(f"  {side}: hand not seen in the neutral position - not calibrated")
            continue
        out = {"neutral": steps["neutral"]}
        for measure, (a, b, min_gap) in pairs.items():
            i = MEASURE_INDEX[measure]
            if a in steps and b in steps:
                va, vb = steps[a][i], steps[b][i]
                if measure == "palm":
                    gap = abs(math.log(va / vb))
                else:
                    gap = abs(va - vb)
                if gap >= min_gap:
                    out[a], out[b] = steps[a], steps[b]
                    continue
            print(f"  {side}: {a}/{b} positions missing or too close together - {measure} stays relative to the anchor")
        good[side] = out
    return good


def calibrated_value(steps: dict, measure: str, value: float) -> float | None:
    """Map a raw measure through the hand calibration, or None if that axis is not calibrated.

    height -> lift 0 (low) .. 1 (high);  palm -> reach 0 (far) .. 1 (near, log scale);
    x -> side -1 (left) .. 0 (neutral) .. +1 (right);  openness -> grip 0 (fist) .. 1 (open).
    """
    i = MEASURE_INDEX[measure]
    if measure == "height" and "high" in steps:
        return to_unit(value, steps["low"][i], steps["high"][i])  # image y grows downward; to_unit handles lo > hi
    if measure == "palm" and "near" in steps:
        lo, hi = math.log(steps["far"][i]), math.log(steps["near"][i])
        return to_unit(math.log(value), lo, hi)
    if measure == "x" and "left" in steps:
        left, centre, right = steps["left"][i], steps["neutral"][i], steps["right"][i]
        if value >= centre:
            return float(np.clip((value - centre) / max(right - centre, 1e-3), 0.0, 1.0))
        return -float(np.clip((centre - value) / max(centre - left, 1e-3), 0.0, 1.0))
    if measure == "openness" and "open" in steps:
        return to_unit(value, steps["fist"][i], steps["open"][i])
    return None


def to_unit(value, lo, hi):
    """Linearly map value from [lo, hi] to [0, 1], clipped."""
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))


def to_signed(value, centre, half_span):
    """Map value to -1..1 around centre, reaching +-1 at centre +- half_span, clipped."""
    return float(np.clip((value - centre) / half_span, -1.0, 1.0))


def draw_hand(frame, landmarks, color, label):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)
    cv2.putText(frame, label, (pts[WRIST][0] - 40, min(h - 5, pts[WRIST][1] + 25)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_bar(frame, x, label, value, signed=False):
    """Vertical bar with a label, drawn at column x. value is 0..1, or -1..1 filled from the middle if signed."""
    h = frame.shape[0]
    top, bottom = 80, h - 40
    cv2.rectangle(frame, (x, top), (x + 26, bottom), (80, 80, 80), 2)
    base = (top + bottom) // 2 if signed else bottom - 3
    fill = int(bottom - ((value + 1) / 2 if signed else value) * (bottom - top))
    cv2.rectangle(frame, (x + 3, min(fill, base)), (x + 23, max(fill, base)), (0, 200, 255), -1)
    cv2.putText(frame, label, (x - 4, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


# --------------------------------------------------------------------------- #
# Cameras
# --------------------------------------------------------------------------- #

def list_cameras() -> list[tuple[str, str]]:
    """(device, name) for each camera.

    Linux: every V4L2 capture node (each USB camera also has a metadata node we skip). Elsewhere there is no
    such listing, so camera indices are probed and named by number.
    """
    if sys.platform.startswith("linux"):
        cams = []
        for dev in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
            if (dev / "index").read_text().strip() == "0":
                cams.append((f"/dev/{dev.name}", (dev / "name").read_text().strip()))
        return cams
    cams = []
    for i in range(5):
        cap = cv2.VideoCapture(i, CAMERA_BACKEND)
        if cap.isOpened():
            cams.append((str(i), f"camera {i}"))
        cap.release()
    return cams


def choose_camera(cams: list[tuple[str, str]]) -> str:
    print("\nCameras:")
    for i, (path, name) in enumerate(cams, 1):
        print(f"  {i}) {path:12s} {name}")
    while True:
        choice = input(f"Pick the camera that faces you [1-{len(cams)}, Enter = 1]: ").strip() or "1"
        if choice.isdigit() and 1 <= int(choice) <= len(cams):
            return cams[int(choice) - 1][0]
        print("  not a valid choice")


def open_camera(device: str, fps: float = 30):
    # Linux: V4L2 + MJPG at 640x480; the default backend ignores the size and grabs 1080p at ~5 fps.
    # OpenCV's backends open by index, so /dev/video4 -> 4 (on macOS / Windows the device is the index).
    cap = cv2.VideoCapture(int(device.removeprefix("/dev/video")), CAMERA_BACKEND)
    if CAMERA_BACKEND == cv2.CAP_V4L2:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # Keep only the newest frame. With the default queue of 4, a machine that tracks slower than the camera
    # delivers keeps working on stale frames and the arms lag behind the hand.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# --------------------------------------------------------------------------- #
# Robot
# --------------------------------------------------------------------------- #

def find_arm_port(kind: str, serial: str | None = None) -> str:
    """The serial port of the follower or leader, found by its adapter's USB serial number."""
    from serial.tools import list_ports

    serial = serial or ARM_SERIALS[kind]
    if serial:
        for port in list_ports.comports():
            if port.serial_number == serial:
                return port.device
    return ARM_FALLBACK_PORTS[kind]


def make_arm_robot(kind: str, args):
    """A position-controlled SO-101 on the follower or the leader port.

    The leader has the same STS3215 motors and joint layout, so it is driven with the follower class,
    using the leader's own calibration file.
    """
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, TELEOPERATORS

    # The leader runs on 5 V, so its servos only push hard once the goal is well ahead of where they are.
    # The per-step clamp keeps the goal within max_step of the present position; at 8 deg the leader's
    # elbow never got enough push to lift the forearm. It gets a stiffer position gain and a looser clamp.
    max_step = args.max_step if kind == "follower" else args.leader_max_step
    # The gripper needs to snap open/shut, so it gets a looser per-step limit than the arm joints.
    limits = {j: max_step for j in JOINTS} | {"gripper": max(max_step, 30.0)}
    # Unless asked to release, motors keep holding after exit so the arm cannot sag under gravity.
    common = dict(max_relative_target=limits, disable_torque_on_disconnect=args.release)
    port = (args.port if kind == "follower" else args.leader_port) or find_arm_port(
        kind, args.follower_serial if kind == "follower" else args.leader_serial)
    print(f"{kind} port: {port}")
    if kind == "follower":
        return SOFollower(SOFollowerRobotConfig(port=port, id=args.id, **common))
    return SOFollower(SOFollowerRobotConfig(port=port, id=args.leader_id,
                                            calibration_dir=HF_LEROBOT_CALIBRATION / TELEOPERATORS / "so_leader",
                                            position_p_coefficient=args.leader_p_gain, **common))


def joint_limits(robot, margin: float = 2.0) -> dict:
    """(min, max) in degrees for each arm joint, from its calibrated range, a little inside the end stops."""
    limits = {}
    for j in JOINTS[:5]:
        cal = (getattr(robot.bus, "calibration", None) or {}).get(j)
        if cal is not None:
            half = (cal.range_max - cal.range_min) / 2 * 360 / 4095
            limits[j] = (-half + margin, half - margin)
    return limits


def read_pose(robot) -> dict:
    obs = robot.get_observation()
    return {j: float(obs[f"{j}.pos"]) for j in JOINTS}


def teach_poses(robot, poses_file: Path, kind: str) -> dict:
    """Torque off, let the user place the arm in its rest pose and at three table spots (on the table and
    lifted above it), save them.

    "down" poses have the jaws OPEN, pointing DOWN, just above the table, so a low hand puts the jaws at
    table height at any reach. Each "up" pose is the same spot lifted straight up, so raising the hand lifts
    the object straight up. Three reach points (near / mid / far) keep the in-between poses close to the
    table; with only near and far, blending the joint angles arcs the jaws up into the air in between.
    """
    spots = {"near": "CLOSE to the base (the nearest spot you will pick from)",
             "mid": "in the MIDDLE of the area you pick from",
             "far": "FAR out (the farthest spot you will pick from)"}
    steps = [("rest", "in its folded REST pose (where it parks at the end)")]
    for level in REACH_LEVELS:
        steps.append((f"down_{level}", f"jaws OPEN, pointing DOWN, about 1 cm above the table, {spots[level]}"))
        steps.append((f"up_{level}", "at the SAME spot, lifted straight UP about 15 cm (jaws still pointing down)"))
    robot.bus.disable_torque()
    try:
        print(f"\n=== Teaching the {kind.upper()} arm ===")
        print("Torque is OFF - move it by hand. Support the arm, it can drop.")
        print("Keep the base pointing straight ahead and the wrist un-rotated in every pose.")
        poses = {}
        for i, (name, prompt) in enumerate(steps, 1):
            input(f"{i}/{len(steps)}) Put the {kind} {prompt}, then press Enter... ")
            poses[name] = read_pose(robot)
    finally:
        robot.bus.enable_torque()
    poses_file.write_text(json.dumps(poses, indent=2))
    print(f"Saved poses to {poses_file}")
    names = [n for n, _ in steps]
    print(f"  {'':14s}" + "".join(f"{n:>10s}" for n in names))
    for j in JOINTS[:4]:
        print(f"  {j:14s}" + "".join(f"{poses[n][j]:10.1f}" for n in names))
    return poses


def teach_ready(robot, poses: dict, poses_file: Path, kind: str):
    """Torque off, let the user place the arm in the pose it should start gestures from, save it."""
    robot.bus.disable_torque()
    try:
        print(f"\n=== {kind.upper()} start pose ===")
        print("Torque is OFF - support the arm. Base straight ahead, wrist un-rotated.")
        input(f"Put the {kind} in the pose it should START from (a comfortable middle pose), then press Enter... ")
        poses["ready"] = read_pose(robot)
    finally:
        robot.bus.enable_torque()
    poses_file.write_text(json.dumps(poses, indent=2))
    print(f"Saved {kind} start pose to {poses_file}")


def home_pose(poses: dict, args) -> dict:
    """The taught rest pose (older pose files: down-near) with the gripper closed."""
    return dict(poses.get("rest", poses["down_near"]), gripper=args.gripper_range[0])


def ready_pose(arm, args) -> dict:
    """The middle pose the arm starts from (its arm.ready lift/reach), centred, gripper closed."""
    action = target_action(arm.poses, *arm.ready, 0.0, 0.0, 0.0, args)
    return {key.removesuffix(".pos"): v for key, v in action.items()}


def matching_lift_reach(poses: dict, target: dict, args) -> tuple[float, float]:
    """The (lift, reach) whose blended shoulder/elbow angles come closest to target's.

    Arms taught with different poses would otherwise sit differently at the same lift/reach.
    """
    grid = np.linspace(0.0, 1.0, 101)
    best = min(
        ((lift, reach) for lift in grid for reach in grid),
        key=lambda lr: sum((target_action(poses, *lr, 0, 0, 0, args)[f"{j}.pos"] - target[j]) ** 2
                           for j in ("shoulder_lift", "elbow_flex")),
    )
    return float(best[0]), float(best[1])


def move_arms(arms: list, pose_fn, args, label: str, speed: float = 40.0):
    """Move all connected arms together, smoothly, to pose_fn(arm, args) at ~speed deg/s."""
    arms = [a for a in arms if a.robot is not None]
    if not arms:
        return
    starts = [read_pose(a.robot) for a in arms]
    goals = [pose_fn(a, args) for a in arms]
    duration = max(1.0, max(abs(g[j] - s[j]) for s, g in zip(starts, goals) for j in JOINTS) / speed)
    steps = int(duration * args.fps)
    print(f"Moving to {label} pose ({duration:.1f} s)...")
    for i in range(1, steps + 1):
        t = i / steps
        t = t * t * (3 - 2 * t)  # ease in / out
        for arm, start, goal in zip(arms, starts, goals):
            arm.robot.send_action({f"{j}.pos": start[j] + t * (goal[j] - start[j]) for j in JOINTS})
        time.sleep(1.0 / args.fps)
    time.sleep(0.5)  # let the motors settle
    print(f"At {label} pose.")


def go_home(arms: list, args):
    move_arms(arms, lambda arm, a: home_pose(arm.poses, a), args, "home")


def target_action(poses: dict, lift: float, reach: float, grip_open: float, side: float, twist: float,
                  args, pitch: float = 0.0) -> dict:
    """Joint targets from the smoothed hand state.

    lift, reach (0..1) blend the four taught poses for shoulder_lift / elbow_flex / wrist_flex.
    side (-1..1) swings the base by up to pan_range degrees, mirrored (hand right -> arm left).
    twist (hand tilt in degrees) turns the wrist roll by twist_gain per degree, capped at twist_max.
    grip_open (0..1) moves the gripper between the --gripper-range values.
    pitch (hand tilt toward the camera, degrees) tips the jaws via wrist_flex by pitch_gain per degree.
    """
    levels = [lv for lv in REACH_LEVELS if f"down_{lv}" in poses and f"up_{lv}" in poses]
    # reach 0..1 runs piecewise through the taught reach points (near -> mid -> far)
    pos = float(np.clip(reach, 0.0, 1.0)) * (len(levels) - 1)
    seg = min(int(pos), len(levels) - 2)
    frac = pos - seg

    def blend(j):
        a, b = levels[seg], levels[seg + 1]
        down = poses[f"down_{a}"][j] + frac * (poses[f"down_{b}"][j] - poses[f"down_{a}"][j])
        up = poses[f"up_{a}"][j] + frac * (poses[f"up_{b}"][j] - poses[f"up_{a}"][j])
        return down + lift * (up - down)

    centre = poses["down_near"]
    roll = float(np.clip(twist * args.twist_gain, -args.twist_max, args.twist_max))
    closed, opened = args.gripper_range
    return {
        "shoulder_pan.pos": centre["shoulder_pan"] - side * args.pan_range,
        "shoulder_lift.pos": blend("shoulder_lift"),
        "elbow_flex.pos": blend("elbow_flex"),
        "wrist_flex.pos": blend("wrist_flex") + float(np.clip(pitch * args.pitch_gain, -args.pitch_max,
                                                              args.pitch_max)),
        "wrist_roll.pos": centre["wrist_roll"] + roll,
        "gripper.pos": closed + grip_open * (opened - closed),
    }


class GripSensor:
    """Tells whether the jaws are holding something, from the gripper servo's own feedback.

    Closing on an object, the jaws stop short of where they were told to go (position error) and the servo
    keeps pushing (load / current). Closing on nothing, they reach the goal and the load drops. So: held =
    the jaws are still, stuck open of their goal by more than --held-gap, while the load is above
    --held-load. The answer only changes after it has been the same for a few readings, so it does not flicker
    while the jaws are still moving.
    """

    def __init__(self):
        self.goal = None  # last gripper goal sent (0..100)
        self.pos = self.load = self.current = None  # latest readings: 0..100, % of max torque, mA
        self.prev_pos = None
        self.held = False
        self.streak = 0  # readings in a row that disagree with self.held

    def update(self, robot, args):
        if self.goal is None:
            return
        try:
            bus = robot.bus
            pos = float(bus.read("Present_Position", "gripper"))
            load = abs(float(bus.read("Present_Load", "gripper", normalize=False))) / 10  # 0.1 % units -> %
            current = float(bus.read("Present_Current", "gripper", normalize=False)) * 6.5  # 6.5 mA per unit
        except (RuntimeError, ConnectionError, KeyError):
            return  # a missed reading (e.g. a supply sag on the leader) just keeps the last answer
        still = self.prev_pos is not None and abs(pos - self.prev_pos) < args.held_still
        self.prev_pos, self.pos, self.load, self.current = pos, pos, load, current
        gap = pos - self.goal  # > 0: the jaws are held open of where they were told to go
        held_now = still and gap > args.held_gap and load > args.held_load
        if held_now == self.held:
            self.streak = 0
        else:
            self.streak += 1
            if self.streak >= args.held_frames:
                self.held, self.streak = held_now, 0

    def draw(self, frame, x, y, label: str):
        if self.pos is None:
            return
        text = f"{label}OBJECT HELD" if self.held else f"{label}no object held"
        color = (0, 220, 0) if self.held else (170, 170, 170)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (x - 6, y - th - 8), (x + tw + 6, y + 8), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        detail = f"jaw {self.pos:4.1f} goal {self.goal:4.1f}  load {self.load:3.0f}%  {self.current:4.0f} mA"
        cv2.putText(frame, detail, (x, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


class Arm:
    """One arm and the hand that drives it: references, smoothed hand state, robot connection."""

    def __init__(self, kind: str, args):
        self.kind = kind
        self.robot = None
        self.poses = None
        self.color = (0, 255, 0) if kind == "follower" else (255, 160, 0)
        self.state = None  # smoothed hand state; starts at the first measurement so the arm does not ramp
        self.centre_x = self.ref_palm = None  # set when the hand is anchored (or on r)
        self.ref_twist = self.ref_pitch = 0.0
        self.lift_anchor = None  # (height, lift, up_dist, down_dist), set when the hand is anchored
        self.reach_base = 0.0  # reach value when the palm is at its reference size
        self.ready = (args.start_lift, args.start_reach)  # lift/reach of the ready pose; matched across arms
        # (lift, reach) the next hand seen is anchored to: the ready pose at startup, home after a reset
        self.anchor_to = self.ready
        self.settle = 0  # frames the hand has been seen while waiting to anchor
        self.missed = 0  # frames in a row the hand has not been seen
        self.last = None  # last raw hand measures, for r
        self.limits = {}  # joint -> (min, max) degrees from the arm's calibration
        self.grip = GripSensor()  # is something held in the jaws?
        self.grip_hold = None  # gripper value when an object was first felt; kept until the hand opens clearly
        self.cal = None  # this hand's calibration (hand_calib.json); None = positions relative to the anchor
        self.filters = None  # One Euro filter per axis, restarted whenever the hand is anchored
        self.held = None  # filtered values after the deadband
        self.t_last = None
        self.grip_open = False  # gripper state in snap mode
        self.holding = False  # hand lost with --on-lost hold: the arm stays put and the hand re-anchors there

    def connect(self, args):
        poses_file = args.poses if self.kind == "follower" else args.leader_poses
        print(f"Connecting {self.kind}...")
        self.robot = make_arm_robot(self.kind, args)
        # The leader's 5 V supply can sag for a moment when its servos pull current, which a servo reports
        # as "Input voltage error" - a retry gets past it.
        for attempt in range(3):
            try:
                self.robot.connect()
                break
            except RuntimeError as e:
                if attempt == 2 or "voltage" not in str(e):
                    raise
                print(f"{self.kind}: {e} - retrying")
                self.robot.bus.disconnect(disable_torque=False)
                time.sleep(0.5)
        if poses_file.exists():
            self.poses = json.loads(poses_file.read_text())
        if args.teach or self.poses is None or not all(n in self.poses for n in POSE_NAMES):
            self.poses = teach_poses(self.robot, poses_file, self.kind)
        else:
            print(f"Loaded {self.kind} poses from {poses_file} (use --teach to redo)")
        if args.teach or "ready" not in self.poses:
            teach_ready(self.robot, self.poses, poses_file, self.kind)
        # The two arms' calibrations do not line up physically, so each arm's start pose is shown by hand
        # and turned into the lift/reach that comes closest to it.
        self.ready = self.anchor_to = matching_lift_reach(self.poses, self.poses["ready"], args)
        self.limits = joint_limits(self.robot)
        print(f"{self.kind} ready pose: lift {self.ready[0]:.2f}, reach {self.ready[1]:.2f}")

    def recentre(self):
        x, _, _, palm_len, twist, pitch = self.last
        self.centre_x, self.ref_palm, self.ref_twist, self.ref_pitch = x, palm_len, twist, pitch

    def update(self, landmarks, args) -> bool:
        """Feed one frame's landmarks; returns False while the hand is still settling before anchoring."""
        self.last = x, height, openness, palm_len, twist, pitch = hand_measures(landmarks)
        self.missed = 0
        cal = self.cal or {}
        if self.anchor_to is not None:
            # Wait until the hand has been seen steadily for a moment, so a hand still coming into view
            # (or a one-frame misdetection) does not set the references.
            self.settle += 1
            if self.settle < args.settle_frames:
                return False
            # This hand position now means (lift, reach), centred and untwisted: take its height, palm size,
            # x and angle as references. (Calibrated axes ignore these and use the calibration instead.)
            lift0, self.reach_base = self.anchor_to
            lift0 = min(1.0, lift0 / args.lift_max)  # taught-pose units -> hand units (0..1)
            span = args.height_span
            # Full up / full down sit the usual distance away, but are squeezed to stay inside the frame,
            # so a hand first seen near the top can still raise the arm all the way.
            up_dist = max(0.05, min((1 - lift0) * span, height - FRAME_TOP))
            down_dist = max(0.05, min(lift0 * span, FRAME_BOTTOM - height))
            self.lift_anchor = (height, lift0, up_dist, down_dist)
            self.recentre()
            if self.holding and self.state is not None:
                # The arm stayed where the hand left it: keep base and wrist there instead of re-centring them.
                self.centre_x = x - self.state["side"] * args.side_span
                self.ref_twist = twist - self.state["twist"]
                self.ref_pitch = pitch - self.state["pitch"]
            self.anchor_to, self.settle, self.holding = None, 0, False
            self.filters = None  # restart the filters on the new hand position
            print(f"{self.kind}: hand anchored - gestures start from here")
        # reach: log ratio, so moving closer and moving away feel symmetric. A full move toward the camera
        # reaches all the way forward, a full move away pulls all the way back, whatever reach_base is.
        reach = to_signed(np.log(palm_len / self.ref_palm), 0.0, np.log(1 + args.reach_span))
        reach_gain = 1 - self.reach_base if reach > 0 else self.reach_base
        raw = {
            "lift": self.lift_from(height),
            "reach": float(np.clip(self.reach_base + reach_gain * reach, 0.0, 1.0)),
            "grip": to_unit(openness, *args.open_range),
            "side": to_signed(x, self.centre_x, args.side_span),
            "twist": twist - self.ref_twist,
            "pitch": pitch - self.ref_pitch if args.pitch_gain else 0.0,
        }
        # Calibrated axes are absolute: the same hand position always means the same arm position.
        for key, measure, value in (("lift", "height", height), ("reach", "palm", palm_len),
                                    ("side", "x", x), ("grip", "openness", openness)):
            mapped = calibrated_value(cal, measure, value) if cal else None
            if mapped is not None:
                raw[key] = mapped
        if cal:
            raw["twist"] = twist - cal["neutral"][MEASURE_INDEX["twist"]]
            neutral = cal["neutral"]
            if args.pitch_gain and len(neutral) > MEASURE_INDEX["pitch"]:
                raw["pitch"] = pitch - neutral[MEASURE_INDEX["pitch"]]
        # Easy ends: a loosely closed hand already closes the jaws fully, a mostly open hand opens them fully;
        # in between the jaws follow the hand gradually.
        raw["grip"] = to_unit(raw["grip"], args.grip_closed_at, args.grip_open_at)
        self.state = self.stabilise(raw, args)
        return True

    def stabilise(self, raw: dict, args) -> dict:
        """Filter -> deadband -> gripper snap -> speed limit. This is what keeps the arm from shaking."""
        now = time.monotonic()
        dt = float(np.clip(now - (self.t_last or now - 1 / args.fps), 0.005, 0.1))
        self.t_last = now
        steady = args.steadiness
        if self.filters is None:
            self.filters = {k: OneEuroFilter(FILTER[k][0] / steady, FILTER[k][1]) for k in raw}
            self.held = None
        filtered = {k: self.filters[k](v, dt) for k, v in raw.items()}
        if self.held is None:
            self.held = filtered
        else:
            self.held = {k: deadband(v, self.held[k], DEADBAND[k] * steady) for k, v in filtered.items()}
        target = dict(self.held)
        if args.grip_mode == "snap":
            # Hysteresis: it takes a clearly open hand to open and a clearly closed one to close, so a held
            # object is not dropped by a twitch of the fingers.
            if self.grip_open and filtered["grip"] < GRIP_CLOSE_BELOW:
                self.grip_open = False
            elif not self.grip_open and filtered["grip"] > GRIP_OPEN_ABOVE:
                self.grip_open = True
            target["grip"] = 1.0 if self.grip_open else 0.0
        # Holding something: the jaws keep their grip (they may still close tighter) until the hand opens clearly,
        # past --release-at, so loosening your hand a little while carrying does not drop the object.
        if self.grip.held and self.state is not None:
            if self.grip_hold is None:
                self.grip_hold = self.state["grip"]
            if filtered["grip"] < args.release_at:
                target["grip"] = min(target["grip"], self.grip_hold)
        else:
            self.grip_hold = None
        if self.state is None:
            return target
        # Speed limit per axis, so a tracking glitch or a big jump (e.g. when a hand is first anchored) turns
        # into a smooth move instead of a lurch.
        return {k: v + float(np.clip(target[k] - v, -MAX_RATE[k] * args.speed * dt, MAX_RATE[k] * args.speed * dt))
                for k, v in self.state.items()}

    def drift_to_anchor(self, args) -> bool:
        """Ease the state toward the pose the next hand will be anchored to; False if there is nothing to do.

        Used while the hand is gone or settling. With --on-lost return the arm glides back to its start (or
        home) pose; with hold it stays where the hand left it. The gripper stays as it is either way, so
        nothing held gets dropped.
        """
        if self.state is None or self.anchor_to is None or self.holding:
            return False
        lift0, reach0 = self.anchor_to
        goal = dict(lift=min(1.0, lift0 / args.lift_max), reach=reach0, grip=self.state["grip"], side=0.0, twist=0.0, pitch=0.0)
        self.state = {k: v + args.return_rate * (goal[k] - v) for k, v in self.state.items()}
        return True

    def lift_from(self, height: float) -> float:
        """Lift 0..1 from palm height: lift0 at the anchor height, 1 at up_dist above it, 0 at down_dist below."""
        h0, lift0, up_dist, down_dist = self.lift_anchor
        if height <= h0:
            return float(min(1.0, lift0 + (1 - lift0) * (h0 - height) / up_dist))
        return float(max(0.0, lift0 - lift0 * (height - h0) / down_dist))

    def send(self, args):
        s = self.state
        # lift 0..1 from the hand covers 0..lift_max in taught-pose units: 1 = the taught "up" poses, above 1
        # the arm keeps going up past them (the move from down to up, continued)
        goal = target_action(self.poses, s["lift"] * args.lift_max, s["reach"], s["grip"], s["side"], s["twist"],
                             args, s["pitch"])
        # Keep every joint inside its calibrated range (above the taught "up" poses the wrist runs out of travel
        # first, so the jaws tilt a little instead of the motor being driven into its end stop).
        goal = {k: float(np.clip(v, *self.limits[k.removesuffix(".pos")])) if k.removesuffix(".pos") in self.limits
                else v for k, v in goal.items()}
        sent = self.robot.send_action(goal)  # what actually went out, after LeRobot's per-step safety clamp
        self.grip.goal = float((sent or goal)["gripper.pos"])
        return goal

    def draw_bars(self, frame, x0):
        if self.state is None:
            return
        s = self.state
        cv2.putText(frame, self.kind, (x0, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, 2)
        draw_bar(frame, x0, "lift", s["lift"])
        draw_bar(frame, x0 + 42, "reach", s["reach"])
        draw_bar(frame, x0 + 84, "grip", s["grip"])
        draw_bar(frame, x0 + 126, "base", s["side"], signed=True)
        draw_bar(frame, x0 + 168, "twist", float(np.clip(s["twist"] / 60, -1, 1)), signed=True)
        draw_bar(frame, x0 + 210, "tilt", float(np.clip(s["pitch"] / 45, -1, 1)), signed=True)


class Hand(list):
    """One hand's image landmarks, carrying its 3D (world) landmarks along as .world."""

    def __init__(self, landmarks, world=None):
        super().__init__(landmarks)
        self.world = world


def assign_hands(result, arms: list, swap: bool) -> dict:
    """Map each arm to the landmarks of the hand that drives it (arms without a hand are left out).

    With two hands in view they are told apart by position - in the mirrored image your right hand is the
    one further right - because MediaPipe's Left/Right label flickers and can call both hands the same.
    With one hand in view the label is all there is. MediaPipe labels hands as if the image were not
    mirrored, so on our mirrored image its "Right" is your left hand.
    """
    world = getattr(result, "hand_world_landmarks", None) or [None] * len(result.hand_landmarks)
    marks = [Hand(lm, w) for lm, w in zip(result.hand_landmarks, world)]
    if len(arms) == 1:
        return {arms[0]: marks[0]} if marks else {}
    hands = list(zip(marks, result.handedness))
    if len(hands) >= 2:
        hands = sorted(hands[:2], key=lambda h: h[0][WRIST].x)
        sides = [(hands[0][0], "Left"), (hands[1][0], "Right")]
    else:
        sides = [(lm, "Left" if handedness[0].category_name == "Right" else "Right") for lm, handedness in hands]
    by_kind = {}
    for landmarks, side in sides:
        if swap:
            side = "Right" if side == "Left" else "Left"
        for arm in arms:
            if ARM_HAND[arm.kind] == side:
                by_kind[arm] = landmarks
    return by_kind


def lost_mode(arm, args) -> str:
    if args.on_lost != "auto":
        return args.on_lost
    return "hold" if arm.cal else "return"


def draw_banner(frame, text: str):
    """A message across the middle of the frame, on a dark strip so it reads over any background."""
    h, w = frame.shape[:2]
    scale = 0.6
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    while tw > w - 20 and scale > 0.35:
        scale -= 0.05
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    y = h // 2
    cv2.rectangle(frame, (0, y - th - 14), (w, y + 14), (0, 0, 0), -1)
    cv2.putText(frame, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 220, 255), 2)


def load_hand_calibration(arms: list, args):
    """Give each arm the calibration of the hand that drives it, if one was saved."""
    if not args.hand_calib.exists():
        print("No hand calibration yet - press k in the video window (or use --calibrate-hands) to make one")
        return
    saved = json.loads(args.hand_calib.read_text())
    for arm in arms:
        arm.cal = saved.get(arm.kind)
        print(f"{arm.kind}: " + (f"hand calibration loaded from {args.hand_calib}" if arm.cal
                                 else "no hand calibration - press k to make one"))


def finish_hand_calibration(calibrator: "HandCalibrator", arms: list, args):
    """Check and save the recorded positions, and switch the arms over to them."""
    checked = check_hand_calibration(calibrator.result)
    if not checked:
        print("Hand calibration failed - no hand was seen in the neutral position. Nothing saved.")
        return
    saved = json.loads(args.hand_calib.read_text()) if args.hand_calib.exists() else {}
    saved.update(checked)
    args.hand_calib.write_text(json.dumps(saved, indent=2))
    print(f"Hand calibration saved to {args.hand_calib}")
    for arm in arms:
        if arm.kind in checked:
            arm.cal = checked[arm.kind]
            for step, values in arm.cal.items():
                print(f"  {arm.kind} {step:8s} x {values[0]:.2f}  height {values[1]:.2f}  "
                      f"open {values[2]:.2f}  palm {values[3]:.3f}  twist {values[4]:.0f}")
        # Re-anchor: the arm stays where it is and moves (speed-limited) to the hand once the hand is steady.
        if arm.state is not None:
            arm.anchor_to, arm.holding = (arm.state["lift"] * args.lift_max, arm.state["reach"]), True
        else:
            arm.anchor_to = arm.ready
        arm.settle = 0


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", help="webcam device path or index (default: pick from a menu at startup)")
    ap.add_argument("--arms", choices=["both", "follower", "leader"], default="follower",
                    help="which arm(s) to drive (default: the follower, with whichever hand is in view; "
                         "both: left hand = follower, right hand = leader)")
    ap.add_argument("--port", help="follower serial port (default: found by its USB serial number)")
    ap.add_argument("--id", default="my_awesome_follower_arm", help="follower calibration id")
    ap.add_argument("--leader-port", help="leader serial port (default: found by its USB serial number)")
    ap.add_argument("--leader-id", default="my_awesome_leader_arm", help="leader calibration id")
    ap.add_argument("--follower-serial", help="USB serial number of the follower's adapter, to find its port")
    ap.add_argument("--leader-serial", help="USB serial number of the leader's adapter, to find its port")
    ap.add_argument("--model", type=Path, default=HERE / "models" / "hand_landmarker.task")
    ap.add_argument("--poses", type=Path, default=HERE / "hand_teleop_poses.json")
    ap.add_argument("--leader-poses", type=Path, default=HERE / "hand_teleop_poses_leader.json")
    ap.add_argument("--teach", action="store_true", help="re-teach the four poses and the start pose of each arm")
    ap.add_argument("--no-robot", action="store_true", help="camera + tracking only")
    ap.add_argument("--release", action="store_true",
                    help="turn the motors off after returning home on quit (default: keep holding)")
    ap.add_argument("--swap-hands", action="store_true", help="swap which hand drives which arm")
    ap.add_argument("--settle-frames", type=int, default=10,
                    help="frames a hand must be seen steadily before it is anchored (about 1/3 s)")
    ap.add_argument("--lost-frames", type=int, default=15,
                    help="frames a hand may be out of view (about 1/2 s) before its arm returns to the start pose")
    ap.add_argument("--return-rate", type=float, default=0.06,
                    help="how quickly an arm glides back to its start pose when its hand is gone (0..1)")
    ap.add_argument("--recentre-delay", type=float, default=3.0,
                    help="seconds between pressing r and re-centring, to get your hands in place")
    ap.add_argument("--log", type=Path, help="write per-frame hand state and joint goals to this CSV file")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--camera-fps", type=float, default=30.0,
                    help="frame rate asked of the camera; on a slow machine set it near what tracking manages (e.g. 15)")
    ap.add_argument("--hand-calib", type=Path, default=HERE / "hand_calib.json",
                    help="your hand calibration (made with --calibrate-hands or the k key)")
    ap.add_argument("--calibrate-hands", action="store_true",
                    help="start by calibrating your hand positions (also: press k any time)")
    ap.add_argument("--cal-prep", type=float, default=3.0, help="seconds to get into each calibration position")
    ap.add_argument("--cal-sample", type=float, default=1.0, help="seconds each calibration position is measured")
    ap.add_argument("--steadiness", type=float, default=1.0,
                    help="higher = steadier but slower to react (scales smoothing and dead band), e.g. 2")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="arm speed limit factor (lower = slower, gentler moves), e.g. 0.5 for careful lifting")
    ap.add_argument("--grip-mode", choices=["snap", "proportional"], default="proportional",
                    help="proportional (default): the jaws open as far as your hand is open, so you can set any "
                         "gap; snap: fully open or closed, with hysteresis so a twitch never drops a held object. "
                         "Key g toggles.")
    ap.add_argument("--grip-closed-at", type=float, default=0.35,
                    help="hand openness (0 = your calibrated fist, 1 = open hand) at or below which the jaws are "
                         "fully closed - higher = easier to close")
    ap.add_argument("--grip-open-at", type=float, default=0.75,
                    help="hand openness at or above which the jaws are fully open - lower = easier to open")
    ap.add_argument("--release-at", type=float, default=0.85,
                    help="while an object is held, the jaws only let go once the hand opens past this "
                         "(0..1 of the closed-at..open-at range) - higher = harder to drop by accident")
    ap.add_argument("--held-gap", type=float, default=2.5,
                    help="object-held check: how far (gripper units 0..100) the jaws must stop short of their goal")
    ap.add_argument("--held-load", type=float, default=12.0,
                    help="object-held check: gripper load (%% of max torque) above which it is squeezing something")
    ap.add_argument("--held-still", type=float, default=0.8,
                    help="object-held check: jaws count as still if they move less than this per frame")
    ap.add_argument("--held-frames", type=int, default=5,
                    help="object-held check: readings in a row before the message changes")
    ap.add_argument("--lift-max", type=float, default=1.6,
                    help="how high a fully raised hand lifts the arm, in multiples of the taught down->up move "
                         "(1 = the taught 'up' poses; 1.6 = 60%% higher. Above 1 the wrist usually runs out of travel, so the "
                         "jaws tilt somewhat as the arm rises)")
    ap.add_argument("--on-lost", choices=["auto", "hold", "return"], default="auto",
                    help="when a hand leaves view, its arm holds where it is or returns to its start pose "
                         "(auto: hold if that hand is calibrated, else return)")
    ap.add_argument("--max-step", type=float, default=8.0,
                    help="max degrees a joint may move per control step (safety)")
    ap.add_argument("--leader-max-step", type=float, default=20.0,
                    help="per-step limit for the leader; its 5 V servos need a bigger lead to lift the arm")
    ap.add_argument("--leader-p-gain", type=int, default=32,
                    help="position gain for the leader's servos (follower uses LeRobot's 16)")
    ap.add_argument("--height-span", type=float, default=0.32,
                    help="hand movement (fraction of image height) from arm fully down to fully up; "
                         "smaller is more sensitive")
    ap.add_argument("--start-lift", type=float, default=0.35,
                    help="lift (0 = down, 1 = up) to start from with --no-robot; with arms, the start pose "
                         "taught for each arm is used")
    ap.add_argument("--start-reach", type=float, default=0.2,
                    help="reach (0 = pulled in, 1 = forward) to start from with --no-robot")
    ap.add_argument("--reach-span", type=float, default=0.4,
                    help="palm size change (0.4 = +-40%%) from the centre for full forward / full back")
    ap.add_argument("--pan-range", type=float, default=-60.0,
                    help="base rotation degrees at full right/left (negative flips direction)")
    ap.add_argument("--side-span", type=float, default=0.2,
                    help="how far (fraction of image width) from centre the hand moves for full base rotation")
    ap.add_argument("--twist-gain", type=float, default=-1.5,
                    help="wrist degrees per degree of hand tilt (negative flips direction)")
    ap.add_argument("--twist-max", type=float, default=90.0, help="wrist rotation limit in degrees")
    ap.add_argument("--pitch-gain", type=float, default=1.0,
                    help="jaw tilt (wrist flex) degrees per degree your fingers lean toward the camera; "
                         "negative flips the direction, 0 turns the tilt gesture off")
    ap.add_argument("--pitch-max", type=float, default=40.0, help="jaw tilt limit in degrees")
    ap.add_argument("--open-range", type=float, nargs=2, default=[1.1, 1.7], metavar=("FIST", "OPEN"),
                    help="openness ratio for a closed fist and an open hand")
    ap.add_argument("--gripper-range", type=float, nargs=2, default=[2.0, 95.0], metavar=("CLOSED", "OPEN"),
                    help="gripper position (0..100) for a fist and an open hand")
    args = ap.parse_args()

    if not args.model.exists():
        download_model(args.model)
    # The per-step safety clamp is expected while an arm catches up with the hand; don't flood the terminal.
    logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)
    log = None
    if args.log:
        log = args.log.open("w", buffering=1)
        log.write("t,arm,palm_y,lift,reach,side,twist,goal_shoulder_lift,goal_elbow_flex\n")
        print(f"Logging to {args.log}")

    arms = [Arm(k, args) for k in (["follower", "leader"] if args.arms == "both" else [args.arms])]
    load_hand_calibration(arms, args)
    if not args.no_robot:
        for arm in arms:
            arm.connect(args)

    cams = list_cameras()
    if not cams and args.camera is None:
        raise SystemExit("No cameras found")
    camera = args.camera or choose_camera(cams)
    cap = open_camera(camera, args.camera_fps)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera}")
    cam_names = dict(cams)

    tracker = make_hand_tracker(args.model, num_hands=len(arms))
    calibrator = HandCalibrator(args.cal_prep, args.cal_sample) if args.calibrate_hands else None
    move_arms(arms, ready_pose, args, "ready")
    paused = False
    recentre_at = None  # after r: time the hands are re-centred; the arms hold still until then
    clicked = []
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, lambda ev, mx, my, *_: clicked.append((mx, my)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    t0 = time.monotonic()
    if len(arms) == 2:
        print("Left hand drives the follower, right hand drives the leader.")
    print("Up/down = arm up/down, toward/away = arm forward/back, right/left = base (mirrored),\n"
          "twist = wrist, open/close = gripper.\n"
          "Keys: q quit, p/space pause, c next camera, r re-centre (3 s countdown), h (or RESET button) = arms home + start gestures there,\n"
          "      k calibrate your hand positions, g gripper snap/proportional.")

    try:
        while True:
            loop_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print(f"Camera frame grab failed on {camera}")
                break
            frame = cv2.flip(frame, 1)  # mirror, so it feels like a mirror
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = tracker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((time.monotonic() - t0) * 1000)
            )

            seen = assign_hands(result, arms, args.swap_hands)
            for arm in arms:
                if arm not in seen:
                    arm.missed += 1
                    if arm.missed > args.settle_frames:  # brief detection dropouts don't restart the settling
                        arm.settle = 0
                    if arm.missed > args.lost_frames and arm.anchor_to is None:
                        if lost_mode(arm, args) == "hold" and arm.state is not None:
                            # Hand gone: the arm stays where it is (holding whatever is in the gripper) and
                            # the hand picks up from there when it returns.
                            arm.anchor_to, arm.holding = (arm.state["lift"] * args.lift_max, arm.state["reach"]), True
                            print(f"{arm.kind}: hand lost - holding position")
                        else:
                            # Hand gone: glide back to the start pose; the hand is re-anchored there when it returns.
                            arm.anchor_to = arm.ready
                            print(f"{arm.kind}: hand lost - returning to start pose")
            following = {}
            cal_msg = None
            if calibrator is not None:
                cal_msg = calibrator.feed({arm.kind: hand_measures(lm) for arm, lm in seen.items()})
                for arm, landmarks in seen.items():
                    draw_hand(frame, landmarks, arm.color, arm.kind)
                if cal_msg is None:  # all steps done
                    finish_hand_calibration(calibrator, arms, args)
                    calibrator = None
            else:
                for arm, landmarks in seen.items():
                    following[arm] = arm.update(landmarks, args)
                    label = f"{ARM_HAND[arm.kind].upper()} -> {arm.kind}" if len(arms) == 2 else arm.kind
                    draw_hand(frame, landmarks, arm.color, label if following[arm] else f"{label} (hold still)")
            for arm in arms:
                if arm.robot is None or paused or recentre_at is not None or calibrator is not None:
                    continue
                # Follow the hand once it is anchored; until then glide toward the pose it will be anchored to.
                if not following.get(arm) and not arm.drift_to_anchor(args):
                    continue
                try:
                    goal = arm.send(args)
                except (RuntimeError, ConnectionError) as e:  # e.g. a momentary supply sag on the leader
                    print(f"{arm.kind}: {e} - skipping this step")
                    continue
                if following.get(arm):
                    if log is not None:
                        s = arm.state
                        log.write(f"{time.monotonic() - t0:.3f},{arm.kind},{arm.last[1]:.3f},{s['lift']:.3f},"
                                  f"{s['reach']:.3f},{s['side']:.3f},{s['twist']:.1f},"
                                  f"{goal['shoulder_lift.pos']:.1f},{goal['elbow_flex.pos']:.1f}\n")

            w = frame.shape[1]
            for i, arm in enumerate(a for a in arms if a.robot is not None):
                arm.grip.update(arm.robot, args)
                arm.grip.draw(frame, 12 + i * (w // 2), frame.shape[0] - 30,
                              f"{arm.kind}: " if len(arms) == 2 else "")
            arms[0].draw_bars(frame, 12)
            if len(arms) == 2:
                arms[1].draw_bars(frame, w - 205)
            for arm, x0 in zip(arms, (12, w - 300)):
                if arm.anchor_to is not None and calibrator is None:  # not anchored yet: tell the user what to do
                    hand = f"{ARM_HAND[arm.kind].upper()} hand" if len(arms) == 2 else "a hand"
                    cv2.putText(frame, f"{arm.kind}: raise your {hand}, hold still", (x0, frame.shape[0] - 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, arm.color, 2)
            centre = arms[0].cal["neutral"][0] if arms[0].cal else arms[0].centre_x
            if len(arms) == 1 and arms[0] in seen and centre is not None and calibrator is None:
                cx = int(centre * w)  # centre line for right/left
                cv2.line(frame, (cx, 60), (cx, frame.shape[0]), (120, 120, 120), 1)
            names = ", ".join(a.kind for a in seen) or "no hand"
            status = "PAUSED" if paused else (f"tracking: {names}" if seen else "no hand - holding")
            status += f"  | grip {args.grip_mode} | " + ("hand calibrated" if all(a.cal for a in arms) else "k = calibrate hands")
            color = (0, 200, 0) if seen and not paused else (0, 0, 255)
            cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            if recentre_at is not None:
                left = recentre_at - time.monotonic()
                if left <= 0:
                    for arm in seen:
                        arm.recentre()
                    print(f"Re-centred right/left, toward/away and twist for: {names}")
                    recentre_at = None
                else:
                    msg = f"Re-centre in {math.ceil(left)} - place your hands"
                    (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    cv2.putText(frame, msg, ((w - tw) // 2, frame.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (0, 200, 255), 2)
            cv2.putText(frame, f"{camera} {cam_names.get(camera, '')}  [c] next camera", (10, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            button = (w - 130, 6, w - 10, 42)  # x0, y0, x1, y1
            cv2.rectangle(frame, button[:2], button[2:], (40, 40, 200), -1)
            cv2.putText(frame, "RESET (h)", (button[0] + 12, button[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2)
            if cal_msg:
                draw_banner(frame, cal_msg)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            reset = key == ord("h")
            while clicked:
                mx, my = clicked.pop()
                reset |= button[0] <= mx <= button[2] and button[1] <= my <= button[3]
            if reset:
                cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
                cv2.putText(frame, "RESETTING - arms going home", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 200, 255), 2)
                cv2.imshow(WINDOW, frame)
                cv2.waitKey(1)
                go_home(arms, args)
                for arm in arms:
                    arm.anchor_to = (0.0, 0.0)
                    if arm.state is not None:  # the arm is home now; keep it there until the hand anchors
                        arm.state = dict(arm.state, lift=0.0, reach=0.0, side=0.0, twist=0.0, pitch=0.0)
                print("Hold your hands where you want to start - those spots are now home")
            # Closing the window with its X button: imshow would just re-open it, so quit instead.
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("p"), ord(" ")):
                paused = not paused
            if key == ord("k") and calibrator is None:
                calibrator = HandCalibrator(args.cal_prep, args.cal_sample)
                print("Hand calibration: the arms hold still - follow the prompts in the video window")
            if key == ord("g"):
                args.grip_mode = "proportional" if args.grip_mode == "snap" else "snap"
                print(f"Gripper mode: {args.grip_mode}")
            if key == ord("r"):
                recentre_at = time.monotonic() + args.recentre_delay
                print(f"Re-centring in {args.recentre_delay:.0f} s - place your hands")
            if key == ord("c") and len(cams) > 1:
                paths = [p for p, _ in cams]
                cap.release()
                camera = paths[(paths.index(camera) + 1) % len(paths)] if camera in paths else paths[0]
                cap = open_camera(camera, args.camera_fps)
                print(f"Switched to {camera} {cam_names.get(camera, '')}")

            time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - loop_start)))
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        try:
            go_home(arms, args)
            if not args.release and any(a.robot for a in arms):
                print("Motors stay on and hold the arms (use --release to let go).")
        except KeyboardInterrupt:
            print("Homing interrupted - arms stop where they are")
        finally:
            for arm in arms:
                if arm.robot is not None:
                    arm.robot.disconnect()
            if log is not None:
                log.close()


if __name__ == "__main__":
    main()

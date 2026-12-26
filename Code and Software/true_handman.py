#!/usr/bin/env python3
# ============================================================
# TRUE MAN'S HAND - IBPAS VISION X (V4)   research + showcase digital twin
#
# Built on V3.5. Preserved unchanged: serial protocol/baud, ANGLES commands,
# servo range constants, FSR thresholds + tare logic, IMU parser + fusion,
# keyboard controls (Q C G Z), CSV logging.
#
# Modes (keys 1/2/3 or click the tabs):
#   RESEARCH     camera + tracking, finger table, sensors, graphs, twin
#   SHOWCASE     full-screen twin, large finger values, status strip
#   DIAGNOSTICS  commands vs measurements vs estimates, freshness, event log
#
# Honesty rules: stale/missing data is flagged, never replaced by neutral
# values; a lost hand keeps the last valid pose, dimmed and labelled.
# The twin is an OpenCV-rendered lit 3D model, not a photoreal asset.
# This is a research prototype, not a clinically validated medical device.
#
# Keys: 1/2/3 mode  F twin source  V view  E explode  J joints  T trails
#       U quality  W graph window  O idle rotate  X fullscreen  H help
#       C tare FSR  G gyro cal  Z zero yaw  Q/Esc quit
# Mouse (hand view): drag orbit, right-drag pan, wheel zoom, double-click reset
# ============================================================
import argparse
import csv
import math
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
import serial
import serial.tools.list_ports

# ------------------------- Configuration -------------------------
GRAVITY = 9.80665

# IMU fusion
ACC_TAU_S = 2.5          # accelerometer pulls roll/pitch back with this time constant
ACC_TRUST_FULL = 0.08    # |a| within 8% of 1 g -> full accelerometer trust
ACC_TRUST_ZERO = 0.25    # |a| more than 25% off 1 g (hand accelerating) -> ignore accel
GYRO_DEADBAND = 0.3      # deg/s, suppresses yaw creep while still
GYRO_CAL_SAMPLES = 30
GYRO_CAL_MAX_STD = 3.0   # deg/s, reject calibration if the hand moved
IMU_SIGN = (1.0, 1.0, 1.0)   # (roll, pitch, yaw) display signs; flip if the twin tilts backwards

# FSR -> virtual finger rule (calibrate these for your sensor/object)
FSR_CONTACT_N = 0.20     # force that starts a grip
FSR_RELEASE_N = 0.12     # force below which the grip ends (hysteresis)
FSR_FULL_N = 4.0         # force at which curl saturates
FSR_OVERLOAD_N = 4.5     # same overload level as the camera dashboard
FSR_MAX_FLEX = 120.0     # deg, hard cap on virtual curl (scale: 0..180)
FSR_CURVE_GAMMA = 0.8    # <1 curls a little faster at light touch
FSR_RISE_DPS = 150.0     # max closing speed of the twin
FSR_FALL_DPS = 300.0     # max opening speed of the twin
FSR_FINGER_WEIGHT = np.array([0.80, 1.0, 1.0, 1.0, 0.90])

SERVO_MIN = np.array([110.0] * 5)
SERVO_MAX = np.array([500.0] * 5)
FINGER_NAMES = ['THUMB', 'INDEX', 'MIDDLE', 'RING', 'PINKY']
FINGER_JOINTS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12],
                 [13, 14, 15, 16], [17, 18, 19, 20]]
STATE_COLORS = {'IDLE': (80, 255, 100), 'GRIP': (60, 200, 255),
                'SATURATED': (40, 140, 255), 'OVERLOAD': (50, 60, 255)}

BUILD_TAG = 'V4 | VISION X'
WIN_MAIN = "TRUE MAN'S HAND  [V4: VISION X]"

# --------------------------- Shared state ---------------------------
args = None
ser = None
serial_active = False
serial_lock = threading.Lock()
data_lock = threading.Lock()
running = True
fsr_force = 0.0
servo_pwm = [110, 110, 110, 110, 110]
fsr_rx = 0.0          # monotonic time of last valid FSR line
servo_rx = 0.0        # monotonic time of last valid SERVO line
stats = dict(lines=0, fsr=0, servo=0, imu_ok=0, bad=0)


def log_event(*parts):
    """Print and keep a short in-app event log (shown in Diagnostics)."""
    msg = ' '.join(str(p) for p in parts)
    print(msg)
    events.append((time.monotonic(), msg))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# ----------------------------- IMU fusion -----------------------------
class ImuFusion:
    """Complementary filter for IMU,ms,ax,ay,az,gx,gy,gz,pitch_acc,roll_acc."""

    def __init__(self):
        self.s = {'timestamp_ms': None, 'ax': 0.0, 'ay': 0.0, 'az': GRAVITY,
                  'gx': 0.0, 'gy': 0.0, 'gz': 0.0,
                  'pitch_acc': 0.0, 'roll_acc': 0.0,
                  'pitch': 0.0, 'roll': 0.0, 'yaw': 0.0,
                  'acc_trust': 0.0, 'ready': False, 'last_rx': 0.0,
                  'read_errors': 0, 'cal_msg': 'GYRO BIAS: NONE'}
        self.gyro_bias = np.zeros(3)
        self.cal_buf = None
        self._last_ts = None

    def snapshot(self):
        return dict(self.s)

    def note_error(self):
        self.s['read_errors'] += 1

    def zero_yaw(self):
        self.s['yaw'] = 0.0

    def start_gyro_cal(self):
        self.cal_buf = []
        self.s['cal_msg'] = 'GYRO CAL: HOLD STILL...'

    def update(self, ts_ms, acc, gyro, pitch_acc, roll_acc, now):
        s = self.s
        gyro = np.asarray(gyro, dtype=float)
        if self.cal_buf is not None:
            self.cal_buf.append(gyro.copy())
            if len(self.cal_buf) >= GYRO_CAL_SAMPLES:
                arr = np.array(self.cal_buf)
                self.cal_buf = None
                if arr.std(axis=0).max() <= GYRO_CAL_MAX_STD:
                    self.gyro_bias = arr.mean(axis=0)
                    s['cal_msg'] = 'GYRO BIAS: {:+.2f} {:+.2f} {:+.2f}'.format(*self.gyro_bias)
                else:
                    s['cal_msg'] = 'GYRO CAL REJECTED (MOVED)'
        g = gyro - self.gyro_bias
        g = np.where(np.abs(g) < GYRO_DEADBAND, 0.0, g)

        # dt: prefer the firmware clock (immune to serial buffering jitter)
        dt = None
        if self._last_ts is not None and 0 < ts_ms - self._last_ts <= 250:
            dt = (ts_ms - self._last_ts) / 1000.0
        elif s['last_rx']:
            dt = now - s['last_rx']
        dt = float(np.clip(dt if dt is not None else 0.1, 0.0, 0.25))
        self._last_ts = ts_ms

        # Trust the accelerometer only when it is measuring gravity alone.
        err = abs(float(np.linalg.norm(acc)) - GRAVITY) / GRAVITY
        trust = float(np.clip((ACC_TRUST_ZERO - err) / (ACC_TRUST_ZERO - ACC_TRUST_FULL), 0.0, 1.0))

        if not s['ready']:
            pitch, roll, yaw = pitch_acc, roll_acc, 0.0
        else:
            pitch_g = s['pitch'] + g[1] * dt
            roll_g = s['roll'] + g[0] * dt
            k = (1.0 - math.exp(-dt / ACC_TAU_S)) * trust
            pitch = wrap180(pitch_g + k * wrap180(pitch_acc - pitch_g))
            roll = wrap180(roll_g + k * wrap180(roll_acc - roll_g))
            yaw = wrap180(s['yaw'] + g[2] * dt)   # no reference -> drifts slowly
        s.update({'timestamp_ms': ts_ms, 'ax': acc[0], 'ay': acc[1], 'az': acc[2],
                  'gx': float(g[0]), 'gy': float(g[1]), 'gz': float(g[2]),
                  'pitch_acc': pitch_acc, 'roll_acc': roll_acc,
                  'pitch': pitch, 'roll': roll, 'yaw': yaw,
                  'acc_trust': trust, 'ready': True, 'last_rx': now})


imu_fusion = ImuFusion()


# ------------------------ FSR -> finger rule ------------------------
class FsrFingerModel:
    """Maps pressure to a bounded virtual curl. Force never commands position
    directly: it is filtered, thresholded with hysteresis, saturated, and
    slew-limited, so noise or a hard squeeze cannot slam the fingers shut."""

    def __init__(self, contact_n, full_n, max_flex):
        self.contact_n = contact_n
        self.release_n = min(FSR_RELEASE_N, contact_n * 0.6)
        self.full_n = max(full_n, contact_n + 0.1)
        self.max_flex = max_flex
        self.tare = 0.0
        self.in_contact = False
        self.flex = 0.0
        self.state = 'IDLE'
        self._hist = deque(maxlen=3)
        self._t = None

    def set_tare(self, value):
        self.tare = float(value)

    def update(self, force_raw, now, new_sample=True):
        if not math.isfinite(force_raw):
            force_raw = 0.0
        if new_sample:
            self._hist.append(force_raw)
        f = max(0.0, float(np.median(self._hist)) - self.tare) if self._hist else 0.0   # median kills 1-sample spikes
        if self.in_contact:
            if f < self.release_n:
                self.in_contact = False
        elif f > self.contact_n:
            self.in_contact = True
        if self.in_contact:
            u = float(np.clip((f - self.contact_n) / (self.full_n - self.contact_n), 0.0, 1.0))
            target = self.max_flex * (u ** FSR_CURVE_GAMMA)
        else:
            target = 0.0
        dt = 0.0 if self._t is None else float(np.clip(now - self._t, 0.0, 0.2))
        self._t = now
        step = float(np.clip(target - self.flex, -FSR_FALL_DPS * dt, FSR_RISE_DPS * dt))
        self.flex = float(np.clip(self.flex + step, 0.0, self.max_flex))
        if f >= FSR_OVERLOAD_N:
            self.state = 'OVERLOAD'
        elif f >= self.full_n:
            self.state = 'SATURATED'
        elif self.in_contact:
            self.state = 'GRIP'
        else:
            self.state = 'IDLE'
        return self.flex, self.state


fsr_model = FsrFingerModel(FSR_CONTACT_N, FSR_FULL_N, FSR_MAX_FLEX)


# ------------------------------ Serial ------------------------------
def find_arduino():
    for p in serial.tools.list_ports.comports():
        desc = ((p.description or '') + ' ' + (p.manufacturer or '')).lower()
        if any(s in desc for s in ('arduino', 'wch', 'ch340', 'usb serial', 'usb-serial')):
            return p.device
    return None


def connect_serial():
    global ser, serial_active
    port = args.port
    if port.upper() == 'AUTO':
        port = find_arduino()
        if port is None:
            log_event('[SERIAL] Arduino not detected. Use --port COMx if needed.')
            return False
    try:
        log_event(f'[SERIAL] Trying {port}...')
        ser = serial.Serial(port=port, baudrate=args.baud, timeout=0.05, write_timeout=0.05)
        time.sleep(2)  # Arduino resets when USB serial opens
        serial_active = True
        log_event(f'[SERIAL] Connected to {port}')
        return True
    except Exception as e:
        log_event('[SERIAL ERROR]', e)
        ser, serial_active = None, False
        return False


def send_command(command):
    global serial_active
    if not serial_active or ser is None:
        return False
    try:
        with serial_lock:
            ser.write((command + '\n').encode('utf-8'))
            ser.flush()
        return True
    except Exception as e:
        log_event('[SERIAL WRITE ERROR]', e)
        serial_active = False
        return False


def serial_reader():
    global serial_active, fsr_force, servo_pwm, fsr_rx, servo_rx
    while running:
        if not serial_active or ser is None:
            time.sleep(0.2)
            continue
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            with data_lock:
                stats['lines'] += 1
            if line == 'READY':
                log_event('[ARDUINO] READY')
            elif line.startswith('FSR:'):
                try:
                    value = float(line.split(':', 1)[1])
                    if math.isfinite(value):
                        with data_lock:
                            fsr_force = value
                            fsr_rx = time.monotonic()
                            fsr_hist.add(fsr_rx, value)
                            stats['fsr'] += 1
                except ValueError:
                    stats['bad'] += 1
            elif line.startswith('SERVO,'):
                try:
                    vals = [int(float(v)) for v in line.split(',')[1:]]
                    if len(vals) == 5:
                        with data_lock:
                            servo_pwm = vals
                            servo_rx = time.monotonic()
                            stats['servo'] += 1
                except ValueError:
                    stats['bad'] += 1
            elif line.startswith('IMU,READ_ERROR') or line.startswith('IMU,ERROR'):
                # Must be tested before the generic 'IMU,' branch.
                with data_lock:
                    imu_fusion.note_error()
                log_event('[ARDUINO]', line)
            elif line.startswith('IMU,'):
                # Firmware format: IMU,ms,ax,ay,az,gx,gy,gz,pitch,roll
                try:
                    p = line.split(',')
                    if len(p) == 10:
                        ts = int(float(p[1]))
                        acc = tuple(map(float, p[2:5]))
                        gyr = tuple(map(float, p[5:8]))
                        pitch_acc, roll_acc = map(float, p[8:10])
                        vals = (*acc, *gyr, pitch_acc, roll_acc)
                        if all(math.isfinite(v) for v in vals):
                            with data_lock:
                                t_rx = time.monotonic()
                                imu_fusion.update(ts, acc, gyr, pitch_acc, roll_acc, t_rx)
                                for k_, key_ in enumerate(('roll', 'pitch', 'yaw')):
                                    imu_hist[k_].add(t_rx, imu_fusion.s[key_])
                                stats['imu_ok'] += 1
                        else:
                            raise ValueError('non-finite IMU value')
                except (ValueError, IndexError):
                    with data_lock:
                        imu_fusion.note_error()
                        stats['bad'] += 1
            elif line.startswith('MODE,'):
                log_event('[ARDUINO]', line)
        except Exception as e:
            log_event('[SERIAL READ ERROR]', e)
            serial_active = False
            time.sleep(1)


# --------------------------- Finger angles ---------------------------
previous_angles = np.zeros(5, dtype=np.float32)
EMA_ALPHA = 0.35
FINGER_GAIN = [2.0, 2.0, 2.0, 2.0, 2.0]


def calculate_joint_angle(a, b, c):
    a = np.array([a.x, a.y, a.z], dtype=np.float32)
    b = np.array([b.x, b.y, b.z], dtype=np.float32)
    c = np.array([c.x, c.y, c.z], dtype=np.float32)
    ba, bc = a - b, c - b
    den = np.linalg.norm(ba) * np.linalg.norm(bc)
    if den == 0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / den, -1.0, 1.0))))


def calculate_finger_angles(landmarks):
    result = []
    for finger in FINGER_JOINTS:
        mcp, pip, dip, tip = [landmarks[j] for j in finger]
        pip_angle = calculate_joint_angle(mcp, pip, dip)
        dip_angle = calculate_joint_angle(pip, dip, tip)
        result.append(float(np.clip(180.0 - (pip_angle + dip_angle) / 2.0, 0, 180)))
    return result


def smooth_angles(new_angles):
    global previous_angles
    new_angles = np.asarray(new_angles, dtype=np.float32)
    filtered = EMA_ALPHA * new_angles + (1.0 - EMA_ALPHA) * previous_angles
    previous_angles = filtered.copy()
    return np.clip(filtered, 0, 180)


def amplify_angles(angles):
    return [float(np.clip(float(a) * FINGER_GAIN[i], 0, 180)) for i, a in enumerate(angles)]



# --------------------------- Hand model ---------------------------
def rotation_matrix(roll_deg, pitch_deg, yaw_deg):
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)



# ---- Hand model: fingers along +Y, palm side = -Z, back of hand (IMU) = +Z ----
PALM = np.array([[-0.27, -0.58, 0], [-0.40, -0.34, 0], [-0.43, -0.08, 0], [-0.37, 0.28, 0],
                 [-0.18, 0.36, 0], [0.0, 0.40, 0], [0.18, 0.37, 0], [0.34, 0.31, 0],
                 [0.38, 0.05, 0], [0.33, -0.30, 0], [0.25, -0.58, 0]], dtype=float)
CUFF = np.array([[-0.24, -0.58, 0], [0.24, -0.58, 0], [0.21, -1.05, 0], [-0.21, -1.05, 0]], dtype=float)
BOARD = np.array([[-0.13, -0.02, 0.015], [0.13, -0.02, 0.015], [0.13, 0.20, 0.015], [-0.13, 0.20, 0.015]], dtype=float)
CREASES = [np.array([[-0.33, 0.19, -0.005], [-0.10, 0.22, -0.005], [0.30, 0.20, -0.005]]),
           np.array([[-0.36, 0.05, -0.005], [-0.12, 0.12, -0.005], [0.12, 0.13, -0.005]]),
           np.array([[-0.20, 0.17, -0.005], [-0.27, -0.12, -0.005], [-0.15, -0.40, -0.005]])]

# (knuckle position, sideways splay, bone lengths, radii at the four joints)
FINGERS = [((-0.26, 0.32, 0.0), -0.07, (0.24, 0.17, 0.14), (0.074, 0.067, 0.060, 0.051)),
           ((-0.085, 0.38, 0.0), -0.01, (0.27, 0.19, 0.15), (0.076, 0.069, 0.062, 0.052)),
           ((0.09, 0.385, 0.0), 0.04, (0.25, 0.18, 0.14), (0.073, 0.066, 0.059, 0.050)),
           ((0.255, 0.345, 0.0), 0.11, (0.19, 0.13, 0.12), (0.066, 0.059, 0.052, 0.044))]
FINGER_SPLIT = (0.40, 0.75, 1.00)    # share of total flexion reached at each bone
THUMB = dict(base=(-0.22, -0.34, 0.0), d0=(-0.62, 0.78, 0.0), b=(0.50, -0.10, -0.86),
             lengths=(0.30, 0.20, 0.17), radii=(0.098, 0.086, 0.075, 0.064), split=(0.25, 0.65, 1.00))


def chain_points(base, d0, bend, lengths, split, flex_deg):
    pts = [np.asarray(base, dtype=float)]
    for length, share in zip(lengths, split):
        th = math.radians(float(flex_deg) * share)
        pts.append(pts[-1] + length * (math.cos(th) * d0 + math.sin(th) * bend))
    return pts


def hand_chains(flex):
    """Five bone chains (thumb first). Flexion rotates each chain toward the palm (-Z)."""
    t = THUMB
    d0 = unit(t['d0'])
    bb = unit(t['b'])
    chains = [(chain_points(t['base'], d0, unit(bb - np.dot(bb, d0) * d0), t['lengths'], t['split'], flex[0]), t['radii'])]
    for k, (base, splay, lengths, radii) in enumerate(FINGERS, start=1):
        chains.append((chain_points(base, unit((splay, 1.0, 0.0)), np.array([0.0, 0.0, -1.0]),
                                    lengths, FINGER_SPLIT, flex[k]), radii))
    return chains




# ============================================================
# V4 THEME (graphite / titanium / cyan; amber = contact, red = fault)
# ============================================================
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG0, BG1 = (14, 16, 18), (28, 31, 36)
PANEL_BG, BAR_BG = (24, 27, 31), (36, 40, 46)
BORDER, BORDER_HI = (62, 68, 76), (104, 112, 124)
TEXT, TEXT_DIM, TEXT_FAINT = (234, 234, 232), (158, 160, 164), (108, 110, 116)
CYAN, CYAN_DIM = (235, 200, 40), (130, 104, 22)
AMBER, RED, GREEN = (30, 170, 255), (60, 60, 235), (130, 220, 90)
TITANIUM = (196, 186, 176)
OUTLINE_DARK = (14, 16, 20)
STATE_COLORS = {'IDLE': CYAN, 'GRIP': AMBER, 'SATURATED': (20, 120, 255),
                'OVERLOAD': RED, 'NO DATA': TEXT_DIM}
LEVEL_COLORS = {'ok': GREEN, 'warn': AMBER, 'bad': RED, 'off': TEXT_FAINT}

QUALITY = {'REDUCED': dict(strips=3, glow=False, shadow=False, trails=False),
           'BALANCED': dict(strips=7, glow=True, shadow=True, trails=True),
           'HIGH': dict(strips=11, glow=True, shadow=True, trails=True)}
TWIN_SMOOTH_TAU_S = 0.06      # visual latency of finger motion (frame-rate independent)
ORIENT_SMOOTH_TAU_S = 0.08
STALE_IMU_S = 1.0
STALE_FSR_S = 3.0             # assumes the firmware streams FSR continuously; raise if it does not
STALE_SERVO_S = 3.0
TRACK_LOST_S = 1.5            # hand missing shorter than this = "temporarily lost", longer = "stale"
TRAIL_SECONDS = 0.45

LIGHT = unit((-0.45, 0.55, 0.70))
BASES = {'DEFAULT': rotation_matrix(20.0, 0.0, 0.0) @ rotation_matrix(0.0, 155.0, 0.0),
         'FRONT': rotation_matrix(0.0, 180.0, 0.0),
         'SIDE': rotation_matrix(0.0, 90.0, 0.0),
         'ISO': rotation_matrix(28.0, 0.0, 0.0) @ rotation_matrix(0.0, 135.0, 0.0)}
VIEW_ORDER = ['DEFAULT', 'FRONT', 'SIDE', 'ISO']
JOINT_NAMES = [('CMC', 'MCP', 'IP'), ('MCP', 'PIP', 'DIP')]


class History:
    """Timestamped samples with bounded memory. NaN marks missing data."""

    def __init__(self, maxlen):
        self.t = deque(maxlen=maxlen)
        self.v = deque(maxlen=maxlen)

    def add(self, t, v):
        self.t.append(t)
        self.v.append(v)

    def arrays(self, now, window):
        t = np.fromiter(self.t, dtype=float, count=len(self.t))
        v = np.fromiter(self.v, dtype=float, count=len(self.v))
        keep = t >= now - window - 0.5
        return t[keep], v[keep]

    def last(self, n):
        return list(self.v)[-n:]


fsr_hist = History(12000)
motion_hist = History(4000)
imu_hist = [History(12000) for _ in range(3)]      # roll, pitch, yaw


def col8(c):
    return tuple(int(np.clip(v, 0, 255)) for v in c)


def lerp_col(a, b, t):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def scaled(c, s):
    return col8([v * s for v in c])


def draw_cylinder(img, a, ra, b, rb, base, strips):
    """Shaded tapered link: parallel strips lit like a cylinder (diffuse + specular + cyan rim)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = float(np.hypot(d[0], d[1]))
    n = np.array([-d[1], d[0]]) / length if length > 1e-3 else np.array([0.0, 1.0])
    quad = np.array([a + n * (ra + 1.8), b + n * (rb + 1.8), b - n * (rb + 1.8), a - n * (ra + 1.8)], dtype=np.int32)
    cv2.fillConvexPoly(img, quad, OUTLINE_DARK, cv2.LINE_AA)
    for p, r in ((a, ra), (b, rb)):
        cv2.circle(img, (int(p[0]), int(p[1])), max(1, int(round(r + 1.8))), OUTLINE_DARK, -1, cv2.LINE_AA)
    edges = np.linspace(-1.0, 1.0, strips + 1)
    for k in range(strips):
        t0, t1 = edges[k], edges[k + 1]
        tc = 0.5 * (t0 + t1)
        nz = math.sqrt(max(0.0, 1.0 - tc * tc))
        lam = max(0.0, tc * n[0] * LIGHT[0] - tc * n[1] * LIGHT[1] + nz * LIGHT[2])
        bright = 0.26 + 0.86 * lam
        col = [base[i] * bright + 255.0 * 0.30 * lam ** 28 + CYAN[i] * (abs(tc) ** 6) * 0.30 for i in range(3)]
        q = np.array([a + n * ra * t0, b + n * rb * t0, b + n * rb * t1, a + n * ra * t1], dtype=np.int32)
        cv2.fillConvexPoly(img, q, col8(col))
    # panel grooves near both ends give the link a machined look
    for f in (0.14, 0.86):
        p = a + d * f
        r = ra + (rb - ra) * f
        cv2.line(img, (int(p[0] + n[0] * r * 0.96), int(p[1] + n[1] * r * 0.96)),
                 (int(p[0] - n[0] * r * 0.96), int(p[1] - n[1] * r * 0.96)), scaled(base, 0.22), 1, cv2.LINE_AA)


def draw_joint(img, p, r):
    c = (int(p[0]), int(p[1]))
    r = max(2, int(round(r)))
    cv2.circle(img, c, r + 2, OUTLINE_DARK, -1, cv2.LINE_AA)
    cv2.circle(img, c, r, (66, 62, 58), -1, cv2.LINE_AA)
    cv2.circle(img, (c[0] - int(r * 0.22), c[1] - int(r * 0.26)), max(1, int(r * 0.62)), (112, 106, 100), -1, cv2.LINE_AA)
    cv2.circle(img, (c[0] - int(r * 0.34), c[1] - int(r * 0.38)), max(1, int(r * 0.22)), (205, 200, 194), -1, cv2.LINE_AA)


def make_background(w, h):
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    base = np.array(BG0, np.float32) * (1 - yy) + np.array(BG1, np.float32) * yy
    bg = np.broadcast_to(base, (h, w, 3)).copy()
    xs = (np.arange(w, dtype=np.float32) - w / 2) / (w / 2)
    ys = (np.arange(h, dtype=np.float32) - h / 2) / (h / 2)
    r = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2)
    bg *= (1.0 - 0.45 * np.clip(r - 0.45, 0, 1))[:, :, None]
    bg = bg.astype(np.uint8)
    step = max(24, int(min(w, h) / 14))
    for x in range(0, w, step):
        cv2.line(bg, (x, 0), (x, h), (30, 33, 38), 1)
    for y in range(0, h, step):
        cv2.line(bg, (0, y), (w, y), (30, 33, 38), 1)
    return bg


def make_shadow(w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, int(h * 0.80)), (int(w * 0.20), max(3, int(h * 0.030))), 0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(3, h * 0.018))
    return (1.0 - 0.40 * (m.astype(np.float32) / 255.0))[:, :, None]


class TwinView:
    """Articulated hand viewport: smoothing, orbit/pan/zoom, effects. Never touches hardware."""

    def __init__(self):
        self.flex = np.zeros(5)
        self.vel = np.zeros(5)
        self.ori = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        self.base = 'DEFAULT'
        self.yaw_off = 0.0
        self.pitch_off = 0.0
        self.zoom = 1.0
        self.pan = np.zeros(2)
        self.explode = 0.0
        self.explode_on = False
        self.joints_on = False
        self.trails_on = True
        self.idle_rotate = False
        self.dim = 0.0
        self.last_t = None
        self.last_input = time.monotonic()
        self.trails = [deque() for _ in range(5)]
        self._bg = {}
        self._shadow = {}

    def reset_view(self):
        self.base, self.yaw_off, self.pitch_off, self.zoom = 'DEFAULT', 0.0, 0.0, 1.0
        self.pan[:] = 0.0
        self.last_input = time.monotonic()

    def next_view(self):
        self.base = VIEW_ORDER[(VIEW_ORDER.index(self.base) + 1) % len(VIEW_ORDER)]
        self.yaw_off = self.pitch_off = 0.0
        self.last_input = time.monotonic()

    def view_matrix(self):
        return rotation_matrix(self.pitch_off, 0, 0) @ rotation_matrix(0, self.yaw_off, 0) @ BASES[self.base]

    def update(self, target_flex, im, dim_target, now):
        dt = 0.0 if self.last_t is None else float(np.clip(now - self.last_t, 0.0, 0.1))
        self.last_t = now
        a = 1.0 - math.exp(-dt / TWIN_SMOOTH_TAU_S) if dt > 0 else 1.0
        new = self.flex + (np.asarray(target_flex, float) - self.flex) * a
        if dt > 0:
            self.vel = 0.7 * self.vel + 0.3 * (new - self.flex) / dt
        self.flex = new
        ao = 1.0 - math.exp(-dt / ORIENT_SMOOTH_TAU_S) if dt > 0 else 1.0
        for k in self.ori:
            self.ori[k] = wrap180(self.ori[k] + wrap180(im[k] - self.ori[k]) * ao)
        self.explode += ((1.0 if self.explode_on else 0.0) - self.explode) * (1.0 - math.exp(-dt / 0.18))
        self.dim += (dim_target - self.dim) * (1.0 - math.exp(-dt / 0.25))
        if self.idle_rotate and now - self.last_input > 3.0:
            self.yaw_off = wrap180(self.yaw_off + 14.0 * dt)

    def render(self, w, h, quality, contact, imu_ok, now):
        q = QUALITY[quality]
        key = (w, h, bool(q['shadow']))
        if key not in self._bg:
            base = make_background(w, h)
            if q['shadow']:
                base = (base.astype(np.float32) * make_shadow(w, h)).astype(np.uint8)
            self._bg = {key: base}
        img = self._bg[key].copy()
        # turntable rings; tick marks rotate with the orbit angle
        cx, cy = w // 2 + int(self.pan[0]), int(h * 0.80) + int(self.pan[1])
        for fr in (0.20, 0.30, 0.38):
            cv2.ellipse(img, (cx, cy), (int(w * fr), max(4, int(h * fr * 0.15))), 0, 0, 360, BORDER, 1, cv2.LINE_AA)
        for k in range(48):
            ang = math.radians(k * 7.5 + self.yaw_off)
            rx, ry = w * 0.38, h * 0.38 * 0.15
            p0 = (int(cx + math.cos(ang) * rx), int(cy + math.sin(ang) * ry))
            p1 = (int(cx + math.cos(ang) * rx * 1.04), int(cy + math.sin(ang) * ry * 1.04))
            cv2.line(img, p0, p1, BORDER_HI if k % 6 == 0 else BORDER, 1, cv2.LINE_AA)

        R = self.view_matrix() @ rotation_matrix(IMU_SIGN[0] * self.ori['roll'], IMU_SIGN[1] * self.ori['pitch'],
                                                  IMU_SIGN[2] * self.ori['yaw'])
        scale = min(1.75 * h, 2.6 * w) * 0.92 * self.zoom * (1.0 - 0.14 * self.explode)
        origin = (w / 2 + self.pan[0], h * 0.48 + self.pan[1])
        fx = np.zeros_like(img) if q['glow'] else None
        info = self._draw_hand(img, fx, origin, scale, R, contact, imu_ok, q, now)
        if fx is not None:
            small = cv2.GaussianBlur(cv2.resize(fx, (max(2, w // 4), max(2, h // 4))), (9, 9), 0)
            img = cv2.add(img, cv2.resize(small, (w, h)))
            img = cv2.add(img, cv2.convertScaleAbs(fx, alpha=0.6))
        if self.dim > 0.01:
            gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            img = cv2.addWeighted(img, 1.0 - 0.7 * self.dim, gray, 0.7 * self.dim, 0)
        return img, R, info

    def _draw_hand(self, img, fx, origin, scale, R, contact, imu_ok, q, now):
        ox, oy = origin
        e = self.explode

        def proj(p):
            qv = R @ np.asarray(p, float)
            d = max(1.2, 4.0 - qv[2] * 0.25)
            k = scale / d
            return np.array([ox + qv[0] * k, oy - qv[1] * k]), k, float(qv[2])

        def slab(poly2d, t, base, extra_y=0.0):
            shift = e * 0.22
            back = [proj((x, y + extra_y, t + shift)) for x, y in poly2d]
            palm = [proj((x, y + extra_y, -t - shift)) for x, y in poly2d]
            back_near = (R @ np.array([0.0, 0.0, 1.0]))[2] > 0
            near, far = (back, palm) if back_near else (palm, back)
            n_near = np.array([0.0, 0.0, 1.0 if back_near else -1.0])
            lam = max(0.0, float((R @ n_near) @ LIGHT))
            cen = np.mean(poly2d, axis=0)
            far_poly = np.array([p for p, _, _ in far], dtype=np.int32)
            cv2.fillPoly(img, [far_poly], scaled(base, 0.20), cv2.LINE_AA)
            if e < 0.05:
                walls = []
                n_pts = len(poly2d)
                for i in range(n_pts):
                    j = (i + 1) % n_pts
                    ed = poly2d[j] - poly2d[i]
                    nw = np.array([ed[1], -ed[0], 0.0])
                    nw /= (np.linalg.norm(nw) + 1e-9)
                    if nw[:2] @ ((poly2d[i] + poly2d[j]) / 2 - cen) < 0:
                        nw = -nw
                    wl = max(0.0, float((R @ nw) @ LIGHT))
                    quad = np.array([back[i][0], back[j][0], palm[j][0], palm[i][0]], dtype=np.int32)
                    walls.append(((back[i][2] + palm[i][2]) / 2, quad, wl))
                for _, quad, wl in sorted(walls, key=lambda x: x[0]):
                    cv2.fillPoly(img, [quad], col8([base[i] * (0.20 + 0.55 * wl) for i in range(3)]), cv2.LINE_AA)
            near_poly = np.array([p for p, _, _ in near], dtype=np.int32)
            cv2.fillPoly(img, [near_poly], col8([base[i] * (0.42 + 0.62 * lam) for i in range(3)]), cv2.LINE_AA)
            cv2.polylines(img, [near_poly], True, OUTLINE_DARK, 2, cv2.LINE_AA)
            inner = np.array([proj((cen[0] + (x - cen[0]) * 0.88, cen[1] + (y - cen[1]) * 0.88 + extra_y,
                                    (t + shift) * (1 if back_near else -1)))[0] for x, y in poly2d], dtype=np.int32)
            cv2.fillPoly(img, [inner], col8([base[i] * (0.52 + 0.78 * lam) for i in range(3)]), cv2.LINE_AA)
            return back_near, near

        palm2d = PALM[:, :2]
        cuff2d = CUFF[:, :2]
        palm_pts = [proj((x, y, z))[2] for (x, y), z in zip(palm2d, [0.06] * len(palm2d))]
        palm_z = min(palm_pts) - 0.06
        chains = hand_chains(self.flex)
        items = [(palm_z - 0.05, 'cuff', None), (palm_z, 'palm', None)]
        for fi, (pts, radii) in enumerate(chains):
            pts = [p + (pts[1] - pts[0]) / (np.linalg.norm(pts[1] - pts[0]) + 1e-9) * (i * 0.05 * e) for i, p in enumerate(pts)]
            zs = [proj(p)[2] for p in pts]
            for i in range(3):
                items.append(((zs[i] + zs[i + 1]) / 2.0, 'seg', (fi, i, pts, radii)))
        items.sort(key=lambda it: it[0])

        strips = q['strips']
        tips = [None] * 5
        joints = []
        for z, kind, data in items:
            if kind == 'cuff':
                back_near, near = slab(cuff2d, 0.07, (150, 142, 134), extra_y=-0.12 * e)
                for f in (0.33, 0.66):
                    y = CUFF[0][1] + (CUFF[3][1] - CUFF[0][1]) * f - 0.12 * e
                    wl, wr = proj((-0.23, y, 0.07 if back_near else -0.07))[0], proj((0.23, y, 0.07 if back_near else -0.07))[0]
                    cv2.line(img, (int(wl[0]), int(wl[1])), (int(wr[0]), int(wr[1])), OUTLINE_DARK, 2, cv2.LINE_AA)
            elif kind == 'palm':
                back_near, near = slab(palm2d, 0.055, TITANIUM)
                zf = (0.055 + e * 0.22) * (1 if back_near else -1)
                if not back_near:
                    for cr in CREASES:
                        line = np.array([proj((x, y, zf))[0] for x, y in cr[:, :2]], dtype=np.int32)
                        cv2.polylines(img, [line], False, scaled(TITANIUM, 0.30), 1, cv2.LINE_AA)
                else:
                    board = np.array([proj((x, y, zf + 0.012))[0] for x, y, _ in BOARD], dtype=np.int32)
                    cv2.fillPoly(img, [board], (40, 44, 48), cv2.LINE_AA)
                    cv2.polylines(img, [board], True, CYAN, 1, cv2.LINE_AA)
                    led = proj((0.0, 0.16, zf + 0.02))[0]
                    cv2.circle(img, (int(led[0]), int(led[1])), 3, GREEN if imu_ok else RED, -1, cv2.LINE_AA)
            else:
                fi, i, pts, radii = data
                a, ka, za = proj(pts[i])
                b, kb, zb = proj(pts[i + 1])
                draw_cylinder(img, a, radii[i] * ka, b, radii[i + 1] * kb, TITANIUM, strips)
                draw_joint(img, a, radii[i] * ka * 0.62)
                level = float(np.clip(abs(self.vel[fi]) / 80.0, 0.0, 1.0))
                if fx is not None and level > 0.05:
                    cv2.circle(fx, (int(a[0]), int(a[1])), max(3, int(radii[i] * ka * 1.25)),
                               col8([c * level * 0.55 for c in CYAN]), -1, cv2.LINE_AA)
                joints.append((fi, i, a, za))
                if i == 2:
                    tip_col = lerp_col(CYAN_DIM, AMBER, contact)
                    cv2.circle(img, (int(b[0]), int(b[1])), max(3, int(radii[3] * kb * 0.58)), col8(tip_col), -1, cv2.LINE_AA)
                    cv2.circle(img, (int(b[0] - radii[3] * kb * 0.2), int(b[1] - radii[3] * kb * 0.2)),
                               max(1, int(radii[3] * kb * 0.25)), col8(lerp_col(tip_col, (255, 255, 255), 0.55)), -1, cv2.LINE_AA)
                    if fx is not None and contact > 0.03:
                        cv2.circle(fx, (int(b[0]), int(b[1])), max(4, int(radii[3] * kb * 1.45)),
                                   col8([c * contact * 0.55 for c in AMBER]), -1, cv2.LINE_AA)
                    tips[fi] = (float(b[0]), float(b[1]))

        if self.trails_on and q['trails'] and fx is not None:
            for fi, tp in enumerate(tips):
                if tp is None:
                    continue
                tr = self.trails[fi]
                tr.append((now, tp[0], tp[1]))
                while tr and now - tr[0][0] > TRAIL_SECONDS:
                    tr.popleft()
                pts = list(tr)
                for k in range(1, len(pts)):
                    fade = (pts[k][0] - (now - TRAIL_SECONDS)) / TRAIL_SECONDS
                    cv2.line(fx, (int(pts[k - 1][1]), int(pts[k - 1][2])), (int(pts[k][1]), int(pts[k][2])),
                             col8([c * fade * 0.85 for c in CYAN]), 2, cv2.LINE_AA)
        else:
            for tr in self.trails:
                tr.clear()

        if self.joints_on:
            for fi, i, a, za in joints:
                names = JOINT_NAMES[0 if fi == 0 else 1]
                share = THUMB['split'] if fi == 0 else FINGER_SPLIT
                ang = self.flex[fi] * (share[i] - (share[i - 1] if i else 0.0))
                cv2.putText(img, f'{names[i]} {ang:.0f}', (int(a[0]) + 6, int(a[1]) - 4), FONT, 0.34, TEXT, 1, cv2.LINE_AA)
        return {'tips': tips}


# ============================================================
# V4 UI: responsive layout, panels, graphs, modes
# ============================================================
ui = dict(mode='RESEARCH', source='BLEND', quality='BALANCED', window=10.0, S=1.0,
          hits=[], hits_prev=[], help=False, fullscreen=False, hand_rect=(0, 0, 1, 1),
          collapsed={'sensors': False, 'graphs': False, 'fingers': False, 'roadmap': True},
          size_class='standard', auto_degraded=False)
twin = TwinView()
SOURCES = ['BLEND', 'CAMERA', 'FSR', 'SERVO']
MODES = ['RESEARCH', 'SHOWCASE', 'DIAGNOSTICS']
WINDOWS = [10.0, 30.0, 60.0]
events = deque(maxlen=60)
T_START = time.monotonic()


def _text_params(scale, thick):
    S = ui['S']
    return scale * S, max(1, int(round(thick * (1.0 if S < 1.4 else 1.6))))


def put(img, text, org, scale=0.45, color=TEXT, thick=1):
    s, th = _text_params(scale, thick)
    cv2.putText(img, text, (int(org[0]), int(org[1])), FONT, s, color, th, cv2.LINE_AA)


def text_w(text, scale=0.45, thick=1):
    s, th = _text_params(scale, thick)
    return cv2.getTextSize(text, FONT, s, th)[0][0]


def put_fit(img, text, org, max_w, scale=0.45, color=TEXT, thick=1):
    while text_w(text, scale, thick) > max_w and scale > 0.24:
        scale *= 0.93
    put(img, text, org, scale, color, thick)


def put_right(img, text, right_x, y, scale=0.45, color=TEXT, thick=1):
    put(img, text, (right_x - text_w(text, scale, thick), y), scale, color, thick)


def inside(rect, pt):
    x, y, w, h = rect
    return x <= pt[0] < x + w and y <= pt[1] < y + h


def panel(c, r, title, key=None, accent=CYAN):
    x, y, w, h = [int(v) for v in r]
    S = ui['S']
    bar = int(26 * S)
    cv2.rectangle(c, (x, y), (x + w, y + h), PANEL_BG, -1)
    cv2.rectangle(c, (x, y), (x + w, y + h), BORDER, 1)
    cv2.rectangle(c, (x + 1, y + 1), (x + w - 1, y + min(bar, h) - 1), BAR_BG, -1)
    cv2.rectangle(c, (x + 1, y + 1), (x + int(4 * S), y + min(bar, h) - 1), accent, -1)
    put_fit(c, title, (x + int(12 * S), y + int(18 * S)), w - int(50 * S), 0.46, TEXT, 1)
    if key:
        glyph = '+' if ui['collapsed'][key] else '-'
        put_right(c, f'[{glyph}]', x + w - int(8 * S), y + int(18 * S), 0.42, TEXT_DIM)
        ui['hits'].append(((x, y, w, bar), ('toggle', key)))
    pad = int(8 * S)
    return (x + pad, y + bar + pad, w - 2 * pad, h - bar - 2 * pad)


def draw_rows(c, r, rows, scale=0.42, label_frac=0.42):
    x, y, w, h = r
    rh = int(23 * ui['S'] * (scale / 0.42) ** 0.5)
    n = max(0, min(len(rows), h // max(rh, 1)))
    for i in range(n):
        label, value, color = rows[i]
        yy = y + int(rh * (i + 0.75))
        put(c, label, (x, yy), scale * 0.92, TEXT_DIM)
        put_fit(c, value, (x + int(w * label_frac), yy), w * (1 - label_frac), scale, color)
    return n


def draw_bar(c, r, frac, color, track=(48, 52, 58)):
    x, y, w, h = [int(v) for v in r]
    cv2.rectangle(c, (x, y), (x + w, y + h), track, -1)
    cv2.rectangle(c, (x, y), (x + int(w * float(np.clip(frac, 0, 1))), y + h), color, -1)


def draw_gizmo(canvas, origin, R, length):
    for e, color, label in (((1, 0, 0), (110, 110, 240), 'X'), ((0, 1, 0), (130, 220, 90), 'Y'), ((0, 0, 1), (235, 170, 90), 'Z')):
        q = R @ np.asarray(e, dtype=float)
        end = (int(origin[0] + q[0] * length), int(origin[1] - q[1] * length))
        cv2.line(canvas, (int(origin[0]), int(origin[1])), end, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (end[0] + 3, end[1] + 4), FONT, 0.38 * ui['S'], color, 1, cv2.LINE_AA)


# ------------------------------- graphs -------------------------------
def decimate_minmax(xs, ys, columns):
    col = xs.astype(np.int32)
    cuts = np.concatenate(([0], np.flatnonzero(np.diff(col)) + 1))
    lo, hi = np.minimum.reduceat(ys, cuts), np.maximum.reduceat(ys, cuts)
    cx = col[cuts]
    px = np.empty(len(cuts) * 2)
    py = np.empty(len(cuts) * 2)
    px[0::2], px[1::2] = cx, cx
    py[0::2], py[1::2] = lo, hi
    return px, py


def draw_graph(c, r, title, series, now, window, vmin, vmax, unit, fmt, last_age, stale_after,
               hlines=(), gap_series=None):
    x, y, w, h = [int(v) for v in r]
    S = ui['S']
    ml, mt, mb = int(46 * S), int(16 * S), int(15 * S)
    gx, gy, gw, gh = x + ml, y + mt, max(10, w - ml - int(6 * S)), max(10, h - mt - mb)
    cv2.rectangle(c, (gx, gy), (gx + gw, gy + gh), (18, 20, 24), -1)
    cv2.rectangle(c, (gx, gy), (gx + gw, gy + gh), BORDER, 1)
    for i in range(5):
        yy = int(gy + gh - gh * i / 4)
        cv2.line(c, (gx, yy), (gx + gw, yy), (36, 40, 46), 1)
        put_right(c, fmt.format(vmin + (vmax - vmin) * i / 4), gx - int(4 * S), yy + int(4 * S), 0.32, TEXT_DIM)
    for i in range(5):
        xx = int(gx + gw * i / 4)
        cv2.line(c, (xx, gy + gh), (xx, gy + gh + int(3 * S)), TEXT_DIM, 1)
        lab = 'now' if i == 4 else f'-{window * (4 - i) / 4:.0f}s'
        put(c, lab, (xx - text_w(lab, 0.3) // 2 if i else xx, gy + gh + int(12 * S)), 0.3, TEXT_DIM)
    t0 = now - window

    def to_px(ts, vs):
        return gx + (ts - t0) / window * gw, gy + gh - (np.clip(vs, vmin, vmax) - vmin) / (vmax - vmin) * gh

    for val, color, label in hlines:
        yy = int(gy + gh - (np.clip(val, vmin, vmax) - vmin) / (vmax - vmin) * gh)
        for xx in range(gx, gx + gw, int(8 * S)):
            cv2.line(c, (xx, yy), (min(xx + int(4 * S), gx + gw), yy), color, 1)
    if gap_series is not None:
        ts, vs = gap_series
        nan = np.isnan(vs)
        if nan.any():
            ov = c.copy()
            i = 0
            while i < len(nan):
                if nan[i]:
                    j = i
                    while j + 1 < len(nan) and nan[j + 1]:
                        j += 1
                    xa = gx + (ts[i] - t0) / window * gw
                    xb = gx + (ts[j + 1] - t0) / window * gw if j + 1 < len(ts) else gx + gw
                    cv2.rectangle(ov, (int(max(gx, xa)), gy), (int(min(gx + gw, xb)), gy + gh), (30, 120, 200), -1)
                    i = j + 1
                else:
                    i += 1
            c[gy:gy + gh, gx:gx + gw] = cv2.addWeighted(ov[gy:gy + gh, gx:gx + gw], 0.30, c[gy:gy + gh, gx:gx + gw], 0.70, 0)
    cur = []
    for name, color, ts, vs in series:
        if len(ts) == 0:
            continue
        xs, ys = to_px(ts, vs)
        valid = ~np.isnan(vs)
        idx = np.flatnonzero(valid & (ts >= t0 - 0.5))
        if len(idx):
            for grp in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                gxs, gys = xs[grp], ys[grp]
                if len(grp) > 3 * gw:
                    gxs, gys = decimate_minmax(gxs, gys, gw)
                pts = np.stack([gxs, gys], axis=1).astype(np.int32)
                cv2.polylines(c, [pts], False, color, max(1, int(1.6 * S)), cv2.LINE_AA)
            cur.append((name, color, vs[idx[-1]]))
    labels = [(f'{name} {fmt.format(v)}{unit}' if len(series) > 1 else f'{fmt.format(v)} {unit}', color) for name, color, v in cur]
    used = sum(text_w(t_, 0.38) + int(10 * S) for t_, _ in labels)
    put_fit(c, title, (x + int(4 * S), y + int(11 * S)), max(int(40 * S), w - used - int(10 * S)), 0.38, TEXT)
    rx = x + w - int(4 * S)
    for txt, color in reversed(labels):
        put_right(c, txt, rx, y + int(11 * S), 0.38, color)
        rx -= text_w(txt, 0.38) + int(10 * S)
    if last_age is not None and last_age > stale_after:
        msg = 'NO DATA' if last_age > 9000 else f'STALE - {last_age:.1f}s since last sample'
        put(c, msg, (gx + int(8 * S), gy + int(18 * S)), 0.42, AMBER, 1)


# ------------------------------- layout -------------------------------
def stack(rect, items, gap):
    x, y, w, h = rect
    bar = int(26 * ui['S'])
    fixed = sum(bar for _, _, col in items if col)
    free = h - fixed - gap * (len(items) - 1)
    tw = sum(wt for _, wt, col in items if not col) or 1.0
    out, cy = {}, y
    for name, wt, col in items:
        hh = bar if col else int(free * wt / tw)
        out[name] = (x, cy, w, hh)
        cy += hh + gap
    return out


def split_cols(rect, fracs, gap):
    x, y, w, h = rect
    avail = w - gap * (len(fracs) - 1)
    out, cx = [], x
    for f in fracs:
        cw = int(avail * f / sum(fracs))
        out.append((cx, y, cw, h))
        cx += cw + gap
    return out


def compute_layout(W, H):
    S = float(np.clip(min(W / 1600.0, H / 900.0), 0.75, 2.0))
    ui['S'] = S
    ui['size_class'] = 'compact' if W < 1500 else ('standard' if W < 2300 else 'large')
    m, hh, fh = int(10 * S), int(52 * S), int(24 * S)
    body = (m, hh + m // 2, W - 2 * m, H - hh - fh - m)
    L = {'S': S, 'm': m, 'hh': hh, 'fh': fh, 'body': body}
    col = ui['collapsed']
    if ui['mode'] == 'SHOWCASE':
        L['hand'] = body
    elif ui['mode'] == 'DIAGNOSTICS':
        c0, c1, c2 = split_cols(body, [0.30, 0.38, 0.32], m)
        cam_h = int(c0[2] * 0.5625) + int(70 * S)
        L['camera'] = (c0[0], c0[1], c0[2], cam_h)
        L['track_diag'] = (c0[0], c0[1] + cam_h + m, c0[2], c0[3] - cam_h - m)
        L['meas'] = c1
        L['events'] = (c2[0], c2[1], c2[2], int(c2[3] * 0.60))
        L['calib'] = (c2[0], c2[1] + int(c2[3] * 0.60) + m, c2[2], c2[3] - int(c2[3] * 0.60) - m)
    elif ui['size_class'] == 'large':
        c0, c1, c2, c3 = split_cols(body, [0.20, 0.36, 0.21, 0.23], m)
        cam_h = int(c0[2] * 0.5625) + int(60 * S)
        L['camera'] = (c0[0], c0[1], c0[2], cam_h)
        L['fingers'] = (c0[0], c0[1] + cam_h + m, c0[2], c0[3] - cam_h - m)
        L['hand'] = c1
        L.update(stack(c2, [('sensors', 0.70, col['sensors']), ('roadmap', 0.30, col['roadmap'])], m))
        L.update(stack(c3, [('graphs', 0.72, col['graphs']), ('events', 0.28, False)], m))
    else:
        fr = [0.27, 0.43, 0.30] if ui['size_class'] == 'compact' else [0.26, 0.41, 0.33]
        c0, c1, c2 = split_cols(body, fr, m)
        cam_h = int(c0[2] * 0.5625) + int(58 * S)
        L['camera'] = (c0[0], c0[1], c0[2], cam_h)
        L['fingers'] = (c0[0], c0[1] + cam_h + m, c0[2], c0[3] - cam_h - m)
        L['hand'] = c1
        L.update(stack(c2, [('sensors', 0.44, col['sensors']), ('graphs', 0.46, col['graphs']),
                            ('roadmap', 0.16, col['roadmap'])], m))
    return L


# ------------------------------- panels -------------------------------
def draw_header(c, W, L, snap):
    S, m = L['S'], L['m']
    cv2.rectangle(c, (0, 0), (W, L['hh']), (18, 20, 23), -1)
    cv2.line(c, (0, L['hh']), (W, L['hh']), BORDER, 1)
    put(c, "TRUE MAN'S HAND", (m, int(28 * S)), 0.72, TEXT, 2)
    put(c, 'IBPAS VISION X  |  RESEARCH PROTOTYPE', (m, int(44 * S)), 0.32, TEXT_DIM)
    x = m + text_w("TRUE MAN'S HAND", 0.72, 2) + int(28 * S)
    for i, md in enumerate(MODES):
        lab = f'{i + 1} {md}'
        tw = text_w(lab, 0.40) + int(18 * S)
        active = ui['mode'] == md
        cv2.rectangle(c, (x, int(12 * S)), (x + tw, int(36 * S)), (60, 52, 22) if active else BAR_BG, -1)
        cv2.rectangle(c, (x, int(12 * S)), (x + tw, int(36 * S)), CYAN if active else BORDER, 1)
        put(c, lab, (x + int(9 * S), int(29 * S)), 0.40, TEXT if active else TEXT_DIM)
        ui['hits'].append(((x, int(12 * S), tw, int(24 * S)), ('mode', md)))
        x += tw + int(6 * S)
    right = W - m
    long = ui['size_class'] != 'compact'
    for label, level, detail in reversed(snap['status']):
        txt = f'{label} {detail}' if (long and detail) else label
        tw = text_w(txt, 0.36)
        right -= tw
        put(c, txt, (right, int(28 * S)), 0.36, TEXT if level == 'ok' else LEVEL_COLORS[level])
        cv2.circle(c, (right - int(8 * S), int(24 * S)), int(4 * S), LEVEL_COLORS[level], -1, cv2.LINE_AA)
        right -= int(24 * S)
    put_right(c, f"TWIN SOURCE: {ui['source']}", W - m, int(44 * S), 0.34, TEXT_DIM)


def draw_footer(c, W, H, L, snap):
    S = L['S']
    cv2.rectangle(c, (0, H - L['fh']), (W, H), (18, 20, 23), -1)
    cv2.line(c, (0, H - L['fh']), (W, H - L['fh']), BORDER, 1)
    y = H - int(8 * S)
    if ui['mode'] == 'SHOWCASE':
        put(c, 'Research prototype - not a clinically validated or safety-certified medical device.', (L['m'], y), 0.34, TEXT_DIM)
    else:
        put_fit(c, '1/2/3 MODE  F SOURCE  V VIEW  E EXPLODE  J JOINTS  T TRAILS  U QUALITY  W WINDOW  O IDLE-ROTATE  '
                   'C TARE  G GYRO  Z YAW  X FULLSCREEN  H HELP  Q EXIT', (L['m'], y), W * 0.66, 0.33, TEXT_DIM)
    perf = f"UI {snap['ui_fps']:.0f} FPS | RENDER {snap['render_ms']:.1f} ms | CAM {snap['vis']['cam_fps']:.1f} FPS | {ui['quality']}"
    put_right(c, perf, W - L['m'], y, 0.34, TEXT_DIM)


def draw_camera(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'LIVE CAMERA / VISION', None)
    x, y, w, h = inner
    status_h = int(34 * S)
    vw = w
    vh = int(w * 9 / 16)
    if vh > h - status_h:
        vh = h - status_h
        vw = int(vh * 16 / 9)
    fx = x + (w - vw) // 2
    frame = snap['vis']['frame']
    if frame is not None and vw > 10 and vh > 10:
        c[y:y + vh, fx:fx + vw] = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_AREA)
    else:
        cv2.rectangle(c, (fx, y), (fx + vw, y + vh), (20, 22, 26), -1)
        put(c, 'WAITING FOR CAMERA', (fx + int(12 * S), y + vh // 2), 0.5, TEXT_DIM)
    cv2.rectangle(c, (fx, y), (fx + vw, y + vh), BORDER, 1)
    if not snap['vis']['cam_ok']:
        ov = c[y:y + vh, fx:fx + vw].copy()
        cv2.rectangle(c, (fx, y), (fx + vw, y + vh), (20, 20, 70), -1)
        c[y:y + vh, fx:fx + vw] = cv2.addWeighted(c[y:y + vh, fx:fx + vw], 0.6, ov, 0.4, 0)
        put(c, 'CAMERA FAILURE', (fx + int(12 * S), y + int(28 * S)), 0.7, RED, 2)
    lvl = snap['track_level']
    cv2.circle(c, (x + int(6 * S), y + vh + int(14 * S)), int(5 * S), LEVEL_COLORS[lvl], -1, cv2.LINE_AA)
    v = snap['vis']
    conf = f"  {v['label']} {v['conf']:.0f}%" if snap['track_state'] == 'TRACKED' else ''
    put_fit(c, f"{snap['track_state']}{conf}", (x + int(16 * S), y + vh + int(18 * S)), w * 0.55, 0.45, LEVEL_COLORS[lvl] if lvl != 'ok' else TEXT)
    put_right(c, f"CAM {v['cam_fps']:.1f} FPS", x + w, y + vh + int(18 * S), 0.42, TEXT_DIM)
    put(c, 'MediaPipe landmarks shown on camera image' if v['frame'] is not None else '', (x, y + vh + int(31 * S)), 0.30, TEXT_FAINT)


def draw_fingers(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'FINGERS: CAMERA ESTIMATE / COMMAND / REPORTED', 'fingers')
    if ui['collapsed']['fingers'] or r[3] < 60 * S:
        return
    x, y, w, h = inner
    wide = w > 200 * S
    cols = {'name': 0, 'bar': 0.19, 'cmd': 0.64, 'pwm': 0.77, 'twin': 0.90} if wide else {'name': 0, 'bar': 0.22, 'pwm': 0.80}
    hdr = {'bar': 'CAM EST', 'cmd': 'CMD', 'pwm': 'PWM', 'twin': 'TWIN'}
    for k, fx_ in cols.items():
        if k in hdr:
            put(c, hdr[k], (x + int(w * fx_), y + int(10 * S)), 0.31, TEXT_DIM)
    rh = min(int(54 * S), (h - int(16 * S)) // 5)
    v = snap['vis']
    tracked = snap['track_state'] == 'TRACKED'
    for i in range(5):
        yy = y + int(16 * S) + i * rh
        put(c, FINGER_NAMES[i], (x, yy + int(rh * 0.62)), 0.38, TEXT)
        have = v['angles'] is not None
        ang = v['angles'][i] if have else 0.0
        bw = int(w * (0.30 if wide else 0.50))
        draw_bar(c, (x + int(w * cols['bar']), yy + int(rh * 0.20), bw, int(rh * 0.40)), ang / 180.0,
                 CYAN if tracked else CYAN_DIM)
        put(c, f'{ang:3.0f}' if have else '--', (x + int(w * cols['bar']) + bw + int(5 * S), yy + int(rh * 0.62)), 0.36,
            TEXT if tracked else TEXT_DIM)
        if 'cmd' in cols:
            cmd = v['cmd']
            put(c, f'{cmd[i]:3d}' if cmd is not None and snap['link'] else '--', (x + int(w * cols['cmd']), yy + int(rh * 0.62)), 0.36, TEXT)
        pw = snap['pwm'][i] if snap['servo_age'] < 9000 else None
        put(c, f'{pw}' if pw is not None else '--', (x + int(w * cols['pwm']), yy + int(rh * 0.62)), 0.36,
            AMBER if snap['servo_age'] > STALE_SERVO_S else TEXT)
        if 'twin' in cols:
            put(c, f'{twin.flex[i]:3.0f}', (x + int(w * cols['twin']), yy + int(rh * 0.62)), 0.36, TEXT)
    put(c, 'CMD = last ANGLES sent (blank if Arduino offline). PWM = reported by Arduino.', (x, y + h - int(2 * S)), 0.28, TEXT_FAINT)


def sensor_rows(snap):
    """Priority-ordered; draw_rows shows as many as fit (compact screens simply show fewer)."""
    im, S_ = snap['imu'], snap['imu_age']
    imu_txt = 'ONLINE' if snap['imu_ok'] else ('WAITING' if not im['ready'] else f'STALE {S_:.1f}s')
    fa = snap['fsr_age']
    fsr_txt = 'NO DATA' if fa > 9000 else (f'{fa * 1000:.0f} ms ago' if fa < STALE_FSR_S else f'STALE {fa:.1f}s')
    sc = STATE_COLORS.get(snap['fsr_state'], TEXT)
    return [('IMU', imu_txt, GREEN if snap['imu_ok'] else AMBER),
            ('ROLL/PITCH/YAW', f"{im['roll']:+.1f} {im['pitch']:+.1f} {im['yaw']:+.1f} deg*", TEXT),
            ('FSR FORCE', f"{snap['force']:.2f} N", TEXT),
            ('FSR STATE', snap['fsr_state'], sc),
            ('FSR DATA', fsr_txt, GREEN if 0 <= fa < STALE_FSR_S else AMBER),
            ('ACCEL X/Y/Z', f"{im['ax']:+.2f} {im['ay']:+.2f} {im['az']:+.2f}", TEXT),
            ('GYRO X/Y/Z', f"{im['gx']:+.1f} {im['gy']:+.1f} {im['gz']:+.1f}", TEXT),
            ('ACC TRUST', f"{im['acc_trust'] * 100:.0f} %", TEXT),
            ('SAMPLE', f"{im['timestamp_ms'] if im['timestamp_ms'] is not None else '--'} ms", TEXT),
            ('READ ERRORS', str(im['read_errors']), AMBER if im['read_errors'] else TEXT),
            ('TARE / GYRO', f"{fsr_model.tare:.2f} N  |  {im['cal_msg'][11:]}", TEXT_DIM)]


def draw_sensors(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'LIVE SENSOR PARAMETERS', 'sensors')
    if ui['collapsed']['sensors'] or r[3] < 60 * S:
        return
    x, y, w, h = inner
    reserve = int(46 * S)
    draw_rows(c, (x, y, w, h - reserve), sensor_rows(snap))
    by = y + h - reserve + int(6 * S)
    put(c, f"VIRTUAL CURL {snap['curl_pct']:.0f}%  (source {ui['source']})", (x, by + int(8 * S)), 0.36, TEXT)
    draw_bar(c, (x, by + int(14 * S), w, int(10 * S)), snap['curl_pct'] / 100.0, STATE_COLORS.get(snap['fsr_state'], CYAN))
    put(c, f"*Fused orientation. Single FSR: contact location not resolved. Units as labelled by firmware.", (x, by + int(36 * S)), 0.27, TEXT_FAINT)


def draw_graph_panel(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, f"TELEMETRY - {ui['window']:.0f} s WINDOW  [W]", 'graphs')
    if ui['collapsed']['graphs'] or r[3] < 80 * S:
        return
    x, y, w, h = inner
    now, win = snap['now'], ui['window']
    n = int(np.clip(h // int(96 * S), 1, 3))
    gh = (h - (n - 1) * int(6 * S)) // n
    items = []
    ft, fv = fsr_hist.arrays(now, win)
    items.append(('FSR FORCE', [('FSR', CYAN, ft, fv)], 0.0, 5.0, 'N*', '{:.1f}', snap['fsr_age'], STALE_FSR_S,
                  [(fsr_model.contact_n, AMBER, 'contact'), (fsr_model.full_n, AMBER, 'full'), (FSR_OVERLOAD_N, RED, 'overload')], None))
    mt, mv = motion_hist.arrays(now, win)
    items.append(('AVG FINGER ANGLE (camera; amber = no tracking)', [('AVG', GREEN, mt, mv)], 0.0, 180.0, ' deg', '{:.0f}',
                  None, 0, (), (mt, mv)))
    it = [imu_hist[k].arrays(now, win) for k in range(3)]
    items.append(('IMU ORIENTATION', [('R', CYAN, it[0][0], it[0][1]), ('P', (150, 220, 120), it[1][0], it[1][1]),
                                      ('Y', (220, 160, 200), it[2][0], it[2][1])], -180.0, 180.0, '', '{:.0f}',
                  snap['imu_age'], STALE_IMU_S, (), None))
    for k in range(n):
        title, series, vmin, vmax, unit, fmt, age, stale, hl, gap = items[k]
        draw_graph(c, (x, y + k * (gh + int(6 * S)), w, gh), title, series, now, win, vmin, vmax, unit, fmt, age, stale, hl, gap)


def draw_roadmap(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'FUTURE INTEGRATIONS - NOT CONNECTED', 'roadmap', accent=TEXT_FAINT)
    if ui['collapsed']['roadmap'] or r[3] < 70 * S:
        return
    x, y, w, h = inner
    rows = [('Raspberry Pi 5', 'future high-level processing', TEXT_DIM), ('EMG', 'future acquisition + intent decoding', TEXT_DIM),
            ('STATUS', 'NOT IMPLEMENTED - no live data', AMBER)]
    draw_rows(c, (x, y, w, h), rows, 0.36, 0.30)


def draw_events(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'EVENT LOG (SERIAL / CAMERA / SYSTEM)', None, accent=TEXT_FAINT)
    x, y, w, h = inner
    rh = int(17 * S)
    n = max(1, h // rh)
    for i, (t, msg) in enumerate(list(events)[-n:]):
        mm, ss = divmod(int(t - T_START), 60)
        put_fit(c, f'[{mm:02d}:{ss:02d}] {msg}', (x, y + int(rh * (i + 0.8))), w, 0.32, TEXT_DIM)


def draw_hand_panel(c, r, snap, L, view_img, R):
    S = L['S']
    x, y, w, h = [int(v) for v in r]
    c[y:y + h, x:x + w] = view_img
    cv2.rectangle(c, (x, y), (x + w, y + h), BORDER, 1)
    ui['hand_rect'] = (x, y, w, h)
    put(c, f"3D DIGITAL TWIN - ARTICULATED HAND", (x + int(12 * S), y + int(20 * S)), 0.46, TEXT)
    banners = snap['banners']
    by = y + int(40 * S)
    for txt, level in banners:
        tw = text_w(txt, 0.38) + int(16 * S)
        cv2.rectangle(c, (x + int(10 * S), by - int(14 * S)), (x + int(10 * S) + tw, by + int(6 * S)), (22, 24, 28), -1)
        cv2.rectangle(c, (x + int(10 * S), by - int(14 * S)), (x + int(10 * S) + tw, by + int(6 * S)), LEVEL_COLORS[level], 1)
        put(c, txt, (x + int(18 * S), by), 0.38, LEVEL_COLORS[level])
        by += int(24 * S)
    draw_gizmo(c, (x + int(40 * S), y + h - int(50 * S)), R, 30 * S)
    put(c, f"VIEW {twin.base}  ZOOM {twin.zoom:.1f}x  {'EXPLODED ' if twin.explode_on else ''}{'JOINTS ' if twin.joints_on else ''}"
           f"{'TRAILS ' if twin.trails_on else ''}", (x + int(80 * S), y + h - int(46 * S)), 0.34, TEXT_DIM)
    if ui['mode'] != 'SHOWCASE':
        put(c, 'DRAG ORBIT | RIGHT-DRAG PAN | WHEEL ZOOM | DOUBLE-CLICK RESET', (x + int(80 * S), y + h - int(30 * S)), 0.30, TEXT_FAINT)


def draw_showcase(c, r, snap, L):
    S = L['S']
    x, y, w, h = [int(v) for v in r]
    if snap['fsr_state'] in ('GRIP', 'SATURATED', 'OVERLOAD'):
        put_right(c, f"CONTACT  {snap['force']:.2f} N", x + w - int(16 * S), y + int(30 * S), 0.9, STATE_COLORS[snap['fsr_state']], 2)
    cards_y = y + h - int(96 * S)
    cw = w // 5
    for i in range(5):
        cx = x + i * cw
        ov = c[cards_y:y + h - int(8 * S), cx + 6:cx + cw - 6].copy()
        cv2.rectangle(c, (cx + 6, cards_y), (cx + cw - 6, y + h - int(8 * S)), (20, 22, 26), -1)
        c[cards_y:y + h - int(8 * S), cx + 6:cx + cw - 6] = cv2.addWeighted(c[cards_y:y + h - int(8 * S), cx + 6:cx + cw - 6], 0.8, ov, 0.2, 0)
        put(c, FINGER_NAMES[i], (cx + int(18 * S), cards_y + int(22 * S)), 0.44, TEXT_DIM)
        put(c, f'{twin.flex[i]:.0f}', (cx + int(18 * S), cards_y + int(62 * S)), 1.1, TEXT, 2)
        put(c, 'deg', (cx + int(18 * S) + text_w(f'{twin.flex[i]:.0f}', 1.1, 2) + int(6 * S), cards_y + int(62 * S)), 0.4, TEXT_DIM)
        draw_bar(c, (cx + int(18 * S), cards_y + int(74 * S), cw - int(48 * S), int(6 * S)), twin.flex[i] / 180.0, CYAN)
    put(c, 'TWIN ANGLES (deg), source: ' + ui['source'], (x + int(14 * S), cards_y - int(8 * S)), 0.34, TEXT_DIM)


def draw_diag_camera_tracking(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'CAMERA + TRACKING DIAGNOSTICS', None)
    v = snap['vis']
    rows = [('CAMERA', 'OK' if v['cam_ok'] else 'FAILURE', GREEN if v['cam_ok'] else RED),
            ('CAMERA FPS', f"{v['cam_fps']:.1f}", TEXT), ('TRACKING', snap['track_state'], LEVEL_COLORS[snap['track_level']]),
            ('HAND / CONF', f"{v['label']} {v['conf']:.1f}%", TEXT),
            ('LAST VALID', f"{v['angles_age']:.2f} s ago" if v['angles'] is not None else 'never', TEXT),
            ('LOST / STALE AFTER', f'{TRACK_LOST_S:.1f} s', TEXT_DIM),
            ('CAM EST ANGLES', ' '.join(f'{a:.0f}' for a in v['angles']) if v['angles'] is not None else '--', TEXT)]
    draw_rows(c, inner, rows)


def draw_diag_meas(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'COMMANDS  |  MEASUREMENTS  |  ESTIMATES', None)
    x, y, w, h = inner
    v, im = snap['vis'], snap['imu']
    cmd_txt = ' '.join(str(a) for a in v['cmd']) if v['cmd'] is not None else '--'
    secs = [('COMMANDS (sent to Arduino)', CYAN, [
                ('LINK', f"{'ONLINE' if snap['link'] else 'OFFLINE'}  {args.baud if args else ''} baud", GREEN if snap['link'] else RED),
                ('LAST ANGLES', cmd_txt, TEXT), ('CMD AGE', f"{v['cmd_age']:.2f} s" if v['cmd'] is not None else '--', TEXT)]),
            ('MEASUREMENTS (as reported)', GREEN, [
                ('FSR', f"{snap['force']:.3f} N*  age {snap['fsr_age']:.2f}s" if snap['fsr_age'] < 9000 else 'NO DATA', TEXT),
                ('SERVO PWM', ' '.join(str(p) for p in snap['pwm']) if snap['servo_age'] < 9000 else 'NO DATA', TEXT),
                ('ACCEL', f"{im['ax']:+.2f} {im['ay']:+.2f} {im['az']:+.2f} m/s2*", TEXT),
                ('GYRO', f"{im['gx']:+.1f} {im['gy']:+.1f} {im['gz']:+.1f} deg/s*", TEXT),
                ('IMU AGE', f"{snap['imu_age']:.2f} s" if snap['imu_age'] < 9000 else 'NO DATA', GREEN if snap['imu_ok'] else AMBER)]),
            ('ESTIMATES (computed)', AMBER, [
                ('FUSED R/P/Y', f"{im['roll']:+.1f} {im['pitch']:+.1f} {im['yaw']:+.1f} deg", TEXT),
                ('ACC TRUST', f"{im['acc_trust'] * 100:.0f} %", TEXT),
                ('FSR -> CURL', f"{snap['fsr_flex']:.1f} deg ({snap['fsr_state']})", STATE_COLORS.get(snap['fsr_state'], TEXT)),
                ('TWIN TARGET', ' '.join(f'{a:.0f}' for a in snap['twin_target']), TEXT)])]
    yy = y
    rh = int(23 * S)
    for title, color, rows in secs:
        cv2.rectangle(c, (x, yy), (x + int(4 * S), yy + rh - int(6 * S)), color, -1)
        put(c, title, (x + int(10 * S), yy + int(15 * S)), 0.40, color)
        yy += rh
        n = draw_rows(c, (x, yy, w, rh * len(rows)), rows, 0.38, 0.34)
        yy += rh * len(rows) + int(8 * S)
    gh = int(110 * S)
    free = y + h - int(14 * S) - yy
    now, win = snap['now'], ui['window']
    if free >= 2 * gh + int(6 * S):
        ft, fv = fsr_hist.arrays(now, win)
        draw_graph(c, (x, yy, w, gh), 'FSR FORCE', [('FSR', CYAN, ft, fv)], now, win, 0.0, 5.0, 'N*', '{:.1f}', snap['fsr_age'], STALE_FSR_S,
                   [(fsr_model.contact_n, AMBER, 'contact'), (FSR_OVERLOAD_N, RED, 'overload')])
        it = [imu_hist[k].arrays(now, win) for k in range(3)]
        draw_graph(c, (x, yy + gh + int(6 * S), w, gh), 'IMU ORIENTATION', [('R', CYAN, it[0][0], it[0][1]), ('P', (150, 220, 120), it[1][0], it[1][1]),
                   ('Y', (220, 160, 200), it[2][0], it[2][1])], now, win, -180.0, 180.0, '', '{:.0f}', snap['imu_age'], STALE_IMU_S)
    put(c, '*Units are as labelled by the existing code; verify against the Arduino sketch.', (x, y + h - int(2 * S)), 0.28, TEXT_FAINT)


def draw_diag_calib(c, r, snap, L):
    inner = panel(c, r, 'CALIBRATION / SERIAL / PERFORMANCE', None, accent=TEXT_FAINT)
    im = snap['imu']
    st = snap['stats']
    rows = [('FSR TARE', f'{fsr_model.tare:.3f} N', TEXT), ('GYRO', im['cal_msg'][11:], TEXT),
            ('SERIAL LINES', f"{st['lines']}  FSR {st['fsr']}  SERVO {st['servo']}", TEXT),
            ('IMU OK / ERR', f"{st['imu_ok']} / {im['read_errors']}", AMBER if im['read_errors'] else TEXT),
            ('MALFORMED', str(st['bad']), AMBER if st['bad'] else TEXT),
            ('UI FPS / RENDER', f"{snap['ui_fps']:.0f} / {snap['render_ms']:.1f} ms", TEXT),
            ('QUALITY', ui['quality'] + (' (auto-reduced)' if ui['auto_degraded'] else ''), TEXT)]
    draw_rows(c, inner, rows, 0.38, 0.40)


def draw_help(c, W, H, L):
    S = L['S']
    lines = ['KEYS', '1 / 2 / 3  Research / Showcase / Diagnostics     X  Fullscreen',
             'F  Twin source: BLEND > CAMERA > FSR > SERVO',
             'V  View: default / front / side / iso     E  Exploded     J  Joint angles (model-derived)',
             'T  Motion trails     U  Quality     W  Graph window     O  Idle rotation',
             'C  Tare FSR     G  Gyro calibrate (hold still)     Z  Zero yaw     Q / Esc  Exit',
             'MOUSE (hand view)', 'Drag: orbit    Right-drag: pan    Wheel: zoom    Double-click: reset',
             'Click a panel title to collapse / expand it.   H closes this help.']
    bw, bh = int(W * 0.62), int(len(lines) * 26 * S + 24 * S)
    x, y = (W - bw) // 2, (H - bh) // 2
    ov = c.copy()
    cv2.rectangle(ov, (x, y), (x + bw, y + bh), (10, 12, 14), -1)
    c[:] = cv2.addWeighted(ov, 0.88, c, 0.12, 0)
    cv2.rectangle(c, (x, y), (x + bw, y + bh), CYAN, 1)
    for i, ln in enumerate(lines):
        head = ln in ('KEYS', 'MOUSE (hand view)')
        put(c, ln, (x + int(16 * S), y + int(28 * S) + i * int(26 * S)), 0.5 if head else 0.44, CYAN if head else TEXT)


def draw_ui(W, H, snap, view_img_fn):
    """Render one full frame at the actual window size. view_img_fn(w, h) -> (image, R)."""
    ui['hits'] = []
    L = compute_layout(W, H)
    c = np.empty((H, W, 3), dtype=np.uint8)
    c[:] = BG0
    draw_header(c, W, L, snap)
    if ui['mode'] == 'DIAGNOSTICS':
        draw_camera(c, L['camera'], snap, L)
        draw_diag_camera_tracking(c, L['track_diag'], snap, L)
        draw_diag_meas(c, L['meas'], snap, L)
        draw_events(c, L['events'], snap, L)
        draw_diag_calib(c, L['calib'], snap, L)
    else:
        hx, hy, hw, hh_ = L['hand']
        view_img, R = view_img_fn(int(hw), int(hh_))
        draw_hand_panel(c, L['hand'], snap, L, view_img, R)
        if ui['mode'] == 'SHOWCASE':
            draw_showcase(c, L['hand'], snap, L)
        else:
            draw_camera(c, L['camera'], snap, L)
            draw_fingers(c, L['fingers'], snap, L)
            draw_sensors(c, L['sensors'], snap, L)
            if 'graphs' in L:
                draw_graph_panel(c, L['graphs'], snap, L)
            if 'roadmap' in L:
                draw_roadmap(c, L['roadmap'], snap, L)
            if 'events' in L:
                draw_events(c, L['events'], snap, L)
    draw_footer(c, W, H, L, snap)
    if ui['help']:
        draw_help(c, W, H, L)
    return c


# ============================================================
# V4 MAIN: camera/vision worker thread + UI/render loop
# (serial already has its own reader thread)
# ============================================================
vis_lock = threading.Lock()
vis = dict(frame=None, angles=None, angles_t=0.0, conf=0.0, label='NONE', cam_ok=True,
           cam_fps=0.0, cmd=None, cmd_t=0.0)
CSV_HEADER = ['Timestamp', 'FPS', 'Hand_Confidence', 'Thumb_Angle', 'Index_Angle',
              'Middle_Angle', 'Ring_Angle', 'Pinky_Angle', 'FSR_Force',
              'Servo0_PWM', 'Servo1_PWM', 'Servo2_PWM', 'Servo3_PWM', 'Servo4_PWM',
              'Serial_Active', 'IMU_AccelX', 'IMU_AccelY', 'IMU_AccelZ',
              'IMU_GyroX', 'IMU_GyroY', 'IMU_GyroZ', 'IMU_Roll', 'IMU_Pitch',
              'IMU_Yaw', 'IMU_Ready', 'IMU_AccTrust', 'FSR_State', 'FSR_Twin_Flex',
              'Tracking_State']


def tracking_state(v, now):
    if not v['cam_ok']:
        return 'CAMERA FAILURE', 'bad'
    if v['angles'] is None:
        return 'NO HAND YET', 'warn'
    age = now - v['angles_t']
    if age < 0.25:
        return 'TRACKED', 'ok'
    if age < TRACK_LOST_S:
        return f'LOST ({age:.1f}s)', 'warn'
    return f'STALE ({age:.0f}s)', 'warn'


def vision_loop(cap, hands, mp_hands, mp_draw, csv_writer, csv_file):
    """Camera + MediaPipe + ANGLES commands. Same processing as before, off the render thread."""
    prev = time.time()
    fps = 0.0
    fail_since = None
    while running:
        success, frame = cap.read()
        now = time.monotonic()
        if not success:
            fail_since = fail_since or now
            if now - fail_since > 1.0 and vis['cam_ok']:
                with vis_lock:
                    vis['cam_ok'] = False
                log_event('[CAMERA] frame grab failing')
            time.sleep(0.01)
            continue
        if fail_since is not None and not vis['cam_ok']:
            log_event('[CAMERA] recovered')
        fail_since = None
        frame = cv2.flip(frame, 1)
        if frame.shape[1] != 1280 or frame.shape[0] != 720:
            frame = cv2.resize(frame, (1280, 720))
        t = time.time()
        if t - prev > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / (t - prev))
        prev = t
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tracked, angles, conf, label, sent = False, None, 0.0, 'NONE', None
        if result.multi_hand_landmarks and result.multi_handedness:
            hl = result.multi_hand_landmarks[0]
            hd = result.multi_handedness[0]
            label = hd.classification[0].label.upper()
            conf = hd.classification[0].score * 100
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            angles = amplify_angles(smooth_angles(calculate_finger_angles(hl.landmark)))
            tracked = True
            if serial_active:
                cmd = [int(np.clip(a, 0, 180)) for a in angles]
                if send_command('ANGLES,' + ','.join(str(a) for a in cmd)):
                    sent = cmd
        with vis_lock:
            vis.update(frame=frame, conf=conf if tracked else vis['conf'], cam_ok=True, cam_fps=fps,
                       label=label if tracked else vis['label'])
            if tracked:
                vis.update(angles=angles, angles_t=now)
            if sent is not None:
                vis.update(cmd=sent, cmd_t=now)
        motion_hist.add(now, float(np.mean(angles)) if tracked else float('nan'))   # NaN = missing, not zero
        if csv_writer:
            with data_lock:
                force, pwm, im, link = fsr_force, list(servo_pwm), imu_fusion.snapshot(), serial_active
            tstate, _ = tracking_state(dict(vis), now)
            csv_writer.writerow([datetime.now().isoformat(), round(fps, 2), round(conf, 2),
                                 *([int(a) for a in angles] if tracked else [''] * 5), round(force, 3), *pwm, link,
                                 round(im['ax'], 3), round(im['ay'], 3), round(im['az'], 3),
                                 round(im['gx'], 2), round(im['gy'], 2), round(im['gz'], 2),
                                 round(im['roll'], 2), round(im['pitch'], 2), round(im['yaw'], 2),
                                 im['ready'], round(im['acc_trust'], 2), fsr_model.state, round(fsr_model.flex, 1),
                                 tstate.split(' ')[0]])
            csv_file.flush()


def twin_target(source, v, pwm, servo_age, fsr_flex, fsr_valid):
    cam = np.asarray(v['angles'], float) if v['angles'] is not None else np.zeros(5)
    fsr = fsr_flex * FSR_FINGER_WEIGHT if fsr_valid else np.zeros(5)
    if source == 'CAMERA':
        return np.clip(cam, 0, 180)
    if source == 'FSR':
        return np.clip(fsr, 0, 180)
    if source == 'SERVO':
        if servo_age > 9000:
            return np.zeros(5)
        return np.clip((np.asarray(pwm, float) - SERVO_MIN) / (SERVO_MAX - SERVO_MIN) * 180.0, 0, 180)
    return np.clip(np.maximum(cam, fsr), 0, 180)       # BLEND (V3.5 behaviour)


def window_size():
    try:
        _, _, w, h = cv2.getWindowImageRect(WIN_MAIN)
        if w >= 200 and h >= 200:
            return int(np.clip(w, 960, 3840)), int(np.clip(h, 540, 2160))
    except cv2.error:
        pass
    return 1360, 770


def set_fullscreen(on):
    try:
        cv2.setWindowProperty(WIN_MAIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
    except cv2.error:
        pass
    ui['fullscreen'] = on


def set_mode(mode):
    old = ui['mode']
    if mode == old:
        return
    ui['mode'] = mode
    if mode == 'SHOWCASE':
        set_fullscreen(True)
        twin.idle_rotate = True
    elif old == 'SHOWCASE':
        set_fullscreen(False)
        twin.idle_rotate = False
    log_event(f'[UI] mode = {mode}')


drag = {'kind': None, 'last': (0, 0)}


def on_mouse(event, x, y, flags, param):
    in_hand = inside(ui['hand_rect'], (x, y)) and ui['mode'] != 'DIAGNOSTICS'
    if event == cv2.EVENT_LBUTTONDOWN:
        for rect, action in ui['hits_prev']:
            if inside(rect, (x, y)):
                if action[0] == 'mode':
                    set_mode(action[1])
                elif action[0] == 'toggle':
                    ui['collapsed'][action[1]] = not ui['collapsed'][action[1]]
                return
        if in_hand:
            drag.update(kind='orbit', last=(x, y))
            twin.last_input = time.monotonic()
    elif event == cv2.EVENT_RBUTTONDOWN and in_hand:
        drag.update(kind='pan', last=(x, y))
        twin.last_input = time.monotonic()
    elif event == cv2.EVENT_MOUSEMOVE and drag['kind']:
        dx, dy = x - drag['last'][0], y - drag['last'][1]
        drag['last'] = (x, y)
        twin.last_input = time.monotonic()
        if drag['kind'] == 'orbit':
            twin.yaw_off = wrap180(twin.yaw_off + dx * 0.5)
            twin.pitch_off = float(np.clip(twin.pitch_off + dy * 0.5, -85, 85))
        else:
            twin.pan += (dx, dy)
    elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
        drag['kind'] = None
    elif event == cv2.EVENT_MOUSEWHEEL and in_hand:
        try:
            delta = cv2.getMouseWheelDelta(flags)
        except Exception:
            delta = 120 if flags > 0 else -120
        twin.zoom = float(np.clip(twin.zoom * (1.1 ** (delta / 120.0)), 0.5, 3.0))
        twin.last_input = time.monotonic()
    elif event == cv2.EVENT_LBUTTONDBLCLK and in_hand:
        twin.reset_view()


def main():
    global args, running, fsr_model
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='AUTO', help='Arduino USB COM port, e.g. COM5, or AUTO')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--cam', type=int, default=0)
    parser.add_argument('--log', action='store_true')
    parser.add_argument('--fsr-contact', type=float, default=FSR_CONTACT_N, help='N that starts a grip')
    parser.add_argument('--fsr-full', type=float, default=FSR_FULL_N, help='N at which twin curl saturates')
    parser.add_argument('--fsr-max-flex', type=float, default=FSR_MAX_FLEX, help='max virtual curl, deg (0-180)')
    parser.add_argument('--quality', choices=list(QUALITY), default='BALANCED')
    parser.add_argument('--mode', choices=MODES, default='RESEARCH')
    args = parser.parse_args()
    log_event('[BUILD]', BUILD_TAG, '| running file:', os.path.abspath(__file__))
    ui['quality'] = args.quality

    fsr_model = FsrFingerModel(args.fsr_contact, args.fsr_full, float(np.clip(args.fsr_max_flex, 0, 180)))

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=1,
                           min_detection_confidence=0.65, min_tracking_confidence=0.65)
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise RuntimeError('Laptop camera could not be opened.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    csv_file = csv_writer = None
    if args.log:
        filename = 'true_mans_hand_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv'
        csv_file = open(filename, 'w', newline='', encoding='utf-8')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(CSV_HEADER)

    connect_serial()
    threading.Thread(target=serial_reader, daemon=True).start()
    time.sleep(0.5)
    if serial_active:
        send_command('HELLO')
        time.sleep(0.2)

    cv2.namedWindow(WIN_MAIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_MAIN, 1360, 740)
    cv2.setMouseCallback(WIN_MAIN, on_mouse)
    vthread = threading.Thread(target=vision_loop, args=(cap, hands, mp_hands, mp_draw, csv_writer, csv_file), daemon=True)
    vthread.start()
    set_mode(args.mode)

    last_f_rx, first = 0.0, True
    ui_fps, render_ms, slow_since, last_loop = 30.0, 5.0, None, time.perf_counter()
    try:
        while True:
            t_loop = time.perf_counter()
            now = time.monotonic()
            W, H = window_size()
            if first:
                compute_layout(W, H)
                ui['collapsed']['roadmap'] = ui['size_class'] == 'compact'
                first = False

            with data_lock:
                force, pwm, imlog, link = fsr_force, list(servo_pwm), imu_fusion.snapshot(), serial_active
                f_rx, s_rx, st = fsr_rx, servo_rx, dict(stats)
            with vis_lock:
                v = dict(vis)
            fsr_age = now - f_rx if f_rx else 1e4
            servo_age = now - s_rx if s_rx else 1e4
            imu_age = now - imlog['last_rx'] if imlog['last_rx'] else 1e4
            imu_ok = bool(imlog['ready']) and imu_age < STALE_IMU_S
            fsr_valid = link and fsr_age < STALE_FSR_S
            if fsr_valid:
                fsr_flex, fsr_state = fsr_model.update(force, now, new_sample=(f_rx != last_f_rx))
            else:
                fsr_flex, _ = fsr_model.update(0.0, now)
                fsr_state = 'NO DATA'
            last_f_rx = f_rx
            v['angles_age'] = now - v['angles_t'] if v['angles'] is not None else 0.0
            v['cmd_age'] = now - v['cmd_t'] if v['cmd'] is not None else 0.0
            track_state, track_level = tracking_state(v, now)

            src = ui['source']
            uses_cam = src in ('BLEND', 'CAMERA')
            banners = []
            if not link:
                banners.append(('ARDUINO OFFLINE', 'bad'))
            if uses_cam and track_state != 'TRACKED':
                banners.append(('NO TRACKING DATA YET' if track_state == 'NO HAND YET'
                                else f'TRACKING {track_state} - SHOWING LAST VALID POSE', track_level))
            if not imu_ok:
                banners.append(('IMU WAITING' if not imlog['ready'] else 'IMU STALE - ORIENTATION FROZEN', 'warn'))
            if src in ('BLEND', 'FSR') and link and not fsr_valid:
                banners.append(('FSR NO DATA - NOT DRIVING TWIN', 'warn'))
            if src == 'SERVO' and servo_age > STALE_SERVO_S:
                banners.append(('SERVO TELEMETRY STALE', 'warn'))
            tgt = twin_target(src, v, pwm, servo_age, fsr_flex, fsr_valid)
            dim_target = 0.45 if (uses_cam and track_state != 'TRACKED' and track_state != 'NO HAND YET') else 0.0
            twin.update(tgt, imlog, dim_target, now)
            contact = fsr_model.flex / max(fsr_model.max_flex, 1e-6) if (fsr_valid and fsr_model.in_contact) else 0.0

            status = [('ARDUINO', 'ok' if link else 'bad', f'{args.baud}' if link else 'OFFLINE'),
                      ('IMU', 'ok' if imu_ok else 'warn', f'{imu_age * 1000:.0f}ms' if imu_ok else ('WAIT' if not imlog['ready'] else 'STALE')),
                      ('FSR', 'ok' if fsr_valid else 'warn', f'{fsr_age * 1000:.0f}ms' if fsr_valid else 'NO DATA'),
                      ('SERVO', 'ok' if servo_age < STALE_SERVO_S else 'warn', 'OK' if servo_age < STALE_SERVO_S else 'NO DATA'),
                      ('CAMERA', 'ok' if v['cam_ok'] else 'bad', f"{v['cam_fps']:.0f}fps" if v['cam_ok'] else 'FAIL'),
                      ('TRACK', track_level, track_state.split(' ')[0])]
            snap = dict(now=now, link=link, force=force, pwm=pwm, fsr_age=fsr_age, servo_age=servo_age, fsr_valid=fsr_valid,
                        fsr_state=fsr_state, fsr_flex=fsr_flex, imu=imlog, imu_age=imu_age, imu_ok=imu_ok, vis=v,
                        track_state=track_state, track_level=track_level, twin_target=tgt, banners=banners, status=status,
                        stats=st, ui_fps=ui_fps, render_ms=render_ms,
                        curl_pct=100.0 * float(np.mean(twin.flex)) / 180.0)

            t_draw = time.perf_counter()
            canvas = draw_ui(W, H, snap, lambda w, h: twin.render(w, h, ui['quality'], contact, imu_ok, now)[:2])
            ui['hits_prev'] = ui['hits']
            render_ms = 0.9 * render_ms + 0.1 * (time.perf_counter() - t_draw) * 1000.0
            cv2.imshow(WIN_MAIN, canvas)

            period = time.perf_counter() - last_loop
            last_loop = time.perf_counter()
            ui_fps = 0.9 * ui_fps + 0.1 * (1.0 / max(period, 1e-3))
            if ui_fps < 15.0 and ui['quality'] != 'REDUCED':      # reduce effects when the machine cannot keep up
                slow_since = slow_since or now
                if now - slow_since > 3.0:
                    ui['quality'], ui['auto_degraded'], slow_since = 'REDUCED', True, None
                    log_event('[PERF] UI below 15 FPS for 3 s - switched to REDUCED effects')
            else:
                slow_since = None

            key = cv2.waitKey(max(1, int(16 - (time.perf_counter() - t_loop) * 1000))) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key in (ord('1'), ord('2'), ord('3')):
                set_mode(MODES[key - ord('1')])
            elif key == 9:
                set_mode(MODES[(MODES.index(ui['mode']) + 1) % 3])
            elif key == ord('f'):
                ui['source'] = SOURCES[(SOURCES.index(ui['source']) + 1) % len(SOURCES)]
                log_event('[TWIN] source =', ui['source'])
            elif key == ord('v'):
                twin.next_view()
            elif key == ord('e'):
                twin.explode_on = not twin.explode_on
            elif key == ord('j'):
                twin.joints_on = not twin.joints_on
            elif key == ord('t'):
                twin.trails_on = not twin.trails_on
            elif key == ord('u'):
                names = list(QUALITY)
                ui['quality'] = names[(names.index(ui['quality']) + 1) % 3]
                ui['auto_degraded'] = False
            elif key == ord('w'):
                ui['window'] = WINDOWS[(WINDOWS.index(ui['window']) + 1) % len(WINDOWS)]
            elif key == ord('o'):
                twin.idle_rotate = not twin.idle_rotate
            elif key == ord('x'):
                set_fullscreen(not ui['fullscreen'])
            elif key == ord('h'):
                ui['help'] = not ui['help']
            elif key == ord('c'):
                recent = [x for x in fsr_hist.last(15) if math.isfinite(x)]
                if len(recent) < 5:
                    log_event('[FSR] tare rejected: not enough FSR samples')
                elif max(recent) - min(recent) < 0.15:
                    fsr_model.set_tare(float(np.mean(recent)))
                    log_event(f'[FSR] tare = {fsr_model.tare:.3f} N')
                else:
                    log_event('[FSR] tare rejected: force not steady')
            elif key == ord('g'):
                with data_lock:
                    imu_fusion.start_gyro_cal()
                log_event('[IMU] gyro calibration: hold still')
            elif key == ord('z'):
                with data_lock:
                    imu_fusion.zero_yaw()
    finally:
        running = False
        vthread.join(timeout=2.0)
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        if csv_file:
            csv_file.close()
        print("\nTRUE MAN'S HAND SYSTEM STOPPED.")


if __name__ == '__main__':
    main()

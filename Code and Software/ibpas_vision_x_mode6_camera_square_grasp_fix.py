#!/usr/bin/env python3
"""
IBPAS VISION X  (v5.0)  -  research dashboard for the Integrated Biomedical Prosthetic
Articulated System (vision-controlled robotic hand).

WHAT IS MEASURED vs ESTIMATED vs MODELLED  (kept separate everywhere in the UI)
  * VISION ESTIMATE   finger flexion computed from webcam landmarks. Affected by camera angle and
                      occlusion. It is NOT a joint measurement.
  * TX COMMAND        the ANGLES packet actually written to the Arduino (only when TX is enabled).
  * MODEL POSE        what the 3D model is drawn with (nominal joint split, uncalibrated).
  * PHYSICAL FEEDBACK values the firmware reports (FSR raw, IMU, SERVO). Units are exactly as sent.
                      No ADC-to-newton or PWM-to-angle conversion is treated as calibrated.

GEOMETRY IS NOMINAL PROCEDURAL GEOMETRY until calibrated against the physical assembly
(see HandParams). It is not a manufacturing-ready CAD/STEP model.

EXPECTED SERIAL FORMAT  (115200 baud default, one record per line, '\\n' or '\\r\\n')
  READY
  FSR:<float>                                         raw value, units as sent by firmware
  SERVO,<p0>,<p1>,<p2>,<p3>,<p4>                     servo feedback / output (PWM counts)
  IMU,<ms>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>,<pitch>,<roll>   accel, gyro, accel-derived pitch/roll
  IMU,READ_ERROR      (also IMU,ERROR)
  MODE,<text>
Written by this program (only when TX is enabled; HELLO is a one-off handshake on connect):
  HELLO
  ANGLES,<thumb>,<index>,<middle>,<ring>,<pinky>     integers 0..180

WINDOWS 10/11 SETUP (PowerShell; Python 3.9-3.12)
  py -3.10 -m venv .venv
  .venv\\Scripts\\Activate.ps1
  python -m pip install --upgrade pip
  pip install numpy==1.26.4 opencv-python==4.9.0.80 mediapipe==0.10.14 pyserial==3.5
  python ibpas_vision_x.py --selftest            (headless checks; should end with 12/12 passed)
  python ibpas_vision_x.py                       (GUI; camera starts, TX stays DISABLED)
  python ibpas_vision_x.py --port COM5 --cam 1   (pre-select/connect COM5, start on camera 1)
  If your current environment already runs the old controller (opencv-python + mediapipe + pyserial),
  no new packages are needed.

Research prototype. Not clinically validated, not safety-certified, not manufacturing-ready.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import sys
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields, replace
from datetime import datetime

import cv2
import numpy as np

try:
    import serial
    import serial.tools.list_ports
except ImportError:                                  # reported in the UI, not a crash
    serial = None

APP_NAME = 'IBPAS VISION X'
VERSION = '5.1'
FINGER_NAMES = ['THUMB', 'INDEX', 'MIDDLE', 'RING', 'PINKY']
FINGER_KEYS = ['thumb', 'index', 'middle', 'ring', 'pinky']
FINGER_JOINTS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]

# ---- carried over unchanged from the existing application ----
EMA_ALPHA = 0.35
FINGER_GAIN = [2.0] * 5
SERVO_MIN = np.array([110.0] * 5)          # nominal PWM range used for the feedback ghost only
SERVO_MAX = np.array([500.0] * 5)
GRAVITY = 9.80665
ACC_TAU_S, ACC_TRUST_FULL, ACC_TRUST_ZERO = 2.5, 0.08, 0.25
GYRO_DEADBAND, GYRO_CAL_SAMPLES, GYRO_CAL_MAX_STD = 0.3, 30, 3.0
# FSR rule thresholds are in the firmware's own raw units (the old code called them newtons;
# nothing here converts or validates that). Used only for the optional virtual-curl overlay.
FSR_CONTACT_RAW, FSR_RELEASE_RAW, FSR_FULL_RAW, FSR_OVERLOAD_RAW = 0.20, 0.12, 4.0, 4.5
FSR_MAX_FLEX, FSR_CURVE_GAMMA, FSR_RISE_DPS, FSR_FALL_DPS = 120.0, 0.8, 150.0, 300.0
FSR_FINGER_WEIGHT = np.array([0.80, 1.0, 1.0, 1.0, 0.90])

# ---- staleness thresholds (seconds) ----
STALE_CAMERA_S, STALE_SERIAL_S, STALE_IMU_S, STALE_FSR_S, STALE_SERVO_S = 1.0, 1.0, 1.0, 3.0, 3.0
TRACK_OK_S, TRACK_LOST_S = 0.25, 1.5
TX_RESUME_AFTER_TRACKED_S = 0.5
TX_MAX_HZ = 30.0
TX_CONFIRM_WINDOW_S = 3.0


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# ============================================================ event log
class EventLog:
    def __init__(self, maxlen=800, echo=True):
        self._d = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.echo = echo
        self.listeners = []          # callables(level, msg, t_wall) - used by the data service

    def add(self, level, msg):
        item = (time.monotonic(), time.time(), level, str(msg))
        with self._lock:
            self._d.append(item)
        if self.echo:
            print(f'[{level}] {msg}')
        for fn in self.listeners:
            try:
                fn(level, str(msg), item[1])
            except Exception:
                pass

    def info(self, msg):
        self.add('INFO', msg)

    def warn(self, msg):
        self.add('WARN', msg)

    def error(self, msg):
        self.add('ERROR', msg)

    def recent(self, n):
        with self._lock:
            return list(self._d)[-n:]

    def export_csv(self, path):
        with self._lock:
            rows = list(self._d)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['wall_time_iso', 'monotonic_s', 'level', 'message'])
            for tm, tw, lvl, msg in rows:
                w.writerow([datetime.fromtimestamp(tw).isoformat(timespec='milliseconds'), f'{tm:.4f}', lvl, msg])
        return len(rows)


# ============================================================ telemetry store
def _channel_table():
    ch = {}
    for k, n in zip(FINGER_KEYS, FINGER_NAMES):
        ch[f'target.{k}'] = (f'{n} vision target', 'deg', 'vision estimate (camera landmarks)')
        ch[f'cmd.{k}'] = (f'{n} TX command', 'deg', 'transmitted ANGLES command')
    ch['fsr.raw'] = ('FSR', 'raw', 'serial FSR (firmware units, uncalibrated)')
    for a in 'xyz':
        ch[f'imu.a{a}'] = (f'Accel {a.upper()}', 'as reported', 'serial IMU (unit assumed m/s2, unverified)')
        ch[f'imu.g{a}'] = (f'Gyro {a.upper()}', 'as reported', 'serial IMU (unit assumed deg/s, unverified)')
    for k in ('roll', 'pitch', 'yaw'):
        ch[f'imu.{k}'] = (f'Fused {k}', 'deg', 'derived: complementary filter (yaw drifts)')
    for i, n in enumerate(FINGER_NAMES):
        ch[f'servo.{i}'] = (f'{n} servo feedback', 'PWM counts', 'serial SERVO line')
    ch['age.camera'] = ('Camera data age', 's', 'derived')
    ch['age.serial'] = ('Serial data age', 's', 'derived')
    return ch


CHANNELS = _channel_table()


class TelemetryStore:
    """Bounded, timestamped, thread-safe history for every channel (value, unit, source label)."""

    def __init__(self, maxlen=30000):
        self.maxlen = maxlen
        self._lock = threading.Lock()
        self._t = {k: deque(maxlen=maxlen) for k in CHANNELS}
        self._w = {k: deque(maxlen=maxlen) for k in CHANNELS}
        self._v = {k: deque(maxlen=maxlen) for k in CHANNELS}
        self.listeners = []          # callables(key, value, t_mono, t_wall) - used by the data service

    def add(self, key, value, t_mono=None):
        if key not in CHANNELS:
            raise KeyError(f'unknown telemetry channel {key!r}')
        if not math.isfinite(value):
            return
        t_mono = time.monotonic() if t_mono is None else t_mono
        with self._lock:
            self._t[key].append(t_mono)
            self._w[key].append(time.time())
            self._v[key].append(float(value))
        for fn in self.listeners:
            try:
                fn(key, float(value), t_mono, time.time())
            except Exception:
                pass

    def arrays(self, key, now, window):
        with self._lock:
            t = np.fromiter(self._t[key], dtype=float, count=len(self._t[key]))
            v = np.fromiter(self._v[key], dtype=float, count=len(self._v[key]))
        keep = t >= now - window - 1.0
        return t[keep], v[keep]

    def latest(self, key):
        with self._lock:
            if not self._t[key]:
                return None
            return self._t[key][-1], self._v[key][-1]

    def count(self, key):
        with self._lock:
            return len(self._t[key])

    def clear(self):
        with self._lock:
            for k in CHANNELS:
                self._t[k].clear(); self._w[k].clear(); self._v[k].clear()

    def export_csv(self, path):
        """Long format, time-ordered: one row per received sample with unit and source label."""
        with self._lock:
            streams = [[(self._t[k][i], self._w[k][i], k, self._v[k][i]) for i in range(len(self._t[k]))] for k in CHANNELS]
        n = 0
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['wall_time_iso', 'monotonic_s', 'channel', 'value', 'unit', 'source'])
            for tm, tw, k, v in heapq.merge(*streams):
                w.writerow([datetime.fromtimestamp(tw).isoformat(timespec='milliseconds'), f'{tm:.4f}', k, repr(v),
                            CHANNELS[k][1], CHANNELS[k][2]])
                n += 1
        return n


# ============================================================ serial parsing
@dataclass
class Frame:
    kind: str                       # READY FSR SERVO IMU IMU_ERR MODE MALFORMED UNKNOWN
    values: dict = field(default_factory=dict)
    text: str = ''
    raw: str = ''


def parse_line(line):
    s = line.strip()
    if not s:
        return None
    try:
        if s == 'READY':
            return Frame('READY', {}, 'Arduino READY', s)
        if s.startswith('FSR:'):
            v = float(s.split(':', 1)[1])
            if not math.isfinite(v):
                raise ValueError('non-finite')
            return Frame('FSR', {'raw': v}, f'FSR raw = {v:g}', s)
        if s.startswith('SERVO,'):
            vals = [float(x) for x in s.split(',')[1:]]
            if len(vals) != 5 or not all(math.isfinite(x) for x in vals):
                raise ValueError('need 5 finite values')
            return Frame('SERVO', {'pwm': [int(x) for x in vals]}, 'SERVO ' + ' '.join(str(int(x)) for x in vals), s)
        if s.startswith('IMU,READ_ERROR') or s.startswith('IMU,ERROR'):
            return Frame('IMU_ERR', {}, 'IMU read error reported by firmware', s)
        if s.startswith('IMU,'):
            p = s.split(',')
            if len(p) != 10:
                raise ValueError(f'IMU needs 10 fields, got {len(p)}')
            ts = int(float(p[1]))
            nums = [float(x) for x in p[2:10]]
            if not all(math.isfinite(x) for x in nums):
                raise ValueError('non-finite')
            ax, ay, az, gx, gy, gz, pitch, roll = nums
            return Frame('IMU', dict(ts=ts, acc=(ax, ay, az), gyro=(gx, gy, gz), pitch=pitch, roll=roll),
                         f'IMU t={ts}ms a=({ax:+.2f},{ay:+.2f},{az:+.2f}) g=({gx:+.1f},{gy:+.1f},{gz:+.1f})', s)
        if s.startswith('MODE,'):
            return Frame('MODE', {'text': s[5:]}, 'MODE ' + s[5:], s)
    except (ValueError, IndexError) as e:
        return Frame('MALFORMED', {}, f'malformed: {e}', s)
    return Frame('UNKNOWN', {}, 'unrecognised line', s)


class LineBuffer:
    """Newline-buffered reader: handles partial chunks, CRLF, and bounds memory."""

    def __init__(self, max_len=4096):
        self.buf = b''
        self.max_len = max_len
        self.overflows = 0

    def feed(self, data):
        self.buf += data
        out = []
        while b'\n' in self.buf:
            line, self.buf = self.buf.split(b'\n', 1)
            out.append(line.decode('utf-8', errors='replace').rstrip('\r'))
        if len(self.buf) > self.max_len:                 # runaway line without newline
            self.buf = b''
            self.overflows += 1
        return out


# ============================================================ IMU fusion + FSR rule (carried over)
class ImuFusion:
    """Complementary filter. Gyro for motion, accelerometer (gravity) corrects roll/pitch drift.
    Yaw is gyro-only and drifts. Output is an ESTIMATE."""

    def __init__(self):
        self.s = {'timestamp_ms': None, 'ax': 0.0, 'ay': 0.0, 'az': GRAVITY, 'gx': 0.0, 'gy': 0.0, 'gz': 0.0,
                  'pitch_acc': 0.0, 'roll_acc': 0.0, 'pitch': 0.0, 'roll': 0.0, 'yaw': 0.0,
                  'acc_trust': 0.0, 'ready': False, 'last_rx': 0.0, 'read_errors': 0, 'cal_msg': 'GYRO BIAS: NONE'}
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
        dt = None
        if self._last_ts is not None and 0 < ts_ms - self._last_ts <= 250:
            dt = (ts_ms - self._last_ts) / 1000.0
        elif s['last_rx']:
            dt = now - s['last_rx']
        dt = float(np.clip(dt if dt is not None else 0.1, 0.0, 0.25))
        self._last_ts = ts_ms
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
            yaw = wrap180(s['yaw'] + g[2] * dt)
        s.update({'timestamp_ms': ts_ms, 'ax': acc[0], 'ay': acc[1], 'az': acc[2],
                  'gx': float(g[0]), 'gy': float(g[1]), 'gz': float(g[2]), 'pitch_acc': pitch_acc, 'roll_acc': roll_acc,
                  'pitch': pitch, 'roll': roll, 'yaw': yaw, 'acc_trust': trust, 'ready': True, 'last_rx': now})


class FsrFingerModel:
    """Optional virtual-curl overlay driven by raw FSR value. Spike filter works per received sample."""

    def __init__(self, contact, full, max_flex):
        self.contact = contact
        self.release = min(FSR_RELEASE_RAW, contact * 0.6)
        self.full = max(full, contact + 0.1)
        self.max_flex = max_flex
        self.tare = 0.0
        self.in_contact = False
        self.flex = 0.0
        self.state = 'IDLE'
        self._hist = deque(maxlen=3)
        self._t = None

    def set_tare(self, value):
        self.tare = float(value)

    def update(self, raw, now, new_sample=True):
        if not math.isfinite(raw):
            raw = 0.0
        if new_sample:
            self._hist.append(raw)
        f = max(0.0, float(np.median(self._hist)) - self.tare) if self._hist else 0.0
        if self.in_contact:
            if f < self.release:
                self.in_contact = False
        elif f > self.contact:
            self.in_contact = True
        target = 0.0
        if self.in_contact:
            u = float(np.clip((f - self.contact) / (self.full - self.contact), 0.0, 1.0))
            target = self.max_flex * (u ** FSR_CURVE_GAMMA)
        dt = 0.0 if self._t is None else float(np.clip(now - self._t, 0.0, 0.2))
        self._t = now
        step = float(np.clip(target - self.flex, -FSR_FALL_DPS * dt, FSR_RISE_DPS * dt))
        self.flex = float(np.clip(self.flex + step, 0.0, self.max_flex))
        self.state = ('OVERLOAD' if f >= FSR_OVERLOAD_RAW else 'SATURATED' if f >= self.full
                      else 'GRIP' if self.in_contact else 'IDLE')
        return self.flex, self.state


# ============================================================ device state (serial side)
class DeviceState:
    """Everything the firmware has told us, with receive times. Nothing is invented: unset = None."""

    def __init__(self, store, events):
        self.lock = threading.Lock()
        self.store, self.events = store, events
        self.imu = ImuFusion()
        self.frames = deque(maxlen=80)
        self.reset()

    def reset(self):
        with self.lock:
            self.fsr_raw = None
            self.servo = None
            self.rx = {'FSR': 0.0, 'SERVO': 0.0, 'IMU': 0.0, 'ANY': 0.0}
            self.counts = dict(lines=0, FSR=0, SERVO=0, IMU=0, IMU_ERR=0, MALFORMED=0, UNKNOWN=0, READY=0, MODE=0, overflow=0)
            self.fsr_seq = 0
            self.frames.clear()

    def apply(self, fr, now):
        with self.lock:
            c = self.counts
            c['lines'] += 1
            c[fr.kind] = c.get(fr.kind, 0) + 1
            self.rx['ANY'] = now
            self.frames.append((now, fr.kind, fr.text))
            if fr.kind == 'FSR':
                self.fsr_raw = fr.values['raw']
                self.fsr_seq += 1
                self.rx['FSR'] = now
                self.store.add('fsr.raw', self.fsr_raw, now)
            elif fr.kind == 'SERVO':
                self.servo = fr.values['pwm']
                self.rx['SERVO'] = now
                for i, p in enumerate(self.servo):
                    self.store.add(f'servo.{i}', p, now)
            elif fr.kind == 'IMU':
                v = fr.values
                self.imu.update(v['ts'], v['acc'], v['gyro'], v['pitch'], v['roll'], now)
                self.rx['IMU'] = now
                for k, val in zip(('ax', 'ay', 'az'), v['acc']):
                    self.store.add(f'imu.{k}', val, now)
                for k, val in zip(('gx', 'gy', 'gz'), v['gyro']):
                    self.store.add(f'imu.{k}', val, now)
                s = self.imu.s
                for k in ('roll', 'pitch', 'yaw'):
                    self.store.add(f'imu.{k}', s[k], now)
            elif fr.kind in ('IMU_ERR', 'MALFORMED'):
                self.imu.note_error()
        if fr.kind in ('MALFORMED',):
            self.events.warn(f'serial: {fr.text}: {fr.raw[:60]!r}')

    def snapshot(self):
        with self.lock:
            return dict(fsr_raw=self.fsr_raw, servo=list(self.servo) if self.servo else None, imu=self.imu.snapshot(),
                        rx=dict(self.rx), counts=dict(self.counts), fsr_seq=self.fsr_seq, frames=list(self.frames)[-12:])


# ============================================================ serial link (own thread)
def list_serial_ports():
    if serial is None:
        return []
    out = []
    for p in serial.tools.list_ports.comports():
        desc = f'{p.description or ""} {p.manufacturer or ""}'.strip()
        like = any(s in desc.lower() for s in ('arduino', 'wch', 'ch340', 'usb serial', 'usb-serial', 'cp210', 'ftdi'))
        out.append(dict(device=p.device, desc=desc, arduino_like=like))
    out.sort(key=lambda d: (not d['arduino_like'], d['device']))
    return out


def friendly_serial_error(e, port):
    t = f'{type(e).__name__}: {e}'
    low = t.lower()
    if 'permission' in low or 'access is denied' in low or 'busy' in low:
        return f'{port} is busy or access was denied. Close Arduino IDE Serial Monitor / other programs using it, then reconnect.'
    if 'could not open' in low or 'filenotfound' in low or 'no such file' in low or 'cannot find' in low:
        return f'{port} not found. Check the USB cable, press REFRESH and choose the port again.'
    if 'device' in low and ('disconnect' in low or 'not recognize' in low or 'removed' in low):
        return f'{port} was disconnected.'
    return f'{port}: {t}'


class SerialLink:
    BAUDS = [9600, 19200, 38400, 57600, 115200]

    def __init__(self, device, events, port_factory=None, settle_s=2.0):
        self.dev, self.events = device, events
        self.factory = port_factory or self._default_factory
        self.settle_s = settle_s
        self.state, self.error, self.port_name, self.baud = 'DISCONNECTED', '', '', 115200
        self.tx_count = 0
        self._thread = None
        self._stop = threading.Event()
        self._port = None
        self._wlock = threading.Lock()
        self.send_hello = True

    @staticmethod
    def _default_factory(port, baud):
        if serial is None:
            raise RuntimeError('pyserial is not installed (pip install pyserial)')
        return serial.Serial(port=port, baudrate=baud, timeout=0.05, write_timeout=0.2)

    @property
    def connected(self):
        return self.state == 'CONNECTED'

    def connect(self, port, baud):
        if self._thread and self._thread.is_alive():
            return False
        if not port:
            self.error = 'No serial port selected. Press REFRESH and choose a port.'
            self.events.warn(self.error)
            return False
        self.port_name, self.baud, self.error, self.state = port, baud, '', 'CONNECTING'
        self.dev.reset()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(port, baud), name='serial-link', daemon=True)
        self._thread.start()
        return True

    def disconnect(self):
        self._stop.set()
        th = self._thread
        if th and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=3.0)
        if self.state != 'ERROR':
            self.state = 'DISCONNECTED'
        self.events.info(f'serial disconnected ({self.port_name})')

    def send_line(self, text):
        if not self.connected or self._port is None:
            return False
        try:
            with self._wlock:
                self._port.write((text + '\n').encode('utf-8'))
            self.tx_count += 1
            return True
        except Exception as e:
            self._fail(friendly_serial_error(e, self.port_name))
            return False

    def _fail(self, msg):
        self.error, self.state = msg, 'ERROR'
        self.events.error(msg)

    def _run(self, port_name, baud):
        port = None
        try:
            try:
                port = self.factory(port_name, baud)
            except Exception as e:
                self._fail(friendly_serial_error(e, port_name))
                return
            self._port = port
            self.events.info(f'serial opened {port_name} @ {baud}; waiting {self.settle_s:.1f}s for Arduino reset')
            if self._stop.wait(self.settle_s):
                return
            self.state = 'CONNECTED'
            self.events.info('serial connected')
            if self.send_hello:
                self.send_line('HELLO')
            lb = LineBuffer()
            while not self._stop.is_set():
                try:
                    n = int(getattr(port, 'in_waiting', 0) or 0)
                    data = port.read(max(1, min(n, 1024)))
                except Exception as e:
                    self._fail(friendly_serial_error(e, port_name))
                    return
                if not data:
                    continue
                for line in lb.feed(data):
                    fr = parse_line(line)
                    if fr is not None:
                        self.dev.apply(fr, time.monotonic())
                if lb.overflows:
                    with self.dev.lock:
                        self.dev.counts['overflow'] = lb.overflows
        finally:
            self._port = None
            if port is not None:
                try:
                    port.close()
                except Exception:
                    pass
            if self.state not in ('ERROR',):
                self.state = 'DISCONNECTED'


# ============================================================ command gate (TX disabled by default)
class CommandGate:
    """Finger commands are written to the Arduino only when TX is explicitly enabled (two clicks),
    the hand is currently tracked, and tracking has been continuous for TX_RESUME_AFTER_TRACKED_S.
    Tracking loss suspends transmission immediately."""

    def __init__(self, link, store, events):
        self.link, self.store, self.events = link, store, events
        self.enabled = False
        self.pending_until = 0.0
        self.suspended = False
        self.last_cmd, self.last_cmd_t = None, 0.0
        self._tracked_since = None
        self._last_send = 0.0
        self.sender = self.link.send_line     # replaceable: the platform routes every write through its command broker

    def status(self, now):
        if not self.enabled:
            return 'CONFIRM' if now < self.pending_until else 'DISABLED'
        return 'SUSPENDED' if self.suspended else 'ENABLED'

    def request_toggle(self, now):
        if self.enabled:
            self.enabled = False
            self.events.info('TX disabled by user')
        elif now < self.pending_until:
            self.enabled, self.pending_until, self.suspended = True, 0.0, True
            self._tracked_since = None
            self.events.warn('TX ENABLED by user (sends only while hand is tracked)')
        else:
            self.pending_until = now + TX_CONFIRM_WINDOW_S
            self.events.info('TX arm requested - press again within 3 s to confirm')

    def disable(self, reason=''):
        if self.enabled:
            self.events.warn(f'TX disabled: {reason}')
        self.enabled = False

    def update(self, tracked, angles, now):
        """Called after every camera frame. Returns True if a command was written."""
        if not self.enabled:
            return False
        if not tracked or angles is None:
            if not self.suspended:
                self.events.warn('TX suspended: tracking lost')
            self.suspended, self._tracked_since = True, None
            return False
        if self._tracked_since is None:
            self._tracked_since = now
        if self.suspended:
            if now - self._tracked_since < TX_RESUME_AFTER_TRACKED_S:
                return False
            self.suspended = False
            self.events.info('TX resumed: tracking stable')
        if not self.link.connected or now - self._last_send < 1.0 / TX_MAX_HZ:
            return False
        cmd = [int(np.clip(a, 0, 180)) for a in angles]
        if self.sender('ANGLES,' + ','.join(str(c) for c in cmd)):
            self._last_send, self.last_cmd, self.last_cmd_t = now, cmd, now
            for k, c in zip(FINGER_KEYS, cmd):
                self.store.add(f'cmd.{k}', c, now)
            return True
        return False


# ============================================================ vision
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
    out = []
    for finger in FINGER_JOINTS:
        mcp, pip, dip, tip = [landmarks[j] for j in finger]
        out.append(float(np.clip(180.0 - (calculate_joint_angle(mcp, pip, dip) + calculate_joint_angle(pip, dip, tip)) / 2.0, 0, 180)))
    return out


class MediaPipeBackend:
    """Wraps MediaPipe Hands (imported lazily so self-tests and serial-only use do not need it)."""

    def __init__(self):
        try:
            import mediapipe as mp
            self._hands_mod = mp.solutions.hands
            self._draw = mp.solutions.drawing_utils
        except ImportError:
            raise RuntimeError('mediapipe is not installed (pip install mediapipe==0.10.14)')
        except AttributeError:
            raise RuntimeError("this mediapipe build has no 'solutions' API (use: pip install mediapipe==0.10.14)")
        self.hands = self._hands_mod.Hands(static_image_mode=False, max_num_hands=1, model_complexity=1,
                                           min_detection_confidence=0.65, min_tracking_confidence=0.65)

    def process(self, rgb):
        r = self.hands.process(rgb)
        if r.multi_hand_landmarks and r.multi_handedness:
            h = r.multi_handedness[0].classification[0]
            return r.multi_hand_landmarks[0], h.label.upper(), h.score * 100.0
        return None, 'NONE', 0.0

    def draw(self, frame, landmarks):
        self._draw.draw_landmarks(frame, landmarks, self._hands_mod.HAND_CONNECTIONS)

    def close(self):
        self.hands.close()


def default_capture_factory(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(index)
    if not cap.isOpened() and sys.platform == 'win32':
        cap.release()
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def scan_cameras(max_index=5, factory=default_capture_factory):
    found = []
    for i in range(max_index + 1):
        cap = factory(i)
        try:
            if cap.isOpened():
                ok, fr = cap.read()
                found.append((i, fr.shape[1], fr.shape[0]) if ok else (i, 0, 0))
        finally:
            cap.release()
    return found


class CameraWorker:
    """Camera acquisition + landmark processing on its own thread. Publishes the latest frame."""

    def __init__(self, events, store, on_frame=None, capture_factory=None, backend_factory=None):
        self.events, self.store, self.on_frame = events, store, on_frame
        self.capture_factory = capture_factory or default_capture_factory
        self.backend_factory = backend_factory or MediaPipeBackend
        self.index, self.status, self.error = 0, 'STOPPED', ''
        self._lock = threading.Lock()
        self._out = dict(frame=None, tracked=False, angles=None, angles_t=0.0, conf=0.0, label='NONE', fps=0.0,
                         size=(0, 0), proc_ms=0.0, frame_t=0.0, backend_ok=True)
        self._thread, self._stop = None, threading.Event()
        self._cap = None
        self._cap_lock = threading.Lock()
        self._prev = np.zeros(5, dtype=np.float32)

    def snapshot(self):
        with self._lock:
            return dict(self._out)

    def start(self, index=None):
        if self._thread and self._thread.is_alive():
            return False
        if index is not None:
            self.index = index
        self._stop.clear()
        self.status, self.error = 'OPENING', ''
        self._thread = threading.Thread(target=self._run, name='camera-worker', daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        # Explicitly release the capture so a blocked read cannot keep the
        # dashboard camera open while Mode 6 starts its separate scanner.
        with self._cap_lock:
            cap = self._cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        th = self._thread
        if th and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)
        stopped = not (th and th.is_alive())
        if stopped and self.status != 'FAILED':
            self.status = 'STOPPED'
        return stopped

    def restart(self, index):
        self.stop()
        with self._lock:
            self._out.update(frame=None, tracked=False, fps=0.0, size=(0, 0))
        return self.start(index)

    def _smooth(self, angles):
        a = np.asarray(angles, dtype=np.float32)
        self._prev = EMA_ALPHA * a + (1.0 - EMA_ALPHA) * self._prev
        return [float(np.clip(v * FINGER_GAIN[i], 0, 180)) for i, v in enumerate(np.clip(self._prev, 0, 180))]

    def _run(self):
        cap, backend = None, None
        try:
            cap = self.capture_factory(self.index)
            with self._cap_lock:
                self._cap = cap
            if cap is None or not cap.isOpened():
                self.status = 'FAILED'
                self.error = (f'Camera {self.index} could not be opened. It may be in use by another app, blocked in Windows '
                              f'Privacy > Camera, or the index is wrong (try SCAN / the arrow buttons).')
                self.events.error(self.error)
                return
            try:
                backend = self.backend_factory()
            except Exception as e:
                backend = None
                self.events.error(f'hand tracking unavailable: {e} (preview only)')
                with self._lock:
                    self._out['backend_ok'] = False
            self.status = 'RUNNING'
            self.events.info(f'camera {self.index} opened')
            fps, prev_t, fail_since = 0.0, time.perf_counter(), None
            while not self._stop.is_set():
                ok, frame = cap.read()
                now = time.monotonic()
                if not ok or frame is None:
                    fail_since = fail_since or now
                    if now - fail_since > 1.0 and self.status != 'NO FRAMES':
                        self.status = 'NO FRAMES'
                        self.events.error(f'camera {self.index}: no frames for >1 s')
                    time.sleep(0.01)
                    continue
                if self.status == 'NO FRAMES':
                    self.events.info('camera recovered')
                self.status, fail_since = 'RUNNING', None
                t0 = time.perf_counter()
                frame = cv2.flip(frame, 1)
                size = (frame.shape[1], frame.shape[0])
                tracked, angles, conf, label = False, None, 0.0, 'NONE'
                if backend is not None:
                    lm, label, conf = backend.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if lm is not None:
                        backend.draw(frame, lm)
                        angles = self._smooth(calculate_finger_angles(lm.landmark))
                        tracked = True
                        for k, a in zip(FINGER_KEYS, angles):
                            self.store.add(f'target.{k}', a, now)
                t1 = time.perf_counter()
                fps = 0.9 * fps + 0.1 * (1.0 / max(t1 - prev_t, 1e-3))
                prev_t = t1
                with self._lock:
                    o = self._out
                    o.update(frame=frame, tracked=tracked, fps=fps, size=size, proc_ms=(t1 - t0) * 1000.0, frame_t=now,
                             label=label if tracked else o['label'], conf=conf if tracked else o['conf'])
                    if tracked:
                        o.update(angles=angles, angles_t=now)
                if self.on_frame:
                    try:
                        self.on_frame(tracked, angles, now)
                    except Exception as e:
                        self.events.error(f'frame callback: {e}')
        except Exception as e:
            self.status, self.error = 'FAILED', f'camera thread error: {type(e).__name__}: {e}'
            self.events.error(self.error)
        finally:
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._cap_lock:
                self._cap = None
            if self.status != 'FAILED':
                self.status = 'STOPPED'

# ============================================================
# THEME (graphite / titanium / cyan; amber = contact, red = fault)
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


# ============================================================ DRAWING HELPERS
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




# ============================================================ HAND PARAMETERS (all mm, NOMINAL)
@dataclass
class HandParams:
    """Single source of truth for geometry. Values are NOMINAL procedural dimensions and have NOT
    been calibrated against the physical assembly. Override with --hand-params file.json."""
    calibration_status: str = 'NOMINAL - not calibrated against the physical assembly'
    # palm frame
    palm_width: float = 78.0
    palm_length: float = 88.0            # wrist plane -> knuckle line
    palm_thickness: float = 26.0
    knuckle_bar_radius: float = 5.5
    # fingers index..pinky: lateral position on the knuckle line, knuckle height offset
    finger_x: tuple = (-27.0, -9.0, 9.0, 26.0)
    finger_y_offset: tuple = (-2.0, 2.0, 0.0, -8.0)
    finger_lengths: tuple = ((44.0, 26.0, 20.0), (48.0, 29.0, 21.0), (44.0, 27.0, 20.0), (36.0, 22.0, 18.0))
    finger_half_width: tuple = (8.0, 8.5, 8.0, 7.0)
    finger_half_thickness: float = 7.0
    joint_gap: float = 1.5
    pin_radius: float = 2.6
    # kinematic model (NOMINAL): one camera flexion value f (0..180) is distributed over the joints
    finger_mcp_share: float = 0.40                # q_MCP = share * f
    finger_pip_share: float = 0.36                # q_PIP = share * f
    dip_pip_ratio: float = 2.0 / 3.0              # q_DIP = ratio * q_PIP (tendon coupling)
    finger_abduction_deg: tuple = (-4.0, 0.0, 3.0, 7.0)   # fixed MCP ab/ad (not estimated by vision)
    # thumb (3 links; CMC with opposition)
    thumb_base: tuple = (-31.0, 24.0, -2.0)
    thumb_splay_deg: float = 32.0
    thumb_opposition_deg: float = 38.0
    thumb_lengths: tuple = (34.0, 30.0, 25.0)
    thumb_half_width: float = 9.5
    thumb_shares: tuple = (0.25, 0.40, 0.35)      # CMC flex, MCP, IP shares of f
    # wrist coupling + forearm + actuators
    wrist_radius: float = 31.0
    wrist_length: float = 18.0
    wrist_bolt_count: int = 6
    wrist_bolt_radius: float = 2.3
    forearm_length: float = 150.0
    forearm_rx: float = 37.0
    forearm_rz: float = 31.0
    servo_size: tuple = (12.0, 23.0, 24.0)        # x, length(y), z of each actuator housing
    horn_radius: float = 5.0

    @classmethod
    def from_json(cls, path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        known = {f_.name for f_ in fields(cls)}
        bad = sorted(set(data) - known)
        if bad:
            raise ValueError(f'unknown hand parameter(s): {bad}')
        for k, v in list(data.items()):
            if isinstance(getattr(cls(), k), tuple):
                data[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        return replace(cls(), **data)


# ============================================================ mesh + transforms
def rot_x(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def rot_y(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def rot_z(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def trans(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


class Mesh:
    """Convex solid: vertices + polygon faces (padded to equal width), outward unit normals."""

    def __init__(self, verts, faces):
        v = np.asarray(verts, dtype=float)
        k = max(len(f) for f in faces)
        self.f = np.array([list(f) + [f[-1]] * (k - len(f)) for f in faces], dtype=int)
        n = np.cross(v[self.f[:, 1]] - v[self.f[:, 0]], v[self.f[:, 2]] - v[self.f[:, 0]])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.where(ln < 1e-12, 1.0, ln)
        c = v[self.f].mean(axis=1)
        inward = np.einsum('ij,ij->i', n, c - v.mean(axis=0)) < 0
        n[inward] *= -1.0
        self.v, self.n, self.c = v, n, c
        self.vh = np.hstack([v, np.ones((len(v), 1))])
        self.ch = np.hstack([c, np.ones((len(c), 1))])


def make_box(sx, sy, sz, c=(0, 0, 0)):
    x, y, z = sx / 2, sy / 2, sz / 2
    v = np.array([(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]) + np.asarray(c)
    return Mesh(v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)])


def make_prism(length, rx0, rz0, rx1, rz1, sides=8, y0=0.0):
    """Elliptical frustum along +Y (cylinder when radii match; hex bolt with sides=6)."""
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring0 = np.stack([rx0 * np.cos(ang), np.full(sides, y0), rz0 * np.sin(ang)], axis=1)
    ring1 = np.stack([rx1 * np.cos(ang), np.full(sides, y0 + length), rz1 * np.sin(ang)], axis=1)
    faces = [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i) for i in range(sides)]
    faces += [tuple(range(sides - 1, -1, -1)), tuple(range(sides, 2 * sides))]
    return Mesh(np.vstack([ring0, ring1]), faces)


@dataclass
class Part:
    name: str
    group: str
    mesh: Mesh
    frame: str
    offset: np.ndarray
    color: tuple
    metal: bool = True
    edges: bool = True
    wire: bool = False
    ghost: bool = False        # included in the servo-feedback ghost overlay


@dataclass
class Assembly:
    parts: list = field(default_factory=list)
    tendons: list = field(default_factory=list)     # [(name, [(frame, (x,y,z)), ...])]
    axes: list = field(default_factory=list)        # [(frame, center, direction, half_length)]
    labels: list = field(default_factory=list)      # [(text, group, frame, point)]


GROUPS = [('PHALANGES', 'phalanges'), ('THUMB', 'thumb'), ('PALM', 'palm'), ('WRIST', 'wrist'), ('FOREARM', 'forearm'),
          ('ACTUATORS', 'actuators'), ('TENDONS', 'tendons'), ('PINS', 'pins'), ('FASTENERS', 'fasteners'),
          ('JOINT AXES', 'axes')]
COL = dict(alu=(200, 192, 184), ti=(176, 166, 156), steel=(132, 136, 146), brass=(70, 150, 205), black=(44, 44, 50),
           servo=(110, 72, 52), horn=(225, 225, 228), pad=(60, 62, 66), shell=(150, 154, 164), tendon=(60, 70, 235),
           axis=(90, 210, 90))


def build_assembly(P: HandParams) -> Assembly:
    A = Assembly()
    add = lambda *a, **k: A.parts.append(Part(*a, **k))
    w, l, t = P.palm_width, P.palm_length, P.palm_thickness
    wl, wr = P.wrist_length, P.wrist_radius
    # ---- palm frame
    add('palm dorsal plate', 'palm', make_box(w, l, 6), 'palm', trans(0, l / 2, t / 2 - 3), COL['ti'])
    add('palm base plate', 'palm', make_box(w * 0.94, l * 0.92, 8), 'palm', trans(0, l * 0.46, -t / 2 + 4), COL['alu'])
    for sx in (-1, 1):
        add(f'palm rail {"L" if sx < 0 else "R"}', 'palm', make_box(6, l * 0.92, t - 8), 'palm', trans(sx * (w / 2 - 3), l * 0.46, 0), COL['ti'])
    add('knuckle bar', 'palm', make_prism(w + 8, P.knuckle_bar_radius, P.knuckle_bar_radius, P.knuckle_bar_radius,
                                           P.knuckle_bar_radius, 12), 'palm', trans(-(w + 8) / 2, l, 0) @ rot_z(-90), COL['steel'])
    for sx in (-1, 1):
        for fy in (0.25, 0.75):
            add('palm screw', 'fasteners', make_prism(2.5, 2.4, 2.4, 2.4, 2.4, 6), 'palm',
                trans(sx * (w / 2 - 12), l * fy, t / 2) @ rot_x(90), COL['black'], edges=False)
    # ---- wrist coupling (flange + ring + bolts) and forearm shell
    add('wrist ring', 'wrist', make_prism(wl, wr, wr * 0.85, wr, wr * 0.85, 16), 'forearm', trans(0, -wl, 0), COL['steel'])
    add('wrist flange', 'wrist', make_prism(3.0, wr + 5, (wr + 5) * 0.85, wr + 5, (wr + 5) * 0.85, 16), 'forearm', trans(0, -wl - 3, 0), COL['alu'])
    for i in range(P.wrist_bolt_count):
        a = 2 * math.pi * i / P.wrist_bolt_count
        add('wrist bolt', 'fasteners', make_prism(3.2, P.wrist_bolt_radius, P.wrist_bolt_radius, P.wrist_bolt_radius,
                                                   P.wrist_bolt_radius, 6), 'forearm',
            trans((wr + 2.6) * math.cos(a), -wl - 0.2, (wr + 2.6) * 0.85 * math.sin(a)), COL['black'], edges=False)
    fl = P.forearm_length
    add('forearm shell', 'forearm', make_prism(fl, P.forearm_rx, P.forearm_rz, P.forearm_rx * 0.9, P.forearm_rz * 0.9, 14),
        'forearm', trans(0, -wl - 3 - fl, 0), COL['shell'], wire=True)
    # ---- actuator housings (one per finger) + horns
    sx_, sy_, sz_ = P.servo_size
    horn_pts = []
    for i in range(5):
        x = -24.0 + 12.0 * i
        z = 9.0 if i % 2 == 0 else -9.0
        yc = -wl - 3 - 42.0 - (10.0 if i % 2 else 0.0)
        add(f'actuator {FINGER_NAMES[i].lower()}', 'actuators', make_box(sx_, sy_, sz_), 'forearm', trans(x, yc, z), COL['servo'], metal=False)
        add(f'horn {FINGER_NAMES[i].lower()}', 'actuators', make_prism(3.0, P.horn_radius, P.horn_radius, P.horn_radius,
                                                                       P.horn_radius, 10), 'forearm',
            trans(x, yc + sy_ / 2 - 5.5, z + sz_ / 2) @ rot_x(90), COL['horn'], edges=False)
        horn_pts.append(('forearm', (x, yc + sy_ / 2 - 5.5, z + sz_ / 2 + 3.0)))
        A.labels.append((f'ACT {FINGER_NAMES[i][:3]}', 'actuators', 'forearm', (x, yc, z + sz_ / 2)))
    hw_default = 8.0
    ht = P.finger_half_thickness
    g = P.joint_gap

    def pin(frame, hw):
        add('joint pin', 'pins', make_prism(2 * hw + 3, P.pin_radius, P.pin_radius, P.pin_radius, P.pin_radius, 8), frame,
            trans(-(hw + 1.5), 0, 0) @ rot_z(-90), COL['brass'], edges=False)

    def screw(frame, y, z):
        add('screw', 'fasteners', make_prism(1.8, 1.9, 1.9, 1.9, 1.9, 6), frame, trans(0, y, z) @ rot_x(90), COL['black'], edges=False)

    # ---- fingers index..pinky
    for f in range(1, 5):
        k, nm = FINGER_KEYS[f], FINGER_NAMES[f]
        Lp, Lm, Ld = P.finger_lengths[f - 1]
        hw = P.finger_half_width[f - 1]
        x_f, y_f = P.finger_x[f - 1], l + P.finger_y_offset[f - 1]
        add(f'{k} proximal', 'phalanges', make_prism(Lp - 2 * g, hw, ht, hw * 0.95, ht * 0.95, 8, y0=g), f'{k}_p', np.eye(4), COL['alu'], ghost=True)
        add(f'{k} middle', 'phalanges', make_prism(Lm - 2 * g, hw * 0.93, ht * 0.93, hw * 0.88, ht * 0.88, 8, y0=g), f'{k}_m', np.eye(4), COL['alu'], ghost=True)
        add(f'{k} distal', 'phalanges', make_prism(Ld - 2 * g, hw * 0.86, ht * 0.86, hw * 0.62, ht * 0.62, 8, y0=g), f'{k}_d', np.eye(4), COL['alu'], ghost=True)
        add(f'{k} tip pad', 'phalanges', make_box(hw * 1.0, Ld * 0.55, 1.8), f'{k}_d', trans(0, Ld * 0.55, -ht * 0.86), COL['pad'], metal=False, edges=False)
        for fr in (f'{k}_p', f'{k}_m', f'{k}_d'):
            pin(fr, hw)
            A.axes.append((fr, (0, 0, 0), (1, 0, 0), hw + 7))
        screw(f'{k}_p', Lp * 0.5, ht * 0.95)
        screw(f'{k}_m', Lm * 0.5, ht * 0.93)
        screw(f'{k}_d', Ld * 0.4, ht * 0.86)
        A.tendons.append((f'tendon {k}', [horn_pts[f], ('palm', (x_f * 0.45, 2.0, -t / 2 + 3)), ('palm', (x_f, l * 0.55, -t / 2 + 1.5)),
                                          ('palm', (x_f, y_f - 1, -ht - 1.5)), (f'{k}_p', (0, Lp * 0.5, -ht - 1.4)),
                                          (f'{k}_m', (0, Lm * 0.5, -ht * 0.93 - 1.4)), (f'{k}_d', (0, Ld * 0.55, -ht * 0.86 - 1.4))]))
        A.labels += [(f'{nm[:3]} PROX', 'phalanges', f'{k}_p', (0, Lp * 0.5, ht)), (f'{nm[:3]} MID', 'phalanges', f'{k}_m', (0, Lm * 0.5, ht)),
                     (f'{nm[:3]} DIST', 'phalanges', f'{k}_d', (0, Ld * 0.5, ht))]
    # ---- thumb: metacarpal link (CMC joint with opposition), proximal, distal
    L0, L1, L2 = P.thumb_lengths
    thw = P.thumb_half_width
    add('thumb metacarpal', 'thumb', make_prism(L0 - 2 * g, thw, ht * 1.15, thw * 0.95, ht * 1.1, 8, y0=g), 'thumb_p', np.eye(4), COL['alu'], ghost=True)
    add('thumb proximal', 'thumb', make_prism(L1 - 2 * g, thw * 0.92, ht * 1.05, thw * 0.86, ht, 8, y0=g), 'thumb_m', np.eye(4), COL['alu'], ghost=True)
    add('thumb distal', 'thumb', make_prism(L2 - 2 * g, thw * 0.84, ht * 0.95, thw * 0.62, ht * 0.8, 8, y0=g), 'thumb_d', np.eye(4), COL['alu'], ghost=True)
    add('thumb tip pad', 'thumb', make_box(thw, L2 * 0.5, 1.8), 'thumb_d', trans(0, L2 * 0.55, -ht * 0.8), COL['pad'], metal=False, edges=False)
    for fr in ('thumb_p', 'thumb_m', 'thumb_d'):
        pin(fr, thw)
        A.axes.append((fr, (0, 0, 0), (1, 0, 0), thw + 7))
    screw('thumb_p', L0 * 0.5, ht * 1.1)
    screw('thumb_m', L1 * 0.5, ht)
    A.tendons.append(('tendon thumb', [horn_pts[0], ('palm', (-12, 2.0, -t / 2 + 3)), ('palm', (-20, l * 0.25, -t / 2 + 1.5)),
                                       ('thumb_p', (0, L0 * 0.5, -ht * 1.1 - 1.4)), ('thumb_m', (0, L1 * 0.5, -ht * 1.0 - 1.4)),
                                       ('thumb_d', (0, L2 * 0.55, -ht * 0.9 - 1.4))]))
    A.labels += [('THUMB META', 'thumb', 'thumb_p', (0, L0 * 0.5, ht)), ('THUMB PROX', 'thumb', 'thumb_m', (0, L1 * 0.5, ht)),
                 ('THUMB DIST', 'thumb', 'thumb_d', (0, L2 * 0.5, ht)), ('PALM FRAME', 'palm', 'palm', (0, l * 0.5, t / 2)),
                 ('WRIST COUPLING', 'wrist', 'forearm', (wr, -wl / 2, 0)), ('FOREARM', 'forearm', 'forearm', (P.forearm_rx, -wl - 3 - fl * 0.8, 0))]
    return A


# ============================================================ KINEMATICS (Denavit-Hartenberg)
# Each finger is a serial chain of revolute joints about parallel axes (flexion), standard DH:
#     A_i = Rz(theta_i) . Tz(d_i) . Tx(a_i) . Rx(alpha_i),   d_i = 0, alpha_i = 0, a_i = link length
# DH frame 0 sits at the MCP joint: x0 along the finger, z0 = joint axis (-X of the palm frame, so a
# positive joint angle curls the finger toward the palm side). R0 maps DH axes to palm axes; C maps
# the mesh frame (y along link, x = joint axis, z dorsal) to the DH link frame.
def _h(R):
    M = np.eye(4)
    M[:3, :3] = R
    return M


R0_4 = _h(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float))
C4 = _h(np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float))
JOINT_LIMITS = {'finger': ((-20.0, 95.0), (0.0, 110.0), (0.0, 80.0)),
                'thumb': ((-10.0, 70.0), (0.0, 80.0), (-10.0, 80.0))}
JOINT_NAMES_F = ('MCP', 'PIP', 'DIP')
JOINT_NAMES_T = ('CMC', 'MCP', 'IP')


def joint_angles(P: HandParams, f, flex):
    """Camera flexion value (0..180) -> joint angles q (deg) through the modelled coupling, clamped to limits.
    Returns (q, limited_flags)."""
    flex = float(np.clip(flex, 0.0, 180.0))
    if f == 0:
        raw, lim = [flex * s for s in P.thumb_shares], JOINT_LIMITS['thumb']
    else:
        raw = [flex * P.finger_mcp_share, flex * P.finger_pip_share, flex * P.finger_pip_share * P.dip_pip_ratio]
        lim = JOINT_LIMITS['finger']
    q = [float(np.clip(v, lo, hi)) for v, (lo, hi) in zip(raw, lim)]
    return q, [abs(a - b) > 1e-9 for a, b in zip(q, raw)]


def chain_params(P: HandParams, f):
    """(base 4x4 in palm frame incl. DH-axis alignment, link lengths a_i, names)."""
    if f == 0:
        base = trans(*P.thumb_base) @ rot_z(P.thumb_splay_deg) @ rot_y(-P.thumb_opposition_deg) @ R0_4
        return base, list(P.thumb_lengths), JOINT_NAMES_T
    base = trans(P.finger_x[f - 1], P.palm_length + P.finger_y_offset[f - 1], 0) @ rot_z(P.finger_abduction_deg[f - 1]) @ R0_4
    return base, list(P.finger_lengths[f - 1]), JOINT_NAMES_F


def dh_table(P: HandParams, f, flex):
    q, limited = joint_angles(P, f, flex)
    _, a, names = chain_params(P, f)
    return [dict(i=i + 1, joint=names[i], a=a[i], alpha=0.0, d=0.0, theta=q[i], limited=limited[i],
                 lo=(JOINT_LIMITS['thumb'] if f == 0 else JOINT_LIMITS['finger'])[i][0],
                 hi=(JOINT_LIMITS['thumb'] if f == 0 else JOINT_LIMITS['finger'])[i][1]) for i in range(3)]


def forward_kinematics(P: HandParams, flex):
    """Frame name -> 4x4 transform in the hand (palm) frame, mm. Mesh frames: y along the link, x = joint axis."""
    F = {'palm': np.eye(4), 'forearm': np.eye(4)}
    for f in range(5):
        k = FINGER_KEYS[f]
        base, a, _ = chain_params(P, f)
        q, _ = joint_angles(P, f, flex[f])
        L = base
        for i, nm in enumerate(('p', 'm', 'd')):
            L = L @ rot_z(q[i])                      # Rz(theta_i)
            F[f'{k}_{nm}'] = L @ C4                  # link frame expressed in mesh axes
            L = L @ trans(a[i], 0, 0)                # Tx(a_i)
        F[f'{k}_tip'] = L @ C4
    return F


def tip_planar(P: HandParams, f, flex):
    """Fingertip (x, y) in the finger's own DH plane (x along finger, y toward palm) from the DH product."""
    _, a, _ = chain_params(P, f)
    q, _ = joint_angles(P, f, flex)
    phi, x, y = 0.0, 0.0, 0.0
    for ai, qi in zip(a, q):
        phi += math.radians(qi)
        x += ai * math.cos(phi)
        y += ai * math.sin(phi)
    return x, y


def jacobian_planar(P: HandParams, f, flex):
    """Analytic 2x3 Jacobian d(tip x,y)/d(q_k) per radian (joint space), and the 2x1 map d(tip)/d(flex) per degree
    of the single camera flexion value through the modelled coupling."""
    _, a, _ = chain_params(P, f)
    q, _ = joint_angles(P, f, flex)
    phis = np.cumsum(np.radians(q))
    J = np.zeros((2, 3))
    for k in range(3):
        for i in range(k, 3):
            J[0, k] += -a[i] * math.sin(phis[i])
            J[1, k] += a[i] * math.cos(phis[i])
    shares = np.array(P.thumb_shares if f == 0 else [P.finger_mcp_share, P.finger_pip_share, P.finger_pip_share * P.dip_pip_ratio])
    return J, (J @ shares) * math.pi / 180.0


def solve_flexion_for_reach(P: HandParams, f, reach_mm, tol=1e-3):
    """1-DOF inverse kinematics under the coupling: flexion value whose fingertip is `reach_mm` from the MCP joint
    (reach decreases monotonically as the finger curls). Returns None if unreachable."""
    dist = lambda fl: math.hypot(*tip_planar(P, f, fl))
    if not (dist(180.0) - tol <= reach_mm <= dist(0.0) + tol):
        return None
    lo, hi = 0.0, 180.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dist(mid) > reach_mm else (lo, mid)
    return 0.5 * (lo + hi)


# ============================================================ STL import (optional real CAD parts)
def load_stl(path, scale=1.0, max_faces=3000):
    """Binary or ASCII STL -> (vertices, triangles) with vertex-clustering decimation. Export parts from your CAD
    tool in millimetres, in the part's own frame: joint axis at the origin, +Y along the link, +X = joint axis."""
    import re
    import struct
    data = open(path, 'rb').read()
    n_bin = struct.unpack('<I', data[80:84])[0] if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n_bin:
        arr = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), offset=84, count=n_bin)
        tris = arr['v'].astype(float).reshape(-1, 3)
    else:
        nums = re.findall(rb'vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)', data)
        if not nums:
            raise ValueError(f'{path}: not a readable STL file')
        tris = np.array(nums, dtype=float)
    tris = tris.reshape(-1, 3) * scale
    uniq, inv = np.unique(np.round(tris, 5), axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    cell = 0.0
    while len(faces) > max_faces:                                   # vertex clustering until small enough
        cell = max(cell * 1.4, 0.2)
        key = np.round(uniq / cell).astype(np.int64)
        _, rep, inv2 = np.unique(key, axis=0, return_index=True, return_inverse=True)
        verts = np.zeros((len(rep), 3))
        np.add.at(verts, inv2, uniq)
        verts /= np.bincount(inv2, minlength=len(rep))[:, None]
        f2 = inv2[faces]
        keep = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
        uniq, faces = verts, f2[keep]
    return uniq, faces


def mesh_from_triangles(v, tris):
    """Mesh for imported (possibly non-convex) geometry: normals follow the STL winding (no convexity assumption)."""
    m = Mesh.__new__(Mesh)
    m.v = np.asarray(v, float)
    m.f = np.asarray(tris, int)[:, [0, 1, 2, 2]]
    n = np.cross(m.v[m.f[:, 1]] - m.v[m.f[:, 0]], m.v[m.f[:, 2]] - m.v[m.f[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    m.n = n / np.where(ln < 1e-12, 1.0, ln)
    m.c = m.v[m.f[:, :3]].mean(axis=1)
    m.vh = np.hstack([m.v, np.ones((len(m.v), 1))])
    m.ch = np.hstack([m.c, np.ones((len(m.c), 1))])
    return m


def apply_cad_map(asm: 'Assembly', map_path):
    """Replace procedural parts by imported STL meshes. JSON: {"parts": {"index proximal": {"file": "x.stl",
    "scale": 1.0, "offset": [0,0,0], "rotate_deg": [0,0,0], "max_faces": 3000}}} (key may be "name" or "name@frame")."""
    cfg = json.load(open(map_path, 'r', encoding='utf-8'))
    base_dir = os.path.dirname(os.path.abspath(map_path))
    report = []
    for key, spec in cfg.get('parts', {}).items():
        name, _, frame = key.partition('@')
        hits = [p for p in asm.parts if p.name == name and (not frame or p.frame == frame)]
        if not hits:
            report.append(f'{key}: no such part in the assembly (ignored)')
            continue
        v, tris = load_stl(os.path.join(base_dir, spec['file']), spec.get('scale', 1.0), spec.get('max_faces', 3000))
        mesh = mesh_from_triangles(v, tris)
        rx, ry, rz = spec.get('rotate_deg', [0, 0, 0])
        off = trans(*spec.get('offset', [0, 0, 0])) @ rot_z(rz) @ rot_y(ry) @ rot_x(rx)
        for p in hits:
            p.mesh, p.offset, p.color = mesh, off, tuple(spec.get('color', p.color))
        report.append(f'{key}: {len(hits)} part(s) replaced by {spec["file"]} ({len(tris)} triangles)')
    return report


# ============================================================ software renderer
LIGHT1 = np.array([-0.40, 0.60, 0.70]) / np.linalg.norm([-0.40, 0.60, 0.70])
LIGHT2 = np.array([0.75, -0.20, 0.35]) / np.linalg.norm([0.75, -0.20, 0.35])
CAM_DIST = 1100.0
VIEW_PRESETS = {'ISO': (150.0, 24.0), 'PALM': (180.0, 0.0), 'DORSAL': (0.0, 0.0), 'SIDE': (90.0, 0.0), 'TOP': (180.0, 80.0)}
VIEW_ORDER = ['ISO', 'PALM', 'DORSAL', 'SIDE', 'TOP']
HAND_CENTER = np.array([0.0, 38.0, 0.0])


def make_grid_background(w, h):
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = np.array((14, 16, 18), np.float32) * (1 - yy) + np.array((30, 33, 38), np.float32) * yy
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    xs = (np.arange(w, dtype=np.float32) - w / 2) / (w / 2)
    ys = (np.arange(h, dtype=np.float32) - h / 2) / (h / 2)
    bg *= (1.0 - 0.45 * np.clip(np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2) - 0.45, 0, 1))[:, :, None]
    bg = bg.astype(np.uint8)
    step = max(24, int(min(w, h) / 14))
    for x in range(0, w, step):
        cv2.line(bg, (x, 0), (x, h), (32, 35, 40), 1)
    for y in range(0, h, step):
        cv2.line(bg, (0, y), (w, y), (32, 35, 40), 1)
    return bg


class Viewer3D:
    """Interactive viewport for the procedural assembly. Orbit/pan/zoom only change the camera."""

    def __init__(self, params: HandParams):
        self.P = params
        self.asm = build_assembly(params)
        self.vis = {g: True for _, g in GROUPS}
        self.vis['axes'] = False
        self.show_labels, self.show_ghost, self.use_imu, self.show_workspace = False, False, True, False
        self._ws = None
        self.view_name = 'ISO'
        self.yaw, self.pitch = VIEW_PRESETS['ISO']
        self.zoom, self.pan = 1.0, np.zeros(2)
        self._bg = {}
        self.stats = dict(faces=0, drawn=0, ms=0.0)
        self.last_view_R = np.eye(3)

    def set_view(self, name):
        self.view_name = name
        self.yaw, self.pitch = VIEW_PRESETS[name]
        self.pan[:] = 0.0

    def next_view(self):
        self.set_view(VIEW_ORDER[(VIEW_ORDER.index(self.view_name) + 1) % len(VIEW_ORDER)])

    def reset_view(self):
        self.set_view('ISO')
        self.zoom = 1.0

    def orbit(self, dx, dy):
        self.view_name = 'CUSTOM'
        self.yaw = wrap180(self.yaw + dx * 0.5)
        self.pitch = float(np.clip(self.pitch + dy * 0.5, -89, 89))

    def _view4(self, R_imu):
        V = np.eye(4)
        V[:3, :3] = (rot_x(self.pitch) @ rot_y(self.yaw))[:3, :3]
        self.last_view_R = V[:3, :3].copy()
        Ri = np.eye(4)
        if R_imu is not None:
            Ri[:3, :3] = R_imu
        return V @ Ri @ trans(*(-HAND_CENTER))

    def _project(self, pts_view, k, cx, cy):
        s = k * CAM_DIST / (CAM_DIST - pts_view[..., 2])
        return np.stack([cx + pts_view[..., 0] * s, cy - pts_view[..., 1] * s], axis=-1)

    def render(self, w, h, flex, feedback_flex=None, R_imu=None, dim=0.0, now=0.0):
        t0 = time.perf_counter()
        if (w, h) not in self._bg:
            self._bg = {(w, h): make_grid_background(w, h)}
        img = self._bg[(w, h)].copy()
        k = 0.92 * h / 330.0 * self.zoom
        cx, cy = w / 2 + self.pan[0], h * 0.50 + self.pan[1]
        Mw = self._view4(R_imu)
        frames = {n: Mw @ T for n, T in forward_kinematics(self.P, flex).items()}
        items, wires, total, camv = [], [], 0, np.array([0.0, 0.0, CAM_DIST])

        def faces_of(part, M, want_color=True):
            m = part.mesh
            vv = (m.vh @ M.T)[:, :3]
            nv = m.n @ M[:3, :3].T
            cvw = (m.ch @ M.T)[:, :3]
            visible = np.einsum('ij,ij->i', nv, camv - cvw) > 0
            scr = self._project(vv, k, cx, cy)
            polys = scr[m.f].astype(np.int32)
            return vv, nv, cvw, visible, polys

        for part in self.asm.parts:
            if not self.vis.get(part.group, True):
                continue
            M = frames[part.frame] @ part.offset
            vv, nv, cvw, visible, polys = faces_of(part, M)
            total += len(polys)
            if part.wire:
                wires += [p for p in polys]
                continue
            idx = np.flatnonzero(visible)
            if len(idx) == 0:
                continue
            lam1 = np.clip(nv[idx] @ LIGHT1, 0, 1)
            lam2 = np.clip(nv[idx] @ LIGHT2, 0, 1)
            shade = 0.20 + 0.80 * lam1 + 0.22 * lam2
            base = np.asarray(part.color, float)
            col = base[None, :] * shade[:, None] + (lam1[:, None] ** 24) * (70.0 if part.metal else 0.0)
            col = np.clip(col, 0, 255).astype(int)
            edge = tuple(int(c * 0.35) for c in part.color) if part.edges else None
            z = cvw[idx, 2]
            for j, i in enumerate(idx):
                items.append((float(z[j]), 0, polys[i], (int(col[j, 0]), int(col[j, 1]), int(col[j, 2])), edge))
        # tendons: 3D polylines through frames, depth-sorted with the solids
        if self.vis.get('tendons', True):
            for name, route in self.asm.tendons:
                pts = np.array([(frames[fr] @ np.array([p[0], p[1], p[2], 1.0]))[:3] for fr, p in route])
                scr = self._project(pts, k, cx, cy)
                for a in range(len(pts) - 1):
                    zz = float((pts[a, 2] + pts[a + 1, 2]) / 2) + 0.5
                    th = max(1, int(round(1.5 * k * CAM_DIST / (CAM_DIST - zz))))
                    items.append((zz, 1, (int(scr[a, 0]), int(scr[a, 1])), (int(scr[a + 1, 0]), int(scr[a + 1, 1])), (COL['tendon'], th)))
        if self.vis.get('axes', False):
            for fr, c, d, hl in self.asm.axes:
                p0 = (frames[fr] @ np.array([c[0] - d[0] * hl, c[1] - d[1] * hl, c[2] - d[2] * hl, 1.0]))[:3]
                p1 = (frames[fr] @ np.array([c[0] + d[0] * hl, c[1] + d[1] * hl, c[2] + d[2] * hl, 1.0]))[:3]
                s = self._project(np.array([p0, p1]), k, cx, cy)
                items.append((float((p0[2] + p1[2]) / 2) + 6.0, 1, (int(s[0, 0]), int(s[0, 1])), (int(s[1, 0]), int(s[1, 1])), (COL['axis'], 1)))
        items.sort(key=lambda it: it[0])
        for z, kind, a, b, c in items:
            if kind == 0:
                cv2.fillConvexPoly(img, a, b)
                if c is not None:
                    cv2.polylines(img, [a], True, c, 1)
            else:
                cv2.line(img, a, b, c[0], c[1], cv2.LINE_AA)
        for poly in wires:                                    # see-through forearm shell
            cv2.polylines(img, [poly], True, (110, 116, 128), 1)
        # servo-feedback ghost (wire, amber) - separate from the target pose
        if self.show_ghost and feedback_flex is not None:
            gf = {n: Mw @ T for n, T in forward_kinematics(self.P, feedback_flex).items()}
            for part in self.asm.parts:
                if not part.ghost or not self.vis.get(part.group, True):
                    continue
                _, _, _, visible, polys = faces_of(part, gf[part.frame] @ part.offset)
                for i in np.flatnonzero(visible):
                    cv2.polylines(img, [polys[i]], True, (40, 175, 255), 1)
        if self.show_labels:
            for text, group, fr, p in self.asm.labels:
                if not self.vis.get(group, True):
                    continue
                q = (frames[fr] @ np.array([p[0], p[1], p[2], 1.0]))[:3]
                s = self._project(q, k, cx, cy)
                cv2.circle(img, (int(s[0]), int(s[1])), 2, (235, 200, 40), -1)
                cv2.putText(img, text, (int(s[0]) + 4, int(s[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (235, 235, 232), 1, cv2.LINE_AA)
        if self.show_workspace:                                   # fingertip workspace curves from the DH model
            if self._ws is None:
                self._ws = {}
                for fi in range(5):
                    pts = []
                    for fl in np.linspace(0, 180, 31):
                        fx = [0.0] * 5
                        fx[fi] = fl
                        pts.append(forward_kinematics(self.P, fx)[f'{FINGER_KEYS[fi]}_tip'][:3, 3])
                    self._ws[fi] = np.array(pts)
            for fi, pts in self._ws.items():
                pv = (np.hstack([pts, np.ones((len(pts), 1))]) @ Mw.T)[:, :3]
                sc = self._project(pv, k, cx, cy).astype(np.int32)
                cv2.polylines(img, [sc], False, (235, 200, 40), 1, cv2.LINE_AA)
                cv2.circle(img, tuple(sc[0]), 3, (130, 220, 90), -1)
                cv2.circle(img, tuple(sc[-1]), 3, (60, 60, 235), -1)
        if dim > 0.01:
            gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            img = cv2.addWeighted(img, 1.0 - 0.7 * dim, gray, 0.7 * dim, 0)
        self.stats = dict(faces=total, drawn=len(items), ms=(time.perf_counter() - t0) * 1000.0)
        return img

    def tip_positions(self, flex):
        """Fingertip positions in the hand frame (mm) - used by self-tests."""
        F = forward_kinematics(self.P, flex)
        return {**{k: (F[f'{k}_tip'] @ np.array([0, 0, 0, 1.0]))[:3] for k in FINGER_KEYS[1:]}, **{
            'thumb': (F['thumb_tip'] @ np.array([0, 0, 0, 1.0]))[:3]}}

# ============================================================ UI STATE
ui = dict(mode='WORKBENCH', S=1.0, hits=[], hits_prev=[], help=False, size_class='standard', hand_rect=(0, 0, 1, 1),
          collapsed={'targets': False, 'telemetry': False, 'frames': False, 'controls': False},
          window=30.0, paused=False, pause_t=0.0, pose_source='VISION', kin_finger=1)
MODES = ['WORKBENCH', 'PLOTS', 'DIAGNOSTICS', 'SHOWCASE', 'KINEMATICS', 'GRASP_SCAN']
WINDOWS = [10.0, 30.0, 60.0, 120.0]
POSE_SOURCES = ['VISION', 'VISION+FSR', 'FEEDBACK']
FINGER_COLORS = [(235, 200, 40), (130, 220, 90), (30, 170, 255), (220, 160, 200), (180, 180, 250)]
ACCEL_COLORS = [(110, 110, 240), (130, 220, 90), (235, 170, 90)]

# six research plots: every series key must exist in CHANNELS (checked by --selftest)
PLOTS = [
    dict(key='targets', title='FINGER TARGETS - vision estimate', unit='deg', lo=0.0, hi=180.0, stale=STALE_CAMERA_S,
         series=[(f'target.{k}', FINGER_COLORS[i], FINGER_NAMES[i][:3]) for i, k in enumerate(FINGER_KEYS)]),
    dict(key='fsr', title='FSR - raw firmware value (uncalibrated)', unit='raw', lo=None, hi=None, stale=STALE_FSR_S,
         series=[('fsr.raw', CYAN, 'FSR')]),
    dict(key='accel', title='IMU ACCEL - as reported', unit='', lo=None, hi=None, stale=STALE_IMU_S,
         series=[(f'imu.a{a}', ACCEL_COLORS[i], a.upper()) for i, a in enumerate('xyz')]),
    dict(key='gyro', title='IMU GYRO - as reported', unit='', lo=None, hi=None, stale=STALE_IMU_S,
         series=[(f'imu.g{a}', ACCEL_COLORS[i], a.upper()) for i, a in enumerate('xyz')]),
    dict(key='servo', title='SERVO FEEDBACK - PWM counts', unit='', lo=None, hi=None, stale=STALE_SERVO_S,
         series=[(f'servo.{i}', FINGER_COLORS[i], FINGER_NAMES[i][:3]) for i in range(5)]),
    dict(key='age', title='DATA AGE', unit='s', lo=0.0, hi=None, stale=None,
         series=[('age.camera', (235, 200, 40), 'CAM'), ('age.serial', (30, 170, 255), 'SER')]),
]


def fmt_val(v):
    a = abs(v)
    return f'{v:.0f}' if a >= 100 else f'{v:.1f}' if a >= 10 else f'{v:.2f}'


def draw_plot(c, r, plot, store, now, window):
    x, y, w, h = [int(v) for v in r]
    S = ui['S']
    two_row = len(plot['series']) > 2
    ml, mt, mb = int(48 * S), int((32 if two_row else 18) * S), int(16 * S)
    gx, gy, gw, gh = x + ml, y + mt, max(20, w - ml - int(6 * S)), max(20, h - mt - mb)
    cv2.rectangle(c, (x, y), (x + w, y + h), PANEL_BG, -1)
    cv2.rectangle(c, (x, y), (x + w, y + h), BORDER, 1)
    cv2.rectangle(c, (gx, gy), (gx + gw, gy + gh), (18, 20, 24), -1)
    cv2.rectangle(c, (gx, gy), (gx + gw, gy + gh), BORDER, 1)
    data = [(key, col, name) + store.arrays(key, now, window) for key, col, name in plot['series']]
    vals = np.concatenate([d[4][d[3] >= now - window] for d in data]) if data else np.array([])
    lo, hi = plot['lo'], plot['hi']
    if vals.size:
        vmin, vmax = float(vals.min()), float(vals.max())
        pad = max((vmax - vmin) * 0.12, 1e-6 if vmax != vmin else 0.5)
        lo = vmin - pad if lo is None else lo
        hi = vmax + pad if hi is None else hi
    lo = 0.0 if lo is None else lo
    hi = (lo + 1.0) if hi is None else hi
    if plot['key'] == 'age':
        hi = max(hi, 2.0)
    if plot['key'] in ('fsr', 'servo') and vals.size and float(vals.min()) >= 0.0:
        lo = max(lo, 0.0)          # these quantities are never negative; do not pad below zero
    if hi <= lo:
        hi = lo + 1.0
    t0 = now - window
    for i in range(5):
        yy = int(gy + gh - gh * i / 4)
        cv2.line(c, (gx, yy), (gx + gw, yy), (36, 40, 46), 1)
        put_right(c, fmt_val(lo + (hi - lo) * i / 4), gx - int(4 * S), yy + int(4 * S), 0.30, TEXT_DIM)
        xx = int(gx + gw * i / 4)
        cv2.line(c, (xx, gy + gh), (xx, gy + gh + int(3 * S)), TEXT_DIM, 1)
        lab = 'now' if i == 4 else f'-{window * (4 - i) / 4:.0f}s'
        put(c, lab, (xx - (text_w(lab, 0.28) if i == 4 else 0), gy + gh + int(12 * S)), 0.28, TEXT_DIM)
    newest, labels = 0.0, []
    gap_thr = max(0.75, window / 60.0)
    shade = []
    for key, col, name, ts, vs in data:
        if len(ts) == 0:
            continue
        newest = max(newest, float(ts[-1]))
        sel = ts >= t0 - 1.0
        ts_, vs_ = ts[sel], vs[sel]
        if len(ts_) == 0:
            continue
        xs = gx + (ts_ - t0) / window * gw
        ys = gy + gh - (np.clip(vs_, lo, hi) - lo) / (hi - lo) * gh
        breaks = np.flatnonzero(np.diff(ts_) > gap_thr) + 1
        for grp in np.split(np.arange(len(ts_)), breaks):
            if len(grp) >= 1:
                gxs, gys = xs[grp], ys[grp]
                if len(grp) > 3 * gw:
                    gxs, gys = decimate_minmax(gxs, gys, gw)
                pts = np.stack([gxs, gys], axis=1).astype(np.int32)
                cv2.polylines(c, [pts], False, col, max(1, int(1.5 * S)), cv2.LINE_AA)
                if len(grp) == 1:
                    cv2.circle(c, (int(gxs[0]), int(gys[0])), 2, col, -1)
        for b in breaks:
            shade.append((ts_[b - 1], ts_[b]))
        if now - ts_[-1] > gap_thr:
            shade.append((ts_[-1], now))
        labels.append((f'{name} {fmt_val(vs_[-1])}', col))
    if shade:
        ov = c[gy:gy + gh, gx:gx + gw].copy()
        for a, b in shade:
            xa, xb = int(gx + (max(a, t0) - t0) / window * gw), int(gx + (b - t0) / window * gw)
            cv2.rectangle(c, (max(gx, xa), gy), (min(gx + gw, xb), gy + gh), (30, 120, 200), -1)
        c[gy:gy + gh, gx:gx + gw] = cv2.addWeighted(c[gy:gy + gh, gx:gx + gw], 0.28, ov, 0.72, 0)
    used = 0 if two_row else sum(text_w(t_, 0.32) + int(8 * S) for t_, _ in labels)
    put_fit(c, plot['title'], (x + int(4 * S), y + int(12 * S)), max(int(60 * S), w - used - int(10 * S)), 0.36, TEXT)
    rx, ly = x + w - int(4 * S), y + int((26 if two_row else 12) * S)
    for txt, col in reversed(labels):
        put_right(c, txt, rx, ly, 0.32, col)
        rx -= text_w(txt, 0.32) + int(8 * S)
    if newest == 0.0:
        put(c, 'NO DATA', (gx + int(8 * S), gy + int(20 * S)), 0.45, AMBER)
    elif plot['stale'] is not None and now - newest > plot['stale']:
        put(c, f'STALE - {now - newest:.1f}s since last sample', (gx + int(8 * S), gy + int(20 * S)), 0.42, AMBER)


def plot_grid(c, rect, store, now, window, cols, rows, which=None):
    x, y, w, h = rect
    gap = int(8 * ui['S'])
    plots = [p for p in PLOTS if (which is None or p['key'] in which)]
    cw, ch = (w - gap * (cols - 1)) // cols, (h - gap * (rows - 1)) // rows
    for i, p in enumerate(plots[:cols * rows]):
        r_, c_ = divmod(i, cols)
        draw_plot(c, (x + c_ * (cw + gap), y + r_ * (ch + gap), cw, ch), p, store, now, window)


# ============================================================ widgets
def button(c, r, label, action, kind='normal', enabled=True):
    x, y, w, h = [int(v) for v in r]
    S = ui['S']
    fill = {'normal': (44, 48, 56), 'on': (62, 52, 20), 'warn': (20, 60, 90), 'danger': (30, 30, 110)}[kind]
    edge = {'normal': BORDER_HI, 'on': CYAN, 'warn': AMBER, 'danger': RED}[kind]
    cv2.rectangle(c, (x, y), (x + w, y + h), fill if enabled else (30, 32, 36), -1)
    cv2.rectangle(c, (x, y), (x + w, y + h), edge if enabled else BORDER, 1)
    tw = text_w(label, 0.38)
    put_fit(c, label, (x + max(int(5 * S), (w - tw) // 2), y + int(h * 0.68)), w - int(8 * S), 0.38, TEXT if enabled else TEXT_FAINT)
    if enabled:
        ui['hits'].append(((x, y, w, h), action))


def chip(c, x, y, label, level):
    cv2.circle(c, (x, y - int(4 * ui['S'])), int(4 * ui['S']), LEVEL_COLORS[level], -1, cv2.LINE_AA)
    put(c, label, (x + int(9 * ui['S']), y), 0.36, TEXT if level == 'ok' else LEVEL_COLORS[level])
    return x + int(9 * ui['S']) + text_w(label, 0.36) + int(14 * ui['S'])


# ============================================================ layout
def compute_layout(W, H):
    S = float(np.clip(min(W / 1600.0, H / 900.0), 0.75, 2.0))
    ui['S'] = S
    ui['size_class'] = 'compact' if W < 1500 else ('standard' if W < 2300 else 'large')
    m, hh, fh = int(10 * S), int(52 * S), int(24 * S)
    body = (m, hh + m // 2, W - 2 * m, H - hh - fh - m)
    L = dict(S=S, m=m, hh=hh, fh=fh, body=body)
    mode = ui['mode']
    if mode == 'SHOWCASE':
        L['viewport'] = body
    elif mode == 'KINEMATICS':
        c0, c1 = split_cols(body, [0.56, 0.44], m)
        L['viewport'], L['kin'] = c0, c1
    elif mode == 'PLOTS':
        L['plots'] = body
    elif mode == 'DIAGNOSTICS':
        c0, c1, c2 = split_cols(body, [0.31, 0.37, 0.32], m)
        L.update(camera=(c0[0], c0[1], c0[2], int(c0[2] * 0.5625) + int(70 * S)))
        L['diag_cam'] = (c0[0], c0[1] + L['camera'][3] + m, c0[2], c0[3] - L['camera'][3] - m)
        L['diag_serial'] = c1
        L['events'] = (c2[0], c2[1], c2[2], int(c2[3] * 0.62))
        L['diag_calib'] = (c2[0], c2[1] + int(c2[3] * 0.62) + m, c2[2], c2[3] - int(c2[3] * 0.62) - m)
    else:
        fr = [0.28, 0.44, 0.28] if W < 1500 else [0.26, 0.46, 0.28]
        c0, c1, c2 = split_cols(body, fr, m)
        cam_h = int(c0[2] * 0.5625) + int(64 * S)
        L['camera'] = (c0[0], c0[1], c0[2], cam_h)
        L['controls'] = (c0[0], c0[1] + cam_h + m, c0[2], c0[3] - cam_h - m)
        vp_h = int(c1[3] * 0.68)
        L['viewport'] = (c1[0], c1[1], c1[2], vp_h)
        L['mini_plots'] = (c1[0], c1[1] + vp_h + m, c1[2], c1[3] - vp_h - m)
        L.update(stack(c2, [('targets', 0.34, ui['collapsed']['targets']), ('telemetry', 0.40, ui['collapsed']['telemetry']),
                            ('frames', 0.26, ui['collapsed']['frames'])], m))
    return L


# ============================================================ panels
def draw_header(c, W, L, snap):
    S, m = L['S'], L['m']
    cv2.rectangle(c, (0, 0), (W, L['hh']), (18, 20, 23), -1)
    cv2.line(c, (0, L['hh']), (W, L['hh']), BORDER, 1)
    put(c, APP_NAME, (m, int(27 * S)), 0.72, TEXT, 2)
    put(c, 'RESEARCH PROTOTYPE - NOT A MEDICAL DEVICE', (m, int(44 * S)), 0.30, TEXT_DIM)
    x = m + text_w(APP_NAME, 0.72, 2) + int(26 * S)
    for i, md in enumerate(MODES):
        lab = f'{i + 1} {md}'
        tw = text_w(lab, 0.38) + int(16 * S)
        on = ui['mode'] == md
        cv2.rectangle(c, (x, int(12 * S)), (x + tw, int(36 * S)), (60, 52, 22) if on else BAR_BG, -1)
        cv2.rectangle(c, (x, int(12 * S)), (x + tw, int(36 * S)), CYAN if on else BORDER, 1)
        put(c, lab, (x + int(8 * S), int(29 * S)), 0.38, TEXT if on else TEXT_DIM)
        ui['hits'].append(((x, int(12 * S), tw, int(24 * S)), ('mode', md)))
        x += tw + int(5 * S)
    chips = snap['chips']
    total = sum(text_w(lbl, 0.36) + int(23 * S) for lbl, _ in chips)
    cx = W - m - total
    for lbl, lvl in chips:
        cx = chip(c, cx, int(29 * S), lbl, lvl)


def draw_footer(c, W, H, L, snap):
    S = L['S']
    cv2.rectangle(c, (0, H - L['fh']), (W, H), (18, 20, 23), -1)
    cv2.line(c, (0, H - L['fh']), (W, H - L['fh']), BORDER, 1)
    y = H - int(8 * S)
    put_fit(c, '1-5 MODE  J FINGER  V VIEW  L LABELS  G GHOST  I IMU-ORIENT  F POSE  P PAUSE  W WINDOW  T TX  C SERIAL  K CAM  E CSV  '
               'B GYRO-CAL  Z YAW  H HELP  Q QUIT', (L['m'], y), W * 0.68, 0.32, TEXT_DIM)
    put_right(c, f"UI {snap['ui_fps']:.0f} FPS | DRAW {snap['draw_ms']:.1f} ms | 3D {snap['v_ms']:.1f} ms", W - L['m'], y, 0.32, TEXT_DIM)


def draw_camera(c, r, snap, L):
    S = L['S']
    x, y, w, h = panel(c, r, 'CAMERA - VISION ESTIMATE', None)
    cam = snap['cam']
    status_h = int(40 * S)
    vw, vh = w, int(w * 9 / 16)
    if vh > h - status_h:
        vh = h - status_h
        vw = int(vh * 16 / 9)
    fx = x + (w - vw) // 2
    fr = cam['frame']
    if fr is not None and vw > 20 and vh > 20:
        fh_, fw_ = fr.shape[:2]
        sc = min(vw / fw_, vh / fh_)
        nw, nh = int(fw_ * sc), int(fh_ * sc)
        cv2.rectangle(c, (fx, y), (fx + vw, y + vh), (10, 11, 13), -1)
        c[y + (vh - nh) // 2:y + (vh - nh) // 2 + nh, fx + (vw - nw) // 2:fx + (vw - nw) // 2 + nw] = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        cv2.rectangle(c, (fx, y), (fx + vw, y + vh), (20, 22, 26), -1)
        msg = snap['cam_status']
        put_fit(c, 'CAMERA ' + msg if not snap['cam_error'] else snap['cam_error'][:70], (fx + int(8 * S), y + vh // 2), vw - int(16 * S), 0.42, AMBER)
    cv2.rectangle(c, (fx, y), (fx + vw, y + vh), BORDER, 1)
    lvl = snap['track_level']
    cv2.circle(c, (x + int(6 * S), y + vh + int(14 * S)), int(5 * S), LEVEL_COLORS[lvl], -1, cv2.LINE_AA)
    conf = f"  {cam['label']} {cam['conf']:.0f}%" if snap['track_state'] == 'TRACKED' else ''
    sz = cam['size']
    info = f"{snap['cam_status']} {sz[0]}x{sz[1]} {cam['fps']:.1f}fps proc {cam['proc_ms']:.0f}ms"
    put_right(c, info, x + w, y + vh + int(18 * S), 0.32, TEXT_DIM)
    put_fit(c, snap['track_state'] + conf, (x + int(16 * S), y + vh + int(18 * S)), w - text_w(info, 0.32) - int(30 * S), 0.44, LEVEL_COLORS[lvl] if lvl != 'ok' else TEXT)
    put_fit(c, 'Landmark-derived estimate: depends on camera angle and occlusion; not a joint measurement.', (x, y + vh + int(34 * S)), w, 0.28, TEXT_FAINT)


def draw_controls(c, r, snap, L):
    S = L['S']
    x, y, w, h = panel(c, r, 'CONNECTIONS / CONTROLS', 'controls')
    if ui['collapsed']['controls'] or r[3] < 80 * S:
        return
    rh, gap = int(27 * S), int(5 * S)
    cur = [y]

    def row(label=None):
        yy = cur[0]
        cur[0] += rh + gap
        if label:
            put(c, label, (x, yy + int(rh * 0.68)), 0.34, TEXT_DIM)
        return yy

    lw = int(52 * S)
    bw = int(26 * S)
    yy = row('CAMERA')
    cams = snap['cam_list']
    sel = snap['cam_index']
    button(c, (x + lw, yy, bw, rh), '<', 'cam_prev')
    button(c, (x + lw + bw + gap, yy, w - lw - 2 * bw - 2 * gap, rh), f'CAM {sel}' + (f"  {snap['cam_res']}" if snap['cam_res'] else ''), 'noop', 'normal', False)
    button(c, (x + w - bw, yy, bw, rh), '>', 'cam_next')
    yy = row()
    half = (w - gap) // 2
    button(c, (x, yy, half, rh), 'SCANNING...' if snap['scanning'] else 'SCAN CAMERAS', 'cam_scan', 'normal', not snap['scanning'])
    running = snap['cam_status'] in ('RUNNING', 'OPENING', 'NO FRAMES')
    button(c, (x + half + gap, yy, half, rh), 'STOP CAMERA' if running else 'START CAMERA', 'cam_toggle', 'on' if running else 'normal')
    yy = row('PORT')
    ports = snap['ports']
    button(c, (x + lw, yy, bw, rh), '<', 'port_prev')
    pname = ports[snap['port_sel']]['device'] if ports else 'NO PORTS'
    tag = ' (Arduino?)' if ports and ports[snap['port_sel']]['arduino_like'] else ''
    button(c, (x + lw + bw + gap, yy, w - lw - 2 * bw - 2 * gap, rh), pname + tag, 'noop', 'normal', False)
    button(c, (x + w - bw, yy, bw, rh), '>', 'port_next')
    yy = row()
    button(c, (x, yy, half, rh), 'REFRESH PORTS', 'port_refresh')
    button(c, (x + half + gap, yy, half, rh), f"BAUD {snap['baud']}", 'baud_next')
    yy = row()
    st = snap['serial_state']
    connected = st in ('CONNECTED', 'CONNECTING')
    button(c, (x, yy, w, rh), ('DISCONNECT ' if connected else 'CONNECT ') + (snap['port_name'] if connected else pname),
           'serial_toggle', 'on' if st == 'CONNECTED' else ('warn' if st == 'ERROR' else 'normal'), bool(ports) or connected)
    yy = row()
    tx = snap['tx_status']
    button(c, (x, yy, w, rh), {'DISABLED': 'TX: DISABLED  (click to arm)', 'CONFIRM': 'TX: CLICK AGAIN TO CONFIRM',
                               'ENABLED': 'TX: ENABLED  (click to disable)', 'SUSPENDED': 'TX: ENABLED - SUSPENDED'}[tx],
           'tx_toggle', {'DISABLED': 'normal', 'CONFIRM': 'warn', 'ENABLED': 'danger', 'SUSPENDED': 'warn'}[tx])
    yy = row()
    button(c, (x, yy, half, rh), 'EXPORT TELEMETRY CSV', 'export_csv')
    button(c, (x + half + gap, yy, half, rh), 'EXPORT EVENT LOG', 'export_log')
    yy = row()
    button(c, (x, yy, half, rh), 'CLEAR HISTORY', 'clear_data')
    button(c, (x + half + gap, yy, half, rh), f"POSE: {ui['pose_source']}", 'pose_next', 'normal')
    if snap['serial_error']:
        put_fit(c, snap['serial_error'], (x, min(cur[0] + int(12 * S), y + h - int(4 * S))), w, 0.30, AMBER)
    if snap['export_msg']:
        put_fit(c, snap['export_msg'], (x, min(cur[0] + int(26 * S), y + h - int(4 * S))), w, 0.28, TEXT_DIM)


def draw_viewport(c, r, snap, L, viewer, img):
    S = L['S']
    x, y, w, h = [int(v) for v in r]
    c[y:y + h, x:x + w] = img
    cv2.rectangle(c, (x, y), (x + w, y + h), BORDER, 1)
    ui['hand_rect'] = (x, y, w, h)
    put(c, '3D MECHANICAL TWIN', (x + int(10 * S), y + int(20 * S)), 0.46, TEXT)
    put_right(c, 'NOMINAL PROCEDURAL GEOMETRY - NOT CALIBRATED TO PHYSICAL ASSEMBLY', x + w - int(10 * S), y + int(20 * S), 0.32, AMBER)
    # visibility chips (click to toggle)
    cx, cy, ch = x + int(8 * S), y + int(30 * S), int(20 * S)
    chips = [(n, g, viewer.vis[g]) for n, g in GROUPS] + [('LABELS', 'labels', viewer.show_labels), ('FEEDBACK GHOST', 'ghost', viewer.show_ghost), ('WORKSPACE', 'workspace', viewer.show_workspace),
                                                          ('IMU ORIENT', 'imu', viewer.use_imu)]
    for name, g, on in chips:
        tw = text_w(name, 0.30) + int(12 * S)
        if cx + tw > x + w - int(6 * S):
            cx, cy = x + int(8 * S), cy + ch + int(4 * S)
        cv2.rectangle(c, (cx, cy), (cx + tw, cy + ch), (62, 52, 20) if on else (30, 32, 36), -1)
        cv2.rectangle(c, (cx, cy), (cx + tw, cy + ch), CYAN if on else BORDER, 1)
        put(c, name, (cx + int(6 * S), cy + int(ch * 0.70)), 0.30, TEXT if on else TEXT_FAINT)
        ui['hits'].append(((cx, cy, tw, ch), ('vis', g)))
        cx += tw + int(4 * S)
    pad = int(100 * S) if ui['mode'] == 'SHOWCASE' else 0
    by = cy + ch + int(10 * S)
    for text, lvl in snap['banners']:
        tw = text_w(text, 0.34) + int(14 * S)
        cv2.rectangle(c, (x + int(8 * S), by - int(13 * S)), (x + int(8 * S) + tw, by + int(6 * S)), (22, 24, 28), -1)
        cv2.rectangle(c, (x + int(8 * S), by - int(13 * S)), (x + int(8 * S) + tw, by + int(6 * S)), LEVEL_COLORS[lvl], 1)
        put(c, text, (x + int(15 * S), by), 0.34, LEVEL_COLORS[lvl])
        by += int(22 * S)
    # view buttons + hint
    vx = x + int(8 * S)
    h = h - pad
    for name in VIEW_ORDER + ['RESET']:
        tw = text_w(name, 0.30) + int(14 * S)
        on = viewer.view_name == name
        cv2.rectangle(c, (vx, y + h - int(26 * S)), (vx + tw, y + h - int(6 * S)), (62, 52, 20) if on else (36, 40, 46), -1)
        cv2.rectangle(c, (vx, y + h - int(26 * S)), (vx + tw, y + h - int(6 * S)), CYAN if on else BORDER_HI, 1)
        put(c, name, (vx + int(7 * S), y + h - int(11 * S)), 0.30, TEXT)
        ui['hits'].append(((vx, y + h - int(26 * S), tw, int(20 * S)), ('view', name)))
        vx += tw + int(4 * S)
    put_right(c, f"VIEW {viewer.view_name}  ZOOM {viewer.zoom:.1f}x   DRAG ORBIT | RIGHT-DRAG PAN | WHEEL ZOOM | DBL-CLICK RESET",
              x + w - int(8 * S), y + h - int(10 * S), 0.28, TEXT_FAINT)
    draw_gizmo(c, (x + int(34 * S), y + h - int(70 * S)), viewer.last_view_R, 26 * S)


def draw_targets(c, r, snap, L):
    S = L['S']
    x, y, w, h = panel(c, r, 'TARGETS / COMMANDS / MODEL / FEEDBACK', 'targets')
    if ui['collapsed']['targets'] or r[3] < 70 * S:
        return
    cols = [0.0, 0.20, 0.38, 0.56, 0.74]
    heads = ['FINGER', 'VISION est', 'TX cmd', 'MODEL pose', 'FEEDBACK']
    for cx_, t_ in zip(cols, heads):
        put(c, t_, (x + int(w * cx_), y + int(10 * S)), 0.30, TEXT_DIM)
    rh = min(int(28 * S), (h - int(30 * S)) // 5)
    for i in range(5):
        yy = y + int(18 * S) + int(rh * (i + 0.7))
        put(c, FINGER_NAMES[i], (x, yy), 0.36, FINGER_COLORS[i])
        v = snap['vision'][i]
        put(c, f'{v:5.1f}' if v is not None else '  --', (x + int(w * cols[1]), yy), 0.36, TEXT if snap['track_state'] == 'TRACKED' else TEXT_DIM)
        cmd = snap['tx_cmd']
        put(c, f'{cmd[i]:3d}' if cmd is not None else '  --', (x + int(w * cols[2]), yy), 0.36, TEXT)
        put(c, f"{snap['model'][i]:5.1f}", (x + int(w * cols[3]), yy), 0.36, TEXT)
        pw = snap['servo']
        fb = f"{pw[i]} ({snap['fb_deg'][i]:.0f}*)" if pw is not None else '--'
        put(c, fb, (x + int(w * cols[4]), yy), 0.34, AMBER if snap['servo_age'] > STALE_SERVO_S else TEXT)
    put_fit(c, 'VISION=estimate | TX=last ANGLES sent | MODEL=nominal split | FEEDBACK=reported PWM (*deg uncalibrated)',
            (x, y + h - int(2 * S)), w, 0.28, TEXT_FAINT)


def draw_telemetry(c, r, snap, L):
    S = L['S']
    inner = panel(c, r, 'EMBEDDED TELEMETRY (AS REPORTED)', 'telemetry')
    if ui['collapsed']['telemetry'] or r[3] < 70 * S:
        return
    d, im = snap['dev'], snap['dev']['imu']
    ar = lambda k: ('--' if snap['ages'][k] > 9000 else f"{snap['ages'][k] * 1000:.0f} ms")
    rows = [('LINK', f"{snap['serial_state']} {snap['port_name']} @{snap['baud']}", {'CONNECTED': GREEN, 'ERROR': RED}.get(snap['serial_state'], AMBER)),
            ('FSR raw', ('--' if d['fsr_raw'] is None else f"{d['fsr_raw']:g}") + f'   age {ar("FSR")}', TEXT),
            ('ACCEL', f"{im['ax']:+.2f} {im['ay']:+.2f} {im['az']:+.2f}  age {ar('IMU')}" if im['ready'] else '--', TEXT),
            ('GYRO', f"{im['gx']:+.1f} {im['gy']:+.1f} {im['gz']:+.1f}" if im['ready'] else '--', TEXT),
            ('FUSED R/P/Y', f"{im['roll']:+.1f} {im['pitch']:+.1f} {im['yaw']:+.1f} deg est." if im['ready'] else '--', TEXT),
            ('SERVO', ' '.join(str(p) for p in d['servo']) + f'  age {ar("SERVO")}' if d['servo'] else '--', TEXT),
            ('AGE cam/serial', f"{snap['ages']['cam']:.2f}s / {snap['ages']['ANY']:.2f}s" if snap['ages']['cam'] < 9000 and snap['ages']['ANY'] < 9000 else '--', TEXT),
            ('READ ERRORS', str(im['read_errors']), AMBER if im['read_errors'] else TEXT)]
    draw_rows(c, inner, rows, 0.36, 0.30)


def draw_frames(c, r, snap, L):
    S = L['S']
    x, y, w, h = panel(c, r, 'DECODED SERIAL FRAMES', 'frames', accent=TEXT_FAINT)
    if ui['collapsed']['frames'] or r[3] < 60 * S:
        return
    rh = int(16 * S)
    n = max(1, h // rh)
    kinds = {'FSR': CYAN, 'SERVO': (30, 170, 255), 'IMU': GREEN, 'MALFORMED': RED, 'UNKNOWN': AMBER, 'IMU_ERR': RED}
    for i, (t, kind, text) in enumerate(snap['dev']['frames'][-n:]):
        put_fit(c, f"-{snap['now'] - t:5.2f}s  {text}", (x, y + int(rh * (i + 0.8))), w, 0.30, kinds.get(kind, TEXT_DIM))
    if not snap['dev']['frames']:
        put(c, 'no frames received yet', (x, y + int(rh * 0.9)), 0.32, TEXT_FAINT)


def draw_events(c, r, snap, L, title='EVENT LOG'):
    S = L['S']
    x, y, w, h = panel(c, r, title, None, accent=TEXT_FAINT)
    rh = int(16 * S)
    n = max(1, h // rh)
    lc = {'INFO': TEXT_DIM, 'WARN': AMBER, 'ERROR': RED}
    for i, (tm, tw_, lvl, msg) in enumerate(snap['events'][-n:]):
        put_fit(c, f"{datetime.fromtimestamp(tw_).strftime('%H:%M:%S')} {lvl[0]} {msg}", (x, y + int(rh * (i + 0.8))), w, 0.30, lc.get(lvl, TEXT))


def draw_diag_cam(c, r, snap, L):
    cam = snap['cam']
    inner = panel(c, r, 'CAMERA + TRACKING DIAGNOSTICS', None)
    rows = [('STATUS', snap['cam_status'], GREEN if snap['cam_status'] == 'RUNNING' else AMBER),
            ('INDEX / SIZE', f"{snap['cam_index']}  {cam['size'][0]}x{cam['size'][1]}", TEXT),
            ('CAPTURE FPS', f"{cam['fps']:.1f}", TEXT), ('PROCESSING', f"{cam['proc_ms']:.1f} ms/frame", TEXT),
            ('HAND TRACKING', 'available' if cam['backend_ok'] else 'UNAVAILABLE (preview only)', TEXT if cam['backend_ok'] else RED),
            ('TRACKING', snap['track_state'], LEVEL_COLORS[snap['track_level']]),
            ('HAND / CONF', f"{cam['label']} {cam['conf']:.1f}%", TEXT),
            ('FRAME AGE', '--' if snap['ages']['cam'] > 9000 else f"{snap['ages']['cam']:.2f} s", TEXT),
            ('TX GATE', snap['tx_status'], AMBER if snap['tx_status'] != 'DISABLED' else TEXT),
            ('TX SENT', f"{snap['tx_count']} packets", TEXT)]
    if snap['cam_error']:
        rows.append(('ERROR', snap['cam_error'][:60], RED))
    draw_rows(c, inner, rows, 0.36, 0.34)


def draw_diag_serial(c, r, snap, L):
    S = L['S']
    x, y, w, h = panel(c, r, 'SERIAL + FRESHNESS + COUNTERS', None)
    d, im = snap['dev'], snap['dev']['imu']
    cn = d['counts']
    ar = lambda k: ('never' if snap['ages'][k] > 9000 else f"{snap['ages'][k]:.2f} s")
    rows = [('STATE', f"{snap['serial_state']}  {snap['port_name']} @ {snap['baud']}", {'CONNECTED': GREEN, 'ERROR': RED}.get(snap['serial_state'], AMBER)),
            ('ERROR', snap['serial_error'] or '-', RED if snap['serial_error'] else TEXT_DIM),
            ('LAST ANY / FSR', f"{ar('ANY')} / {ar('FSR')}", TEXT), ('LAST IMU / SERVO', f"{ar('IMU')} / {ar('SERVO')}", TEXT),
            ('LINES', str(cn['lines']), TEXT), ('FSR / SERVO / IMU', f"{cn['FSR']} / {cn['SERVO']} / {cn['IMU']}", TEXT),
            ('MALFORMED / UNKNOWN', f"{cn['MALFORMED']} / {cn['UNKNOWN']}", AMBER if cn['MALFORMED'] else TEXT),
            ('IMU ERRORS / OVERFLOW', f"{im['read_errors']} / {cn['overflow']}", TEXT),
            ('FSR RAW', '--' if d['fsr_raw'] is None else f"{d['fsr_raw']:g}  (no force calibration)", TEXT),
            ('SERVO PWM', '--' if not d['servo'] else ' '.join(map(str, d['servo'])), TEXT),
            ('ACCEL (as sent)', f"{im['ax']:+.3f} {im['ay']:+.3f} {im['az']:+.3f}", TEXT),
            ('GYRO (as sent)', f"{im['gx']:+.2f} {im['gy']:+.2f} {im['gz']:+.2f}", TEXT)]
    n = draw_rows(c, (x, y, w, int(len(rows) * 24 * S)), rows, 0.36, 0.34)
    gh = int(104 * S)
    yy = y + int(len(rows) * 24 * S) + int(8 * S)
    if y + h - yy >= 2 * gh + int(6 * S):
        for k, key in enumerate(('fsr', 'accel')):
            draw_plot(c, (x, yy + k * (gh + int(6 * S)), w, gh), next(p for p in PLOTS if p['key'] == key), snap['store'], snap['plot_now'], ui['window'])


def draw_diag_calib(c, r, snap, L):
    inner = panel(c, r, 'CALIBRATION STATUS / NOTES', None, accent=TEXT_FAINT)
    im = snap['dev']['imu']
    rows = [('3D GEOMETRY', snap['params'].calibration_status[:48], AMBER),
            ('FSR', 'raw units, NOT calibrated to force', AMBER), ('IMU UNITS', 'as reported; m/s2 & deg/s assumed', AMBER),
            ('GYRO BIAS', im['cal_msg'][11:], TEXT), ('FSR TARE', f"{snap['fsr_tare']:.3f} raw", TEXT),
            ('SERVO PWM->ANGLE', 'nominal 110..500 -> 0..180 (ghost only)', AMBER),
            ('YAW', 'gyro-integrated, drifts (Z zeroes)', TEXT_DIM),
            ('IMU->MODEL AXES', 'mapping unverified (I toggles)', AMBER)]
    draw_rows(c, inner, rows, 0.34, 0.32)


def draw_showcase_overlay(c, r, snap, L):
    S = L['S']
    x, y, w, h = [int(v) for v in r]
    cw = w // 5
    cy = y + h - int(92 * S)
    for i in range(5):
        cx = x + i * cw
        cv2.rectangle(c, (cx + 6, cy), (cx + cw - 6, y + h - int(8 * S)), (20, 22, 26), -1)
        put(c, FINGER_NAMES[i], (cx + int(16 * S), cy + int(20 * S)), 0.42, TEXT_DIM)
        v = snap['model'][i]
        put(c, f'{v:.0f}', (cx + int(16 * S), cy + int(58 * S)), 1.0, TEXT, 2)
        put(c, 'deg (model)', (cx + int(16 * S) + text_w(f'{v:.0f}', 1.0, 2) + int(6 * S), cy + int(58 * S)), 0.34, TEXT_DIM)
        draw_bar(c, (cx + int(16 * S), cy + int(70 * S), cw - int(44 * S), int(6 * S)), v / 180.0, CYAN)


def draw_kinematics(c, r, snap, L):
    S = L['S']
    P = snap['params']
    fi = ui['kin_finger']
    flex = snap['model'][fi]
    x, y, w, h = panel(c, r, f'KINEMATICS - {FINGER_NAMES[fi]}  (Denavit-Hartenberg, NOMINAL)  [J] next finger', None)
    put_fit(c, 'A_i = Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i);  d = 0, alpha = 0 (parallel flexion axes)', (x, y + int(10 * S)), w, 0.34, TEXT_DIM)
    cols = [0.0, 0.10, 0.22, 0.34, 0.44, 0.56, 0.80]
    for cx_, t_ in zip(cols, ['i', 'JOINT', 'a [mm]', 'alpha', 'd', 'theta [deg]', 'RANGE']):
        put(c, t_, (x + int(w * cx_), y + int(32 * S)), 0.32, CYAN)
    rows = dh_table(P, fi, flex)
    for k, r_ in enumerate(rows):
        yy = y + int(54 * S) + int(22 * S) * k
        col = AMBER if r_['limited'] else TEXT
        vals = [str(r_['i']), r_['joint'], f"{r_['a']:.1f}", '0', '0', f"{r_['theta']:.1f}", f"{r_['lo']:.0f}..{r_['hi']:.0f}" + ('  LIMIT' if r_['limited'] else '')]
        for cx_, t_ in zip(cols, vals):
            put(c, t_, (x + int(w * cx_), yy), 0.36, col)
    yy = y + int(54 * S) + int(22 * S) * 3 + int(10 * S)
    F = forward_kinematics(P, snap['model'])
    tip = F[f'{FINGER_KEYS[fi]}_tip'][:3, 3]
    J, dtip = jacobian_planar(P, fi, flex)
    px, py = tip_planar(P, fi, flex)
    share = f'{P.thumb_shares}' if fi == 0 else f'MCP {P.finger_mcp_share:.2f} f, PIP {P.finger_pip_share:.2f} f, DIP = {P.dip_pip_ratio:.2f} PIP'
    info = [('FLEXION f (model)', f'{flex:.1f} deg', TEXT), ('COUPLING', share, TEXT_DIM),
            ('TIP (palm frame)', f'x {tip[0]:+.1f}  y {tip[1]:+.1f}  z {tip[2]:+.1f} mm', TEXT),
            ('TIP (finger plane)', f'{px:.1f}, {py:.1f} mm   reach {math.hypot(px, py):.1f} mm', TEXT),
            ('d(tip)/d(f)', f'{dtip[0]:+.3f}, {dtip[1]:+.3f} mm per deg', TEXT),
            ('JACOBIAN row x', ' '.join(f'{v:+.2f}' for v in J[0]) + ' mm/rad', TEXT_DIM),
            ('JACOBIAN row y', ' '.join(f'{v:+.2f}' for v in J[1]) + ' mm/rad', TEXT_DIM)]
    n = draw_rows(c, (x, yy, w, int(len(info) * 24 * S)), info, 0.36, 0.30)
    yy += int(len(info) * 24 * S) + int(14 * S)
    put(c, 'ALL FINGERS - JOINT ANGLES (deg), amber = at joint limit', (x, yy), 0.34, CYAN)
    for i in range(5):
        qs, lim = joint_angles(P, i, snap['model'][i])
        y2 = yy + int(20 * S) + int(21 * S) * i
        put(c, FINGER_NAMES[i], (x, y2), 0.34, FINGER_COLORS[i])
        for j in range(3):
            put(c, f"{(JOINT_NAMES_T if i == 0 else JOINT_NAMES_F)[j]} {qs[j]:5.1f}", (x + int(w * (0.22 + 0.26 * j)), y2), 0.34, AMBER if lim[j] else TEXT)
    put_fit(c, 'Joint split is a modelled coupling of ONE camera flexion value; it is not measured per joint. Geometry is nominal.',
            (x, y + h - int(2 * S)), w, 0.28, TEXT_FAINT)


def draw_help(c, W, H, L):
    S = L['S']
    lines = ['KEYS', '1-5 mode   V next view   L labels   G feedback ghost   I IMU orientation on/off   F pose source   P pause plots   W plot window',
             'K next camera   C connect/disconnect serial   S next port   R refresh ports   T arm/disable TX (press twice)   U tare FSR overlay',
             'E export telemetry CSV   X export event log   B gyro bias calibration (hold still)   Z zero yaw   H help   Q / Esc quit',
             'MOUSE (3D view)', 'drag = orbit   right-drag = pan   wheel = zoom   double-click = reset   click chips to show/hide groups',
             'TX is DISABLED by default; it sends only while the hand is tracked and stops immediately on tracking loss.']
    bw, bh = int(W * 0.78), int(len(lines) * 26 * S + 24 * S)
    x, y = (W - bw) // 2, (H - bh) // 2
    ov = c.copy()
    cv2.rectangle(ov, (x, y), (x + bw, y + bh), (10, 12, 14), -1)
    c[:] = cv2.addWeighted(ov, 0.9, c, 0.1, 0)
    cv2.rectangle(c, (x, y), (x + bw, y + bh), CYAN, 1)
    for i, ln in enumerate(lines):
        head = ln in ('KEYS', 'MOUSE (3D view)')
        put_fit(c, ln, (x + int(14 * S), y + int(28 * S) + i * int(26 * S)), bw - int(28 * S), 0.46 if head else 0.40, CYAN if head else TEXT)


def draw_ui(W, H, snap, viewer, render_fn):
    """One frame at the actual window size. render_fn(w, h) -> viewport image."""
    ui['hits'] = []
    L = compute_layout(W, H)
    c = np.empty((H, W, 3), dtype=np.uint8)
    c[:] = BG0
    draw_header(c, W, L, snap)
    mode = ui['mode']
    now, win, store = snap['plot_now'], ui['window'], snap['store']
    if mode == 'WORKBENCH':
        draw_camera(c, L['camera'], snap, L)
        draw_controls(c, L['controls'], snap, L)
        vx, vy, vw, vh = L['viewport']
        draw_viewport(c, L['viewport'], snap, L, viewer, render_fn(int(vw), int(vh)))
        which = ('targets', 'fsr') if ui['size_class'] != 'large' else ('targets', 'fsr', 'accel')
        plot_grid(c, L['mini_plots'], store, now, win, len(which), 1, which)
        draw_targets(c, L['targets'], snap, L)
        draw_telemetry(c, L['telemetry'], snap, L)
        draw_frames(c, L['frames'], snap, L)
    elif mode == 'PLOTS':
        cols = 2 if W < 1500 else 3
        plot_grid(c, L['plots'], store, now, win, cols, 6 // cols)
        put_right(c, f"PLOT WINDOW {win:.0f}s  {'PAUSED' if ui['paused'] else 'LIVE'}  [W] window  [P] pause", W - L['m'], int(46 * L['S']), 0.30, AMBER if ui['paused'] else TEXT_DIM)
    elif mode == 'KINEMATICS':
        vx, vy, vw, vh = L['viewport']
        draw_viewport(c, L['viewport'], snap, L, viewer, render_fn(int(vw), int(vh)))
        draw_kinematics(c, L['kin'], snap, L)
    elif mode == 'DIAGNOSTICS':
        draw_camera(c, L['camera'], snap, L)
        draw_diag_cam(c, L['diag_cam'], snap, L)
        draw_diag_serial(c, L['diag_serial'], snap, L)
        draw_events(c, L['events'], snap, L)
        draw_diag_calib(c, L['diag_calib'], snap, L)
    elif mode == 'GRASP_SCAN':
        vx, vy, vw, vh = L['viewport']
        draw_viewport(c, L['viewport'], snap, L, viewer, render_fn(int(vw), int(vh)))
        msg = getattr(snap.get('app'), 'grasp_message', '') if snap.get('app') else ''
        if not msg:
            msg = 'DIGITAL-TWIN PREVIEW ONLY | Q: return to WORKBENCH'
        put(c, 'GRASP SCAN + CONTINUOUS DIGITAL-TWIN MOTION', (L['m'], int(L['hh'] + 28 * L['S'])), 0.48, CYAN, 1)
        put(c, msg[:150], (L['m'], int(L['hh'] + 52 * L['S'])), 0.34, TEXT, 1)
        put(c, 'NOMINAL FLEX INPUTS — NOT CALIBRATED SERVO ANGLES — NO HARDWARE ACTUATION', (L['m'], H - L['fh'] - int(10 * L['S'])), 0.30, AMBER, 1)
    else:
        vx, vy, vw, vh = L['viewport']
        draw_viewport(c, L['viewport'], snap, L, viewer, render_fn(int(vw), int(vh)))
        draw_showcase_overlay(c, L['viewport'], snap, L)
    draw_footer(c, W, H, L, snap)
    if ui['help']:
        draw_help(c, W, H, L)
    return c


# ============================================================ APPLICATION
IMU_SIGN = (1.0, 1.0, 1.0)          # flip a sign if the model tilts the wrong way (IMU->model axis mapping is unverified)
INF_AGE = 1e4


def euler_R(roll, pitch, yaw):
    return (rot_z(yaw) @ rot_y(pitch) @ rot_x(roll))[:3, :3]


class App:
    """Owns every component. Construction order matters and is exercised by --selftest:
    events -> store -> device state -> serial link -> command gate -> camera worker -> geometry/viewer -> UI state.
    No threads or windows are created until start()."""

    def __init__(self, args, capture_factory=None, backend_factory=None, port_factory=None, settle_s=2.0):
        self.args = args
        self.events = EventLog(echo=not getattr(args, 'quiet', False))
        self.store = TelemetryStore()
        self.dev = DeviceState(self.store, self.events)
        self.link = SerialLink(self.dev, self.events, port_factory=port_factory, settle_s=settle_s)
        self.gate = CommandGate(self.link, self.store, self.events)
        self.cam = CameraWorker(self.events, self.store, on_frame=self._on_frame, capture_factory=capture_factory,
                                backend_factory=backend_factory)
        self.cam.index = getattr(args, 'cam', 0)
        self.params = HandParams.from_json(args.hand_params) if getattr(args, 'hand_params', None) else HandParams()
        self.viewer = Viewer3D(self.params)
        self.cad_report = []
        if getattr(args, 'cad_map', None):
            self.cad_report = apply_cad_map(self.viewer.asm, args.cad_map)
            for line in self.cad_report:
                self.events.info('CAD map: ' + line)
        self.fsr_model = FsrFingerModel(FSR_CONTACT_RAW, FSR_FULL_RAW, FSR_MAX_FLEX)
        self.export_dir = getattr(args, 'export_dir', None) or 'exports'
        self.win = f'{APP_NAME} v{VERSION}'
        self.pose, self.ori, self.dim = np.zeros(5), {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}, 0.0
        self.cam_list, self.ports, self.port_sel, self.baud_sel = [], [], 0, SerialLink.BAUDS.index(getattr(args, 'baud', 115200))
        self.scanning, self.export_msg, self.fullscreen = False, '', False
        self.grasp_candidates = []
        self.grasp_started = 0.0
        self.grasp_pose = np.zeros(5, dtype=float)
        self.grasp_output_dir = None
        self.grasp_log_handle = None
        self.grasp_log_writer = None
        self.grasp_log_path = None
        self.grasp_summary_path = None
        self.grasp_log_started_iso = None
        self.grasp_log_started_mono = None
        self.grasp_log_last_t = 0.0
        self.grasp_log_samples = 0
        self.grasp_log_pose_names = set()
        self.grasp_message = 'Press 6 to scan an object and animate the twin'
        self.last_t, self.last_age_t, self.last_fsr_seq = None, 0.0, 0
        self.ui_fps, self.draw_ms = 30.0, 0.0
        self._drag = {'kind': None, 'last': (0, 0)}
        self.refresh_ports()
        ui['mode'] = getattr(args, 'mode', 'WORKBENCH')

    # ---------------------------------------------------------------- callbacks / helpers
    def _on_frame(self, tracked, angles, now):
        self.gate.update(tracked, angles, now)

    def refresh_ports(self):
        self.ports = list_serial_ports()
        self.port_sel = 0
        pref = getattr(self.args, 'port', None)
        if pref:
            for i, p in enumerate(self.ports):
                if p['device'].upper() == pref.upper():
                    self.port_sel = i
        self.events.info(f'{len(self.ports)} serial port(s) found' + (': ' + ', '.join(p['device'] for p in self.ports) if self.ports else ''))

    def _export(self, kind):
        try:
            os.makedirs(self.export_dir, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            if kind == 'csv':
                path = os.path.join(self.export_dir, f'ibpas_telemetry_{stamp}.csv')
                n = self.store.export_csv(path)
            else:
                path = os.path.join(self.export_dir, f'ibpas_events_{stamp}.csv')
                n = self.events.export_csv(path)
            self.export_msg = f'saved {n} rows -> {path}'
            self.events.info(self.export_msg)
        except Exception as e:
            self.export_msg = f'export failed: {e}'
            self.events.error(self.export_msg)

    def _scan_thread(self):
        try:
            self.cam_list = scan_cameras(5)
            self.events.info('camera scan: ' + (', '.join(f'#{i} {w}x{h}' for i, w, h in self.cam_list) or 'none found'))
        except Exception as e:
            self.events.error(f'camera scan failed: {e}')
        finally:
            self.scanning = False

    def set_mode(self, mode):
        if mode == ui['mode']:
            return
        old, ui['mode'] = ui['mode'], mode
        if mode == 'KINEMATICS':
            self.viewer.show_workspace = True
        if mode == 'SHOWCASE':
            self.set_fullscreen(True)
        elif old == 'SHOWCASE':
            self.set_fullscreen(False)
        if mode == 'GRASP_SCAN':
            self.start_grasp_scan_mode()
        elif old == 'GRASP_SCAN':
            self.finish_grasp_logging()
            self.grasp_candidates = []
            self.grasp_message = 'Returned to normal dashboard mode'

    def start_grasp_scan_mode(self):
        # Run the existing object scanner, then animate only the digital twin.
        self.grasp_candidates = []
        self.grasp_message = 'Opening object scanner...'
        here = os.path.dirname(os.path.abspath(__file__))
        scanner = os.path.join(here, 'main_integrated_3d_camera_square_auto_return.py')
        if not os.path.isfile(scanner):
            self.grasp_message = 'Scanner script main_integrated_3d_camera_square_auto_return.py not found beside the dashboard'
            self.events.warn(self.grasp_message)
            ui['mode'] = 'WORKBENCH'
            return
        self.gate.disable('grasp scan mode is preview-only')
        # Release the dashboard webcam before launching the scanner subprocess.
        # Otherwise the dashboard's CameraWorker can keep the device busy and
        # the scanner window may appear black or fail to receive frames.
        camera_stopped = self.cam.stop()
        if not camera_stopped:
            self.grasp_message = 'Scanner not started: dashboard camera thread did not stop. Exit Mode 6 and restart the dashboard.'
            self.events.error(self.grasp_message)
            ui['mode'] = 'WORKBENCH'
            return
        try:
            self.events.info('Dashboard camera released. Mode 6 scanner shows a locating square; press SPACE to capture. A valid capture returns automatically for the digital-twin grasp animation; Q cancels.')
            result = subprocess.run([sys.executable, scanner], cwd=here, check=False)
            if result.returncode != 0:
                self.grasp_message = f'Scanner exited with code {result.returncode}; no physical commands were sent'
            root = os.path.join(here, 'captured_objects')
            folders = []
            if os.path.isdir(root):
                for name in os.listdir(root):
                    folder = os.path.join(root, name)
                    plan_path = os.path.join(folder, 'grasp_plan.json')
                    if name.startswith('object_') and os.path.isfile(plan_path):
                        folders.append((os.path.getmtime(plan_path), plan_path))
            if not folders:
                self.grasp_message = 'No grasp plan found. Capture an object, then press Q in scanner.'
                self.events.warn(self.grasp_message)
                ui['mode'] = 'WORKBENCH'
                return
            plan_path = max(folders)[1]
            self.grasp_output_dir = os.path.dirname(plan_path)
            with open(plan_path, 'r', encoding='utf-8') as f:
                plan = json.load(f)
            candidates = plan.get('candidates', [])
            # Exclude OPEN_APPROACH from the repeated grasp cycle if other poses exist.
            moving = [c for c in candidates if c.get('name') != 'OPEN_APPROACH'] or candidates
            valid = []
            for candidate in moving:
                values = candidate.get('flex_degrees')
                if isinstance(values, list) and len(values) == 5:
                    valid.append({'name': str(candidate.get('name', 'POSE')), 'flex_degrees': [float(v) for v in values]})
            if not valid:
                self.grasp_message = 'Grasp plan has no usable five-finger poses'
                self.events.warn(self.grasp_message)
                ui['mode'] = 'WORKBENCH'
                return
            self.grasp_candidates = valid
            self.grasp_started = time.monotonic()
            self.grasp_pose = np.asarray(valid[0]['flex_degrees'], dtype=float)
            self.start_grasp_logging(plan_path, valid)
            self.grasp_message = f"Animating {len(valid)} nominal pose(s); motion log: {os.path.basename(self.grasp_log_path) if self.grasp_log_path else 'not available'}. Press Q to return."
            self.events.info(self.grasp_message)
        except Exception as exc:
            self.grasp_message = f'Grasp scan failed: {exc}'
            self.events.error(self.grasp_message)
            ui['mode'] = 'WORKBENCH'
        finally:
            # Reopen the dashboard camera after the scanner exits, even if the
            # scanner raises an exception or the user quits without capturing.
            try:
                self.cam.start(self.cam.index)
                self.events.info(f'Restarting dashboard camera {self.cam.index}')
            except Exception as camera_exc:
                self.events.error(f'Could not restart dashboard camera: {camera_exc}')

    def start_grasp_logging(self, plan_path, candidates):
        """Create a per-run CSV log beside the captured object's saved grasp plan."""
        self.finish_grasp_logging()
        folder = os.path.dirname(os.path.abspath(plan_path))
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.grasp_log_path = os.path.join(folder, f'grasp_animation_{stamp}.csv')
        self.grasp_summary_path = os.path.join(folder, f'grasp_animation_{stamp}_summary.json')
        self.grasp_log_started_iso = datetime.now().isoformat(timespec='seconds')
        self.grasp_log_started_mono = time.monotonic()
        self.grasp_log_last_t = 0.0
        self.grasp_log_samples = 0
        self.grasp_log_pose_names = set()
        try:
            self.grasp_log_handle = open(self.grasp_log_path, 'w', newline='', encoding='utf-8')
            self.grasp_log_writer = csv.writer(self.grasp_log_handle)
            self.grasp_log_writer.writerow([
                'timestamp_iso', 'elapsed_seconds', 'pose_name',
                'thumb_flex_degrees', 'index_flex_degrees', 'middle_flex_degrees',
                'ring_flex_degrees', 'pinky_flex_degrees', 'data_kind'
            ])
            self.grasp_log_handle.flush()
            self.events.info(f'Grasp animation CSV logging to {self.grasp_log_path}')
        except OSError as exc:
            self.grasp_log_handle = None
            self.grasp_log_writer = None
            self.events.error(f'Could not create grasp motion log: {exc}')

    def log_grasp_pose(self, pose, pose_name, now):
        """Record the displayed model pose at up to 10 Hz; this does not measure hardware."""
        if self.grasp_log_writer is None or self.grasp_log_handle is None:
            return
        if now - self.grasp_log_last_t < 0.1:
            return
        self.grasp_log_last_t = now
        elapsed = max(0.0, now - (self.grasp_log_started_mono or now))
        values = np.asarray(pose, dtype=float).reshape(-1)
        if len(values) != 5:
            return
        self.grasp_log_writer.writerow([
            datetime.now().isoformat(timespec='milliseconds'), f'{elapsed:.3f}', str(pose_name),
            *[f'{float(v):.3f}' for v in values], 'MODELLED_DIGITAL_TWIN_POSE'
        ])
        self.grasp_log_handle.flush()
        self.grasp_log_samples += 1
        self.grasp_log_pose_names.add(str(pose_name))

    def finish_grasp_logging(self):
        """Flush and write a small summary when leaving GRASP_SCAN mode."""
        if self.grasp_log_started_mono is None:
            if self.grasp_log_handle is not None:
                try:
                    self.grasp_log_handle.close()
                except Exception:
                    pass
            self.grasp_log_handle = None
            self.grasp_log_writer = None
            return
        ended = datetime.now().isoformat(timespec='seconds')
        duration = max(0.0, time.monotonic() - self.grasp_log_started_mono)
        if self.grasp_log_handle is not None:
            try:
                self.grasp_log_handle.flush()
                self.grasp_log_handle.close()
            except Exception as exc:
                self.events.warn(f'Could not close grasp CSV cleanly: {exc}')
        self.grasp_log_handle = None
        self.grasp_log_writer = None
        if self.grasp_summary_path:
            summary = {
                'started_at': self.grasp_log_started_iso,
                'ended_at': ended,
                'duration_seconds': round(duration, 3),
                'samples_saved': self.grasp_log_samples,
                'sample_rate_target_hz': 10,
                'csv_file': os.path.basename(self.grasp_log_path) if self.grasp_log_path else None,
                'source_grasp_plan': 'grasp_plan.json',
                'poses_seen': sorted(self.grasp_log_pose_names),
                'data_kind': 'nominal digital-twin model poses; not physical servo feedback',
                'physical_servo_commands_sent_by_grasp_scan': False,
                'calibrated_object_hand_contact_verified': False
            }
            try:
                with open(self.grasp_summary_path, 'w', encoding='utf-8') as f:
                    json.dump(summary, f, indent=2)
                self.events.info(f'Grasp motion data saved: {self.grasp_log_path} and {self.grasp_summary_path}')
            except OSError as exc:
                self.events.error(f'Could not save grasp animation summary: {exc}')
        self.grasp_log_started_mono = None

    def grasp_animation_pose(self, now):
        if not self.grasp_candidates:
            return np.zeros(5, dtype=float), 'NO PLAN'
        # Each candidate is approached and released smoothly, then the next is shown.
        phase_seconds = 2.4
        cycle = phase_seconds * len(self.grasp_candidates)
        elapsed = max(0.0, now - self.grasp_started) % cycle
        idx = min(int(elapsed // phase_seconds), len(self.grasp_candidates) - 1)
        local = (elapsed - idx * phase_seconds) / phase_seconds
        target = np.asarray(self.grasp_candidates[idx]['flex_degrees'], dtype=float)
        opened = np.full(5, 8.0, dtype=float)
        if local < 0.5:
            u = local * 2.0
            eased = u * u * (3.0 - 2.0 * u)
            pose = opened + (target - opened) * eased
        else:
            u = (local - 0.5) * 2.0
            eased = u * u * (3.0 - 2.0 * u)
            pose = target + (opened - target) * eased
        return pose, self.grasp_candidates[idx]['name']

    def set_fullscreen(self, on):
        try:
            cv2.setWindowProperty(self.win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
        except cv2.error:
            pass
        self.fullscreen = on

    def change_camera(self, step):
        if self.cam_list:
            idxs = [c[0] for c in self.cam_list]
            cur = idxs.index(self.cam.index) if self.cam.index in idxs else 0
            new = idxs[(cur + step) % len(idxs)]
        else:
            new = (self.cam.index + step) % 6
        self.cam.restart(new)

    def toggle_serial(self):
        if self.link.state in ('CONNECTED', 'CONNECTING'):
            self.gate.disable('serial disconnected')
            self.link.disconnect()
        elif self.ports:
            self.gate.disable('new serial connection')
            self.link.connect(self.ports[self.port_sel]['device'], SerialLink.BAUDS[self.baud_sel])
        else:
            self.link.error = 'No serial ports found. Plug in the Arduino and press REFRESH PORTS.'
            self.events.warn(self.link.error)

    def handle_action(self, a):
        if isinstance(a, tuple):
            kind, arg = a
            if kind == 'mode':
                self.set_mode(arg)
            elif kind == 'view':
                self.viewer.reset_view() if arg == 'RESET' else self.viewer.set_view(arg)
            elif kind == 'vis':
                v = self.viewer
                if arg == 'labels':
                    v.show_labels = not v.show_labels
                elif arg == 'ghost':
                    v.show_ghost = not v.show_ghost
                elif arg == 'imu':
                    v.use_imu = not v.use_imu
                elif arg == 'workspace':
                    v.show_workspace = not v.show_workspace
                else:
                    v.vis[arg] = not v.vis[arg]
            elif kind == 'toggle':
                ui['collapsed'][arg] = not ui['collapsed'][arg]
            return
        if a == 'cam_prev':
            self.change_camera(-1)
        elif a == 'cam_next':
            self.change_camera(1)
        elif a == 'cam_scan' and not self.scanning:
            self.scanning = True
            threading.Thread(target=self._scan_thread, name='camera-scan', daemon=True).start()
        elif a == 'cam_toggle':
            self.cam.stop() if self.cam.status in ('RUNNING', 'OPENING', 'NO FRAMES') else self.cam.start()
        elif a == 'port_prev' and self.ports:
            self.port_sel = (self.port_sel - 1) % len(self.ports)
        elif a == 'port_next' and self.ports:
            self.port_sel = (self.port_sel + 1) % len(self.ports)
        elif a == 'port_refresh':
            self.refresh_ports()
        elif a == 'baud_next':
            self.baud_sel = (self.baud_sel + 1) % len(SerialLink.BAUDS)
        elif a == 'serial_toggle':
            self.toggle_serial()
        elif a == 'tx_toggle':
            self.gate.request_toggle(time.monotonic())
        elif a == 'export_csv':
            self._export('csv')
        elif a == 'export_log':
            self._export('log')
        elif a == 'clear_data':
            self.store.clear()
            self.events.info('telemetry history cleared')
        elif a == 'pose_next':
            ui['pose_source'] = POSE_SOURCES[(POSE_SOURCES.index(ui['pose_source']) + 1) % len(POSE_SOURCES)]

    # ---------------------------------------------------------------- state -> snapshot
    def build_snapshot(self, now):
        cam = self.cam.snapshot()
        dev = self.dev.snapshot()
        im = dev['imu']
        ages = {k: (now - t if t else INF_AGE) for k, t in dev['rx'].items()}
        ages['cam'] = now - cam['frame_t'] if cam['frame_t'] else INF_AGE
        link_ok = self.link.connected
        imu_ok = bool(im['ready']) and ages['IMU'] < STALE_IMU_S
        fsr_ok = link_ok and dev['fsr_raw'] is not None and ages['FSR'] < STALE_FSR_S
        servo = dev['servo']
        servo_ok = servo is not None and ages['SERVO'] < STALE_SERVO_S
        # tracking state
        if self.cam.status in ('FAILED',) or (self.cam.status == 'NO FRAMES'):
            ts_, tl = 'CAMERA FAILURE' if self.cam.status == 'FAILED' else 'NO FRAMES', 'bad'
        elif self.cam.status in ('STOPPED', 'OPENING'):
            ts_, tl = 'CAMERA ' + self.cam.status, 'off'
        elif not cam['backend_ok']:
            ts_, tl = 'TRACKING UNAVAILABLE', 'bad'
        elif cam['angles'] is None:
            ts_, tl = 'NO HAND YET', 'warn'
        else:
            age = now - cam['angles_t']
            ts_, tl = (('TRACKED', 'ok') if age < TRACK_OK_S else (f'LOST ({age:.1f}s)', 'warn') if age < TRACK_LOST_S
                       else (f'STALE ({age:.0f}s)', 'warn'))
        vision = [float(a) for a in cam['angles']] if cam['angles'] is not None else [None] * 5
        # FSR overlay model (per received sample)
        new_sample = dev['fsr_seq'] != self.last_fsr_seq
        self.last_fsr_seq = dev['fsr_seq']
        if fsr_ok:
            fsr_flex, fsr_state = self.fsr_model.update(dev['fsr_raw'], now, new_sample)
        else:
            fsr_flex, _ = self.fsr_model.update(0.0, now)
            fsr_state = 'NO DATA'
        fb_deg = (np.clip((np.asarray(servo, float) - SERVO_MIN) / (SERVO_MAX - SERVO_MIN) * 180.0, 0, 180) if servo else np.zeros(5))
        # target pose for the model, by source
        src = ui['pose_source']
        v_arr = np.array([a if a is not None else 0.0 for a in vision])
        if src == 'FEEDBACK':
            target = fb_deg if servo else self.pose
            dim_t = 0.0 if servo_ok else 0.45
        else:
            target = np.maximum(v_arr, fsr_flex * FSR_FINGER_WEIGHT) if (src == 'VISION+FSR' and fsr_ok) else v_arr
            dim_t = 0.45 if (tl == 'warn' and ts_ != 'NO HAND YET') else 0.0
        dt = 0.0 if self.last_t is None else float(np.clip(now - self.last_t, 0.0, 0.1))
        self.last_t = now
        a = 1.0 - math.exp(-dt / 0.06) if dt > 0 else 1.0
        self.pose = self.pose + (np.asarray(target, float) - self.pose) * a
        ao = 1.0 - math.exp(-dt / 0.08) if dt > 0 else 1.0
        for k in self.ori:
            self.ori[k] = wrap180(self.ori[k] + wrap180(im[k] - self.ori[k]) * ao)
        self.dim += (dim_t - self.dim) * (1.0 - math.exp(-dt / 0.25)) if dt > 0 else 0.0
        banners = []
        if src != 'FEEDBACK' and ts_ != 'TRACKED':
            banners.append(('NO TRACKING DATA YET' if ts_ == 'NO HAND YET' else f'TRACKING {ts_} - SHOWING LAST VALID POSE', tl if tl != 'off' else 'warn'))
        if src == 'FEEDBACK' and not servo_ok:
            banners.append(('NO SERVO FEEDBACK - POSE NOT UPDATED' if servo is None else 'SERVO FEEDBACK STALE', 'warn'))
        if src == 'VISION+FSR' and not fsr_ok:
            banners.append(('FSR NO DATA - NOT DRIVING OVERLAY', 'warn'))
        if self.viewer.use_imu and not imu_ok:
            banners.append(('IMU WAITING - ORIENTATION NEUTRAL' if not im['ready'] else 'IMU STALE - ORIENTATION FROZEN', 'warn'))
        tx = self.gate.status(now)
        lv = lambda ok, warn=False: 'ok' if ok else ('warn' if warn else 'bad')
        chips = [('CAM ' + (f"{cam['fps']:.0f}fps" if self.cam.status == 'RUNNING' else self.cam.status), 'ok' if self.cam.status == 'RUNNING' else ('bad' if self.cam.status in ('FAILED', 'NO FRAMES') else 'off')),
                 ('SERIAL ' + self.link.state, {'CONNECTED': 'ok', 'ERROR': 'bad', 'CONNECTING': 'warn'}.get(self.link.state, 'off')),
                 ('IMU', 'ok' if imu_ok else ('off' if not link_ok else 'warn')), ('FSR', 'ok' if fsr_ok else ('off' if not link_ok else 'warn')),
                 ('SERVO', 'ok' if servo_ok else ('off' if not link_ok else 'warn')),
                 ('TX ' + tx, {'DISABLED': 'off', 'CONFIRM': 'warn', 'ENABLED': 'bad', 'SUSPENDED': 'warn'}[tx])]
        plot_now = ui['pause_t'] if ui['paused'] else now
        sz = cam['size']
        return dict(now=now, plot_now=plot_now, store=self.store, app=self, chips=chips, ui_fps=self.ui_fps, draw_ms=self.draw_ms,
                    v_ms=self.viewer.stats['ms'], cam=cam, cam_status=self.cam.status, cam_error=self.cam.error, track_state=ts_,
                    track_level=tl, cam_list=self.cam_list, cam_index=self.cam.index, cam_res=f'{sz[0]}x{sz[1]}' if sz[0] else '',
                    scanning=self.scanning, ports=self.ports, port_sel=self.port_sel, baud=SerialLink.BAUDS[self.baud_sel],
                    serial_state=self.link.state, port_name=self.link.port_name, serial_error=self.link.error,
                    tx_status=tx, tx_count=self.link.tx_count, export_msg=self.export_msg, banners=banners, vision=vision,
                    tx_cmd=self.gate.last_cmd, model=self.pose.copy(), servo=servo, fb_deg=fb_deg, servo_age=ages['SERVO'],
                    dev=dev, ages=ages, events=self.events.recent(80), params=self.params, fsr_tare=self.fsr_model.tare)

    def render_view(self, w, h):
        R = euler_R(IMU_SIGN[0] * self.ori['roll'], IMU_SIGN[1] * self.ori['pitch'], IMU_SIGN[2] * self.ori['yaw']) if self.viewer.use_imu else None
        fb = None
        snap_servo = self.dev.snapshot()['servo']
        if snap_servo:
            fb = np.clip((np.asarray(snap_servo, float) - SERVO_MIN) / (SERVO_MAX - SERVO_MIN) * 180.0, 0, 180)
        flex = self.pose
        if ui['mode'] == 'GRASP_SCAN':
            now = time.monotonic()
            flex, pose_name = self.grasp_animation_pose(now)
            self.log_grasp_pose(flex, pose_name, now)
        return self.viewer.render(w, h, flex, fb, R, self.dim)

    # ---------------------------------------------------------------- input
    def on_mouse(self, event, x, y, flags, param):
        in_view = inside(ui['hand_rect'], (x, y)) and ui['mode'] in ('WORKBENCH', 'SHOWCASE')
        if event == cv2.EVENT_LBUTTONDOWN:
            for rect, action in reversed(ui['hits_prev']):
                if inside(rect, (x, y)):
                    self.handle_action(action)
                    return
            if in_view:
                self._drag.update(kind='orbit', last=(x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and in_view:
            self._drag.update(kind='pan', last=(x, y))
        elif event == cv2.EVENT_MOUSEMOVE and self._drag['kind']:
            dx, dy = x - self._drag['last'][0], y - self._drag['last'][1]
            self._drag['last'] = (x, y)
            if self._drag['kind'] == 'orbit':
                self.viewer.orbit(dx, dy)
            else:
                self.viewer.pan += (dx, dy)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self._drag['kind'] = None
        elif event == cv2.EVENT_MOUSEWHEEL and in_view:
            try:
                delta = cv2.getMouseWheelDelta(flags)
            except Exception:
                delta = 120 if flags > 0 else -120
            self.viewer.zoom = float(np.clip(self.viewer.zoom * (1.1 ** (delta / 120.0)), 0.4, 4.0))
        elif event == cv2.EVENT_LBUTTONDBLCLK and in_view:
            self.viewer.reset_view()

    def handle_key(self, key):
        """Returns False to quit."""
        if key in (ord('q'), 27):
            if ui['mode'] == 'GRASP_SCAN':
                self.set_mode('WORKBENCH')
                return True
            return False
        ch = chr(key) if 0 < key < 128 else ''
        if ch and ch in '123456':
            self.set_mode(MODES[int(ch) - 1])
        simple = {'v': lambda: self.viewer.next_view(), 'l': lambda: self.handle_action(('vis', 'labels')),
                  'g': lambda: self.handle_action(('vis', 'ghost')), 'i': lambda: self.handle_action(('vis', 'imu')),
                  'f': lambda: self.handle_action('pose_next'), 'w': self._next_window, 'p': self._toggle_pause,
                  'h': self._toggle_help, 'k': lambda: self.handle_action('cam_next'), 'c': lambda: self.handle_action('serial_toggle'),
                  's': lambda: self.handle_action('port_next'), 'r': lambda: self.handle_action('port_refresh'),
                  't': lambda: self.handle_action('tx_toggle'), 'e': lambda: self.handle_action('export_csv'),
                  'x': lambda: self.handle_action('export_log'), 'b': self._gyro_cal, 'z': self._zero_yaw, 'u': self._tare_fsr, 'j': self._next_kin_finger}
        if ch in simple:
            simple[ch]()
        return True

    def _next_kin_finger(self):
        ui['kin_finger'] = (ui['kin_finger'] + 1) % 5

    def _next_window(self):
        ui['window'] = WINDOWS[(WINDOWS.index(ui['window']) + 1) % len(WINDOWS)]

    def _toggle_pause(self):
        ui['paused'] = not ui['paused']
        ui['pause_t'] = time.monotonic()

    def _toggle_help(self):
        ui['help'] = not ui['help']

    def _gyro_cal(self):
        with self.dev.lock:
            self.dev.imu.start_gyro_cal()
        self.events.info('gyro bias calibration: hold the hand still')

    def _zero_yaw(self):
        with self.dev.lock:
            self.dev.imu.zero_yaw()

    def _tare_fsr(self):
        t, v = self.store.arrays('fsr.raw', time.monotonic(), 2.0)
        if len(v) < 5:
            self.events.warn('FSR tare rejected: not enough samples')
        elif float(v[-15:].max() - v[-15:].min()) < 0.15:
            self.fsr_model.set_tare(float(v[-15:].mean()))
            self.events.info(f'FSR tare = {self.fsr_model.tare:.3f} raw')
        else:
            self.events.warn('FSR tare rejected: value not steady')

    # ---------------------------------------------------------------- lifecycle
    def window_size(self):
        try:
            _, _, w, h = cv2.getWindowImageRect(self.win)
            if w >= 200 and h >= 200:
                return int(np.clip(w, 960, 3840)), int(np.clip(h, 540, 2160))
        except cv2.error:
            pass
        return 1360, 770

    def start(self):
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, 1360, 770)
        cv2.setMouseCallback(self.win, self.on_mouse)
        if not getattr(self.args, 'no_camera', False):
            self.cam.start()
        if getattr(self.args, 'port', None) and self.ports and self.ports[self.port_sel]['device'].upper() == self.args.port.upper():
            self.toggle_serial()

    def close(self):
        self.finish_grasp_logging()
        self.gate.disable('shutting down')
        self.cam.stop()
        self.link.disconnect()

    def run(self):
        self.start()
        last = time.perf_counter()
        try:
            while True:
                t_loop = time.perf_counter()
                now = time.monotonic()
                W, H = self.window_size()
                snap = self.build_snapshot(now)
                if now - self.last_age_t >= 0.1:
                    self.last_age_t = now
                    if snap['ages']['cam'] < INF_AGE:
                        self.store.add('age.camera', snap['ages']['cam'], now)
                    if snap['ages']['ANY'] < INF_AGE:
                        self.store.add('age.serial', snap['ages']['ANY'], now)
                t_d = time.perf_counter()
                canvas = draw_ui(W, H, snap, self.viewer, self.render_view)
                ui['hits_prev'] = ui['hits']
                self.draw_ms = 0.9 * self.draw_ms + 0.1 * (time.perf_counter() - t_d) * 1000.0
                cv2.imshow(self.win, canvas)
                self.ui_fps = 0.9 * self.ui_fps + 0.1 / max(time.perf_counter() - last, 1e-3)
                last = time.perf_counter()
                key = cv2.waitKey(max(1, int(16 - (time.perf_counter() - t_loop) * 1000))) & 0xFF
                if key != 255 and not self.handle_key(key):
                    break
        finally:
            self.close()
            cv2.destroyAllWindows()
            print('\nIBPAS VISION X stopped.')


# ============================================================ SELF-TEST  (python ibpas_vision_x.py --selftest)
class _FakePort:
    def __init__(self, chunks):
        self.chunks, self.written, self.closed = list(chunks), [], False
        self.in_waiting = 0

    def read(self, n):
        time.sleep(0.005)
        return self.chunks.pop(0) if self.chunks else b''

    def write(self, b):
        self.written.append(b)

    def close(self):
        self.closed = True


class _FakeCap:
    def __init__(self, ok=True):
        self.ok, self.released = ok, False

    def isOpened(self):
        return self.ok

    def read(self):
        time.sleep(0.01)
        return True, np.full((480, 640, 3), 80, np.uint8)

    def release(self):
        self.released = True


class _Pt:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _FakeBackend:
    class _LM:
        landmark = [_Pt(0.01 * i, 0.02 * (i % 4), 0.0) for i in range(21)]

    def process(self, rgb):
        return self._LM(), 'LEFT', 97.0

    def draw(self, frame, lm):
        pass

    def close(self):
        pass


def run_selftest():
    import types
    import tempfile
    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, True, ''))
            print(f'  PASS  {name}')
        except Exception as e:                                     # noqa: BLE001
            import traceback
            results.append((name, False, f'{type(e).__name__}: {e}'))
            print(f'  FAIL  {name}: {type(e).__name__}: {e}')
            traceback.print_exc()

    ns = types.SimpleNamespace(cam=0, port=None, baud=115200, hand_params=None, export_dir=tempfile.mkdtemp(), quiet=True,
                               mode='WORKBENCH', no_camera=True)
    print(f'{APP_NAME} v{VERSION} self-test')

    def t_syntax():
        src = open(__file__, encoding='utf-8').read()
        compile(src, __file__, 'exec')

    def t_params():
        P = HandParams()
        assert 'NOMINAL' in P.calibration_status
        p = os.path.join(ns.export_dir, 'hp.json')
        json.dump({'palm_width': 80.0, 'finger_x': [-28, -9, 9, 27]}, open(p, 'w'))
        P2 = HandParams.from_json(p)
        assert P2.palm_width == 80.0 and P2.finger_x == (-28, -9, 9, 27)
        json.dump({'bogus': 1}, open(p, 'w'))
        try:
            HandParams.from_json(p)
        except ValueError:
            return
        raise AssertionError('unknown parameter accepted')

    def t_geometry():
        v = Viewer3D(HandParams())
        names = {p.group for p in v.asm.parts}
        assert {g for _, g in GROUPS if g != 'axes'} <= names | {'tendons'}, names
        assert len(v.asm.parts) > 60 and len(v.asm.tendons) == 5 and v.asm.axes
        for p in v.asm.parts:
            assert np.isfinite(p.mesh.v).all() and p.mesh.f.max() < len(p.mesh.v) and np.isfinite(p.mesh.n).all(), p.name
        t0, t1 = v.tip_positions([0] * 5), v.tip_positions([110] * 5)
        for k in FINGER_KEYS:
            assert t1[k][2] < t0[k][2] - 5 and t1[k][1] < t0[k][1], f'{k} tip did not flex toward palm'
        img = v.render(640, 480, [0] * 5)
        assert img.shape == (480, 640, 3) and img.std() > 5
        drawn_all = v.stats['drawn']
        v.vis['actuators'] = False
        v.vis['phalanges'] = False
        v.render(640, 480, [0] * 5)
        assert v.stats['drawn'] < drawn_all
        v.show_ghost = v.show_labels = True
        v.vis['axes'] = True
        v.render(640, 480, [30] * 5, feedback_flex=[40] * 5, R_imu=euler_R(10, 20, 30))

    def t_kinematics():
        P = HandParams()
        for f in range(5):
            base, a, _ = chain_params(P, f)
            F0 = forward_kinematics(P, [0] * 5)
            tip0 = F0[f'{FINGER_KEYS[f]}_tip'][:3, 3]
            # straight finger: tip = base origin + sum(a) along the finger axis
            axis = (base @ np.array([1.0, 0, 0, 0]))[:3]
            assert np.allclose(tip0, base[:3, 3] + sum(a) * axis, atol=1e-6), f'{f}: straight chain mismatch'
            # DH product reproduces the planar tip for any flexion
            for fl in (0, 40, 90, 150, 180):
                q, _ = joint_angles(P, f, fl)
                L = base.copy()
                for i in range(3):
                    L = L @ rot_z(q[i]) @ trans(a[i], 0, 0)
                px, py = tip_planar(P, f, fl)
                loc = np.linalg.inv(base) @ np.append(L[:3, 3], 1.0)
                assert abs(loc[0] - px) < 1e-6 and abs(loc[1] - py) < 1e-6, f'{f} flex {fl}: DH vs planar mismatch'
                Fk = forward_kinematics(P, [fl] * 5)
                assert np.allclose(Fk[f'{FINGER_KEYS[f]}_tip'][:3, 3], L[:3, 3], atol=1e-6), 'mesh-frame FK differs from DH FK'
            q, lim = joint_angles(P, f, 180)
            assert any(not l for l in lim) and all(lo - 1e-9 <= v <= hi + 1e-9 for v, (lo, hi) in zip(q, JOINT_LIMITS['thumb' if f == 0 else 'finger']))
        q, _ = joint_angles(P, 2, 100)
        assert abs(q[2] - P.dip_pip_ratio * q[1]) < 1e-9, 'DIP coupling broken'
        J, dtip = jacobian_planar(P, 2, 70)
        eps = 1e-4
        num = [(np.array(tip_planar(P, 2, 70 + eps)) - np.array(tip_planar(P, 2, 70 - eps))) / (2 * eps)][0]
        assert np.allclose(dtip, num, atol=1e-3), (dtip, num)
        for f in (1, 2, 3, 4):
            target = math.hypot(*tip_planar(P, f, 77.0))
            sol = solve_flexion_for_reach(P, f, target)
            assert sol is not None and abs(sol - 77.0) < 0.01, (f, sol)
        assert solve_flexion_for_reach(P, 2, 1000.0) is None
        t0, t1 = Viewer3D(P).tip_positions([0] * 5), Viewer3D(P).tip_positions([120] * 5)
        assert all(t1[k][2] < t0[k][2] for k in FINGER_KEYS)

    def t_stl():
        import struct
        d = tempfile.mkdtemp()
        cube = Mesh_cube = make_box(20, 40, 12)
        tris = []
        for fcs in cube.f:
            a, b, c_, d_ = fcs
            tris += [(a, b, c_), (a, c_, d_)]
        with open(os.path.join(d, 'cube.stl'), 'wb') as fh:
            fh.write(b'\0' * 80 + struct.pack('<I', len(tris)))
            for t_ in tris:
                fh.write(struct.pack('<12fH', 0, 0, 0, *cube.v[t_[0]], *cube.v[t_[1]], *cube.v[t_[2]], 0))
        open(os.path.join(d, 'cube_ascii.stl'), 'w').write('solid x\n' + ''.join(
            'facet normal 0 0 0\nouter loop\n' + ''.join('vertex %f %f %f\n' % tuple(cube.v[i]) for i in t_) + 'endloop\nendfacet\n' for t_ in tris) + 'endsolid x\n')
        v, f = load_stl(os.path.join(d, 'cube.stl'))
        v2, f2 = load_stl(os.path.join(d, 'cube_ascii.stl'))
        assert len(v) == 8 and len(f) == 12 and len(v2) == 8 and len(f2) == 12
        json.dump({'parts': {'palm dorsal plate': {'file': 'cube.stl', 'scale': 1.0, 'offset': [0, 40, 14]}, 'no such part': {'file': 'cube.stl'}}},
                  open(os.path.join(d, 'map.json'), 'w'))
        viewer = Viewer3D(HandParams())
        rep = apply_cad_map(viewer.asm, os.path.join(d, 'map.json'))
        assert any('replaced' in r for r in rep) and any('ignored' in r for r in rep), rep
        img = viewer.render(480, 360, [0] * 5)
        assert img.shape == (360, 480, 3) and viewer.stats['drawn'] > 100
        try:
            open(os.path.join(d, 'bad.stl'), 'wb').write(b'garbage' * 20)
            load_stl(os.path.join(d, 'bad.stl'))
            raise AssertionError('garbage STL accepted')
        except ValueError:
            pass

    def t_parser():
        assert parse_line('FSR:2.5').values['raw'] == 2.5
        assert parse_line('FSR:abc').kind == 'MALFORMED' and parse_line('FSR:nan').kind == 'MALFORMED'
        assert parse_line('SERVO,1,2,3,4,5').values['pwm'] == [1, 2, 3, 4, 5]
        assert parse_line('SERVO,1,2,3').kind == 'MALFORMED'
        f = parse_line('IMU,1000,0.1,0.2,9.8,1,2,3,4,5')
        assert f.kind == 'IMU' and f.values['ts'] == 1000 and f.values['roll'] == 5
        assert parse_line('IMU,1,2,3').kind == 'MALFORMED' and parse_line('IMU,1,0,0,inf,0,0,0,0,0').kind == 'MALFORMED'
        assert parse_line('IMU,READ_ERROR').kind == 'IMU_ERR' and parse_line('READY').kind == 'READY'
        assert parse_line('MODE,AUTO').kind == 'MODE' and parse_line('hello').kind == 'UNKNOWN' and parse_line('  ') is None
        lb = LineBuffer()
        out = lb.feed(b'FSR:1') + lb.feed(b'.5\r\nSERVO,1,2') + lb.feed(b',3,4,5\nREA') + lb.feed(b'DY\n')
        assert out == ['FSR:1.5', 'SERVO,1,2,3,4,5', 'READY'], out
        lb.feed(b'x' * 5000)
        assert lb.overflows == 1 and len(lb.buf) == 0

    def t_plot_keys():
        for p in PLOTS:
            assert p['series'], p['key']
            for key, _, _ in p['series']:
                assert key in CHANNELS, f'plot {p["key"]}: unknown channel {key}'
        assert {p['key'] for p in PLOTS} >= {'targets', 'fsr', 'accel', 'gyro', 'servo', 'age'}
        s = TelemetryStore(maxlen=50)
        for i in range(120):
            s.add('fsr.raw', i, t_mono=100.0 + i)
        assert s.count('fsr.raw') == 50, 'history not bounded'
        try:
            s.add('nope', 1)
            raise AssertionError('unknown channel accepted')
        except KeyError:
            pass
        s.add('fsr.raw', float('nan'))
        assert s.count('fsr.raw') == 50, 'NaN stored'

    def t_init_order():
        app = App(ns)
        assert app.gate.enabled is False and app.gate.status(time.monotonic()) == 'DISABLED'
        assert not any(th.name in ('serial-link', 'camera-worker') for th in threading.enumerate())
        assert app.cam.on_frame == app._on_frame and app.gate.link is app.link and app.viewer.P is app.params
        snap = app.build_snapshot(time.monotonic())
        assert snap['tx_status'] == 'DISABLED' and snap['dev']['fsr_raw'] is None and snap['vision'] == [None] * 5

    def t_serial_thread():
        text = b'READY\r\nFSR:3.25\nSERVO,110,120,130,140,150\nIMU,100,0.1,0.2,9.7,1,2,3,4,5\nFSR:x\ngarbage\n'
        chunks = [text[i:i + 7] for i in range(0, len(text), 7)]
        port = _FakePort(chunks)
        app = App(ns, port_factory=lambda p, b: port, settle_s=0.05)
        assert app.link.connect('COM_TEST', 115200)
        t0 = time.time()
        while app.dev.counts['lines'] < 7 and time.time() - t0 < 3:
            time.sleep(0.02)
        snap = app.dev.snapshot()
        assert snap['fsr_raw'] == 3.25 and snap['servo'] == [110, 120, 130, 140, 150] and snap['imu']['ready']
        assert snap['counts']['MALFORMED'] == 1 and snap['counts']['UNKNOWN'] == 1, snap['counts']
        assert app.store.latest('fsr.raw')[1] == 3.25 and app.store.count('servo.2') == 1
        assert b'HELLO\n' in port.written
        th = app.link._thread
        app.link.disconnect()
        assert not th.is_alive() and port.closed and app.link.state == 'DISCONNECTED'
        bad = App(ns, port_factory=lambda p, b: (_ for _ in ()).throw(PermissionError('Access is denied.')), settle_s=0.0)
        bad.link.connect('COM9', 115200)
        bad.link._thread.join(2)
        assert bad.link.state == 'ERROR' and 'busy' in bad.link.error.lower(), bad.link.error

    def t_camera_thread():
        app = App(ns, capture_factory=lambda i: _FakeCap(), backend_factory=_FakeBackend)
        got = []
        app.cam.on_frame = lambda tr, an, now: got.append(tr)
        assert app.cam.start(0)
        t0 = time.time()
        while len(got) < 5 and time.time() - t0 < 3:
            time.sleep(0.02)
        s = app.cam.snapshot()
        assert s['tracked'] and s['angles'] is not None and s['size'] == (640, 480) and s['fps'] > 0
        assert app.store.count('target.index') >= 3
        th = app.cam._thread
        app.cam.stop()
        assert not th.is_alive() and app.cam.status == 'STOPPED'
        app2 = App(ns, capture_factory=lambda i: _FakeCap(False), backend_factory=_FakeBackend)
        app2.cam.start(3)
        app2.cam._thread.join(2)
        assert app2.cam.status == 'FAILED' and 'could not be opened' in app2.cam.error

    def t_gate():
        port = _FakePort([])
        app = App(ns, port_factory=lambda p, b: port, settle_s=0.0)
        app.link.connect('COMX', 115200)
        t0 = time.time()
        while not app.link.connected and time.time() - t0 < 2:
            time.sleep(0.01)
        g, ang, now = app.gate, [10, 20, 30, 40, 50], 1000.0
        port.written.clear()
        assert g.update(True, ang, now) is False and not port.written, 'sent while disabled'
        g.request_toggle(now)
        assert g.enabled is False and g.status(now) == 'CONFIRM'
        g.request_toggle(now + 1)
        assert g.enabled and g.status(now + 1) == 'SUSPENDED'
        assert g.update(True, ang, now + 2) is False                 # resume delay
        assert g.update(True, ang, now + 2.6) is True and port.written[-1] == b'ANGLES,10,20,30,40,50\n'
        n = len(port.written)
        assert g.update(False, None, now + 3) is False and g.suspended and len(port.written) == n, 'sent during tracking loss'
        assert g.update(True, ang, now + 3.1) is False
        assert g.update(True, ang, now + 3.7) is True
        g.disable('test')
        assert g.status(now + 4) == 'DISABLED'
        app.link.disconnect()

    def t_export():
        app = App(ns)
        app.store.add('fsr.raw', 1.5)
        app.store.add('target.index', 42.0)
        app.events.info('hello')
        app._export('csv')
        app._export('log')
        files = os.listdir(ns.export_dir)
        tel = next(f for f in files if f.startswith('ibpas_telemetry'))
        rows = list(csv.reader(open(os.path.join(ns.export_dir, tel), encoding='utf-8')))
        assert rows[0] == ['wall_time_iso', 'monotonic_s', 'channel', 'value', 'unit', 'source'], rows[0]
        r = {x[2]: x for x in rows[1:]}
        assert r['fsr.raw'][4] == 'raw' and 'uncalibrated' in r['fsr.raw'][5] and r['target.index'][4] == 'deg'
        ev = next(f for f in files if f.startswith('ibpas_events'))
        assert 'hello' in open(os.path.join(ns.export_dir, ev), encoding='utf-8').read()

    def t_render():
        app = App(ns)
        app.store.add('fsr.raw', 2.0)
        for size in ((1366, 768), (1920, 1080), (2560, 1440)):
            for mode in MODES:
                ui['mode'] = mode
                snap = app.build_snapshot(time.monotonic())
                img = draw_ui(size[0], size[1], snap, app.viewer, app.render_view)
                assert img.shape == (size[1], size[0], 3)
        ui['mode'] = 'WORKBENCH'

    def t_shutdown():
        time.sleep(0.2)
        left = [t.name for t in threading.enumerate() if t.name in ('serial-link', 'camera-worker', 'camera-scan')]
        assert not left, f'threads still alive: {left}'

    for name, fn in [('syntax', t_syntax), ('hand parameters', t_params), ('geometry generation + rendering', t_geometry),
                     ('DH kinematics (FK, coupling, limits, Jacobian, IK)', t_kinematics), ('STL import + CAD map', t_stl), ('serial parsing + line buffering', t_parser), ('plot keys + bounded store', t_plot_keys),
                     ('initialization order', t_init_order), ('serial thread + error mapping + shutdown', t_serial_thread),
                     ('camera thread + failure + shutdown', t_camera_thread), ('TX gate (default off, suspend on loss)', t_gate),
                     ('CSV / event-log export', t_export), ('UI render smoke (3 sizes x 4 modes)', t_render),
                     ('no leftover threads', t_shutdown)]:
        check(name, fn)
    bad = [r for r in results if not r[1]]
    print(f'\n{len(results) - len(bad)}/{len(results)} passed')
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=f'{APP_NAME} v{VERSION}')
    ap.add_argument('--cam', type=int, default=0, help='initial camera index')
    ap.add_argument('--no-camera', action='store_true', help='do not start the camera automatically')
    ap.add_argument('--port', default=None, help='serial port to pre-select and connect (e.g. COM5); TX still starts DISABLED')
    ap.add_argument('--baud', type=int, default=115200, choices=SerialLink.BAUDS)
    ap.add_argument('--hand-params', default=None, help='JSON file overriding nominal HandParams')
    ap.add_argument('--export-dir', default=None, help='folder for CSV exports (default ./exports)')
    ap.add_argument('--mode', choices=MODES, default='WORKBENCH')
    ap.add_argument('--cad-map', default=None, help='JSON mapping part names to STL files exported from your CAD tool')
    ap.add_argument('--selftest', action='store_true', help='run headless self-tests and exit')
    ap.add_argument('--no-hello', action='store_true', help='do not send the HELLO handshake after connecting')
    args = ap.parse_args(argv)
    if args.selftest:
        return run_selftest()
    app = App(args)
    app.link.send_hello = not args.no_hello
    app.events.info(f'{APP_NAME} v{VERSION} started - TX is DISABLED until you arm it')
    app.run()
    return 0


if __name__ == '__main__':
    sys.exit(main())

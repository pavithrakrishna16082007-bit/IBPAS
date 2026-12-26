#!/usr/bin/env python3
"""
IBPAS PLATFORM  (v1.0)  -  serial/data gateway + local data service + mobile web dashboard + SMS alerts
                           + future-EMG adapter, wrapped around the IBPAS VISION X desktop dashboard.

Run:   python ibpas_platform.py                 desktop dashboard + local web service (127.0.0.1)
       python ibpas_platform.py --headless      gateway + web service only (no window)
       python ibpas_platform.py --selftest      headless tests of every component
SINGLE-FILE BUILD: the IBPAS VISION X desktop dashboard (camera, serial link, TX gate, CAD-style 3D twin) is included below,
so this one file is all you need. Extra options: --selftest-vision, --list-parts.

DATA FLOW (one process, ONE owner of the Arduino serial port: SerialLink)

   Arduino --USB serial--> SerialLink thread --parse--> DeviceState --> TelemetryStore ---+--> desktop UI
      ^                                                                                   +--> DataService (SQLite, async)
      |                                                                                   +--> FaultMonitor --> AlertBus --> SmsService
      +---- SerialLink.send_line <--- CommandBroker.write()  <--- allowlist + safety guard + mode arbitration
                                          ^            ^
                          vision (CommandGate)     mobile web API (authenticated, CSRF, TTL, ramp, watchdog)

WHAT IS VERIFIED vs ASSUMED (from the code that has been shared; true_hand.py and the firmware were not available)
  Python -> Arduino (seen in code):  HELLO     ANGLES,<t>,<i>,<m>,<r>,<p>      (integers 0..180)
  Arduino -> Python (seen in code):  READY  FSR:<f>  SERVO,<5 values>  IMU,<10 fields>  IMU,READ_ERROR  MODE,<text>
  NOT verified: whether the firmware accepts MODE,CAM / MODE,IMU as commands, whether it acknowledges commands, whether
  it has its own limits/timeouts, and the real meaning/units of FSR, IMU and SERVO values. Therefore:
    * only HELLO and ANGLES are on the command allowlist (MODE,* stays blocked unless you set allow_mode_commands)
    * "Stop" is a SOFTWARE HOLD: the gateway stops sending. It does not cut servo power and is NOT an emergency stop.
    * a command is never reported "confirmed"; the best state is OBSERVED = servo feedback changed after the command.

Research prototype. Not clinically validated. Test with the hand UNLOADED and clear of people before any other use.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import sys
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
        th = self._thread
        if th and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=3.0)
        if self.status != 'FAILED':
            self.status = 'STOPPED'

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
                cap.release()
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
    palm_width: float = 84.0
    palm_length: float = 90.0            # wrist plane -> knuckle line
    palm_thickness: float = 30.0
    knuckle_bar_radius: float = 4.0
    # fingers index..pinky: lateral position on the knuckle line, knuckle height offset
    finger_x: tuple = (-33.0, -11.0, 11.0, 31.0)
    finger_y_offset: tuple = (-1.0, 2.0, 0.0, -6.0)
    finger_lengths: tuple = ((46.0, 36.0, 30.0), (49.0, 39.0, 31.0), (45.0, 36.0, 29.0), (36.0, 29.0, 26.0))
    finger_half_width: tuple = (9.0, 9.5, 9.0, 8.0)
    finger_half_thickness: float = 7.5
    joint_gap: float = 1.2
    pin_radius: float = 2.3
    # kinematic model (NOMINAL): one camera flexion value f (0..180) is distributed over the joints
    finger_mcp_share: float = 0.40                # q_MCP = share * f
    finger_pip_share: float = 0.36                # q_PIP = share * f
    dip_pip_ratio: float = 2.0 / 3.0              # q_DIP = ratio * q_PIP (tendon coupling)
    finger_abduction_deg: tuple = (-4.0, 0.0, 3.0, 7.0)   # fixed MCP ab/ad (not estimated by vision)
    # thumb (3 links; CMC with opposition)
    thumb_base: tuple = (-38.0, 36.0, -2.0)
    thumb_splay_deg: float = 28.0
    thumb_opposition_deg: float = 32.0
    thumb_lengths: tuple = (36.0, 32.0, 27.0)
    thumb_half_width: float = 11.0
    thumb_shares: tuple = (0.25, 0.40, 0.35)      # CMC flex, MCP, IP shares of f
    # wrist coupling + forearm + actuators
    wrist_radius: float = 24.0
    wrist_length: float = 10.0
    wrist_bolt_count: int = 6
    wrist_bolt_radius: float = 2.0
    forearm_length: float = 150.0
    forearm_rx: float = 32.0
    forearm_rz: float = 28.0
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


# ---- extra primitives for the CAD look -------------------------------------------------
def make_dome(rx, rz, height, sides=12):
    """Rounded fingertip cap along +Y (open at the base, which sits on the link)."""
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    levels = [(0.0, 1.0), (0.40, 0.94), (0.72, 0.78), (0.92, 0.48)]
    ring = lambda yf, rs: np.stack([rx * rs * np.cos(ang), np.full(sides, height * yf), rz * rs * np.sin(ang)], axis=1)
    verts = np.vstack([ring(y, r) for y, r in levels] + [[[0.0, height, 0.0]]])
    faces = []
    for k in range(len(levels) - 1):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((k * sides + i, k * sides + j, (k + 1) * sides + j, (k + 1) * sides + i))
    last = (len(levels) - 1) * sides
    faces += [(last + i, last + (i + 1) % sides, len(verts) - 1) for i in range(sides)]
    return Mesh(verts, faces)


def make_gear(r_out, r_in, teeth, thickness):
    """Spur gear, axis along +Y (y = 0..thickness). Non-convex, so the winding is oriented explicitly."""
    pitch = 2 * math.pi / teeth
    pts = []
    for t in range(teeth):
        for frac, r in ((0.0, r_in), (0.20, r_out), (0.50, r_out), (0.70, r_in)):
            a = (t + frac) * pitch
            pts.append((r * math.cos(a), r * math.sin(a)))
    n = len(pts)
    v = np.array([(x, 0.0, z) for x, z in pts] + [(x, thickness, z) for x, z in pts] + [(0.0, 0.0, 0.0), (0.0, thickness, 0.0)])
    tris, want = [], []
    for i in range(n):
        j = (i + 1) % n
        for tri in ((i, j, n + j), (i, n + j, n + i)):
            tris.append(tri)
            want.append('side')
        tris.append((2 * n, j, i))
        want.append('bot')
        tris.append((2 * n + 1, n + i, n + j))
        want.append('top')
    out = []
    for tri, w in zip(tris, want):
        a, b, c = v[list(tri)]
        nrm = np.cross(b - a, c - a)
        cen = (a + b + c) / 3
        d = {'bot': np.array([0, -1.0, 0]), 'top': np.array([0, 1.0, 0]), 'side': np.array([cen[0], 0.0, cen[2]])}[w]
        out.append(tri if float(nrm @ d) >= 0 else (tri[0], tri[2], tri[1]))
    return mesh_from_triangles(v, out)


def catmull_rom(pts, n=4):
    pts = np.asarray(pts, float)
    P = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1])
    return np.array(out)


# ---- materials (BGR), modelled on a brushed-aluminium / gunmetal / black-anodised assembly --------
COL = dict(alu=(212, 212, 216), alu_dark=(166, 168, 174), gun=(126, 128, 136), black=(34, 34, 38), white=(240, 240, 244),
           steel=(188, 190, 196), pin=(64, 66, 74), bearing=(48, 48, 54), cable=(150, 152, 158), shell=(150, 154, 164),
           servo=(70, 66, 62), horn=(225, 225, 228), window=(52, 52, 58))


def build_assembly(P: HandParams) -> Assembly:
    """Open, tendon-driven hand modelled on a reference CAD design: slender 3-link fingers with double-lug hinges,
    skeletal palm (side plates, cross rails, gusset), black motors, meshing spur gears at the wrist, steel cables.
    NOMINAL procedural geometry - proportions follow the reference, dimensions are not measured from a real part."""
    A = Assembly()

    def add(name, group, mesh, frame, offset, color, **kw):
        A.parts.append(Part(name, group, mesh, frame, offset, color, **kw))

    W, Lk, T = P.palm_width, P.palm_length, P.palm_thickness
    hz = T / 2
    # ---------------- palm: skeletal frame ----------------
    zf, zb = -hz + 1.8, hz - 1.8
    for z_ in (zf, zb):
        add('pinky-side plate', 'palm', make_box(9, Lk * 0.88, 3.6), 'palm', trans(W / 2 + 2, Lk * 0.46, z_), COL['alu'])
        add('thumb-side gusset plate', 'palm', make_box(16, Lk * 1.02, 3.6), 'palm', trans(-16, Lk * 0.52, z_) @ rot_z(34), COL['alu'])
        add('thumb-side upper plate', 'palm', make_box(9, 30, 3.6), 'palm', trans(-W / 2 - 2, Lk - 16, z_), COL['alu'])
    for yy in (Lk * 0.30, Lk * 0.62):
        add('plate window', 'palm', make_box(5, 15, 0.5), 'palm', trans(W / 2 + 2, yy, zf - 1.9), COL['window'], metal=False, edges=False)
    for yy in (Lk * 0.18, Lk * 0.5, Lk * 0.8):
        add('plate spacer', 'palm', make_box(6, 6, T - 6), 'palm', trans(W / 2 + 2, yy, 0), COL['alu_dark'])
    for t_ in (0.25, 0.62, 0.9):
        add('plate spacer', 'palm', make_box(6, 6, T - 6), 'palm', trans(-16 - 24 * (t_ - 0.5) * 1.0, Lk * (0.52 + (0.5 - t_) * 0.8), 0), COL['alu_dark'])
    add('knuckle rail upper', 'palm', make_box(W + 8, 8.0, T - 6), 'palm', trans(0, Lk - 4.5, 0), COL['alu_dark'])
    add('knuckle rail lower', 'palm', make_box(W + 4, 8.0, T - 8), 'palm', trans(0, Lk - 19, 0), COL['alu'])
    add('mid cross brace', 'palm', make_box(W - 8, 4.0, 14), 'palm', trans(0, Lk * 0.58, 4), COL['alu'])
    add('knuckle bar', 'pins', make_prism(W + 12, P.knuckle_bar_radius, P.knuckle_bar_radius, P.knuckle_bar_radius,
                                           P.knuckle_bar_radius, 12), 'palm', trans(-(W + 12) / 2, Lk, 0) @ rot_z(-90), COL['steel'], edges=False)
    for sx in (-1, 1):
        for yy in (Lk - 3.5, Lk - 18):
            for k in (-1, 1):
                add('rail bolt', 'fasteners', make_prism(2.2, 2.0, 2.0, 2.0, 2.0, 6), 'palm',
                    trans(sx * (W / 2 - 6), yy, k * (T - 8) / 2 - (1 if k < 0 else -1) * 0) @ rot_x(-90 if k < 0 else 90), COL['black'], edges=False)
    # ---------------- black motors with cap + shaft ----------------
    mp_ = trans(W * 0.13, Lk * 0.46, 0)
    add('palm motor', 'actuators', make_box(35, 43, 32), 'palm', mp_, COL['black'], metal=False)
    add('palm motor cap', 'actuators', make_prism(1.6, 11, 11, 11, 11, 16), 'palm', mp_ @ trans(0, 0, -16) @ rot_x(-90), COL['gun'], edges=False)
    add('palm motor shaft', 'actuators', make_prism(12, 3.0, 3.0, 3.0, 3.0, 10), 'palm', mp_ @ trans(0, 21.5, 0), COL['steel'], edges=False)
    mt_ = trans(-W * 0.44, Lk * 0.40, 0) @ rot_z(30)
    add('thumb motor', 'actuators', make_box(30, 42, 32), 'palm', mt_, COL['black'], metal=False)
    add('thumb motor cap', 'actuators', make_prism(1.6, 10, 10, 10, 10, 16), 'palm', mt_ @ trans(0, 0, -16) @ rot_x(-90), COL['gun'], edges=False)
    add('thumb motor shaft', 'actuators', make_prism(12, 3.0, 3.0, 3.0, 3.0, 10), 'palm', mt_ @ trans(0, 21.5, 0), COL['steel'], edges=False)
    # ---------------- meshing spur gears at the wrist ----------------
    gears = [(W * 0.09, Lk * 0.27, 15.6, 13.6, 16), (-W * 0.14, Lk * 0.09, 13.2, 11.2, 14)]
    for gx, gy, ro, ri, nt in gears:
        th = 6.0
        base = trans(gx, gy, -hz + 2 + th / 2) @ rot_x(-90)
        add('spur gear', 'actuators', make_gear(ro, ri, nt, th), 'palm', base, COL['alu_dark'], edges=False)
        add('gear hub', 'pins', make_prism(th + 3.0, 3.6, 3.6, 3.6, 3.6, 10), 'palm', trans(gx, gy, -hz + 2 + th / 2 + 1.5) @ rot_x(-90), COL['steel'], edges=False)
        for h in range(5):
            a = 2 * math.pi * h / 5
            rr = (ri + 3.6) * 0.5 + 1.2
            add('gear hole', 'actuators', make_prism(0.4, 2.3, 2.3, 2.3, 2.3, 8), 'palm',
                trans(gx + rr * math.cos(a), gy + rr * math.sin(a), -hz + 2 - th / 2 - 0.1) @ rot_x(-90), COL['window'], metal=False, edges=False)
    # ---------------- wrist block, pulley and coupling ----------------
    wl, wr = P.wrist_length, P.wrist_radius
    add('wrist block', 'wrist', make_box(W * 0.48, 22, T), 'forearm', trans(0, -3, 0), COL['black'], metal=False)
    add('wrist pulley', 'wrist', make_prism(7, 15, 15, 15, 15, 20), 'forearm', trans(W * 0.28, -10, -6 + 3.5) @ rot_x(-90), COL['steel'], edges=False)
    add('wrist pulley hub', 'wrist', make_prism(9, 5, 5, 5, 5, 12), 'forearm', trans(W * 0.28, -10, -6 + 4.5) @ rot_x(-90), COL['gun'], edges=False)
    add('wrist ring', 'wrist', make_prism(wl, wr, wr * 0.85, wr, wr * 0.85, 16), 'forearm', trans(0, -14 - wl, 0), COL['gun'])
    add('wrist flange', 'wrist', make_prism(3.0, wr + 5, (wr + 5) * 0.85, wr + 5, (wr + 5) * 0.85, 16), 'forearm', trans(0, -17 - wl, 0), COL['alu'])
    for i in range(P.wrist_bolt_count):
        a = 2 * math.pi * i / P.wrist_bolt_count
        add('wrist bolt', 'fasteners', make_prism(3.0, P.wrist_bolt_radius, P.wrist_bolt_radius, P.wrist_bolt_radius, P.wrist_bolt_radius, 6),
            'forearm', trans((wr + 2.6) * math.cos(a), -14 - wl - 0.2, (wr + 2.6) * 0.85 * math.sin(a)), COL['black'], edges=False)
    fl = P.forearm_length
    add('forearm shell', 'forearm', make_prism(fl, P.forearm_rx, P.forearm_rz, P.forearm_rx * 0.9, P.forearm_rz * 0.9, 14),
        'forearm', trans(0, -17 - wl - 3 - fl, 0), COL['shell'], wire=True)
    sx_, sy_, sz_ = P.servo_size
    for i in range(5):
        x = -24.0 + 12.0 * i
        z = 9.0 if i % 2 == 0 else -9.0
        yc = -17 - wl - 3 - 42.0 - (10.0 if i % 2 else 0.0)
        add(f'actuator {FINGER_NAMES[i].lower()}', 'forearm', make_box(sx_, sy_, sz_), 'forearm', trans(x, yc, z), COL['servo'], metal=False)
    # ---------------- fingers ----------------
    ht, g = P.finger_half_thickness, P.joint_gap
    ends = [(-6, 18), (-2, 22), (4, 26), (9, 28)]            # where each finger's cables reach the gear area

    def clevis(frame, hw, thickness):
        """Double-lug hinge: pin, two bearings, two lugs - what the reference shows at every joint."""
        add('joint block', 'pins', make_box(2 * hw + 1.2, 6.5, 2 * thickness * 1.02), frame, trans(0, 0.6, 0), COL['pin'])
        add('joint pin', 'pins', make_prism(2 * hw + 7, P.pin_radius, P.pin_radius, P.pin_radius, P.pin_radius, 8), frame,
            trans(-(hw + 3.5), 0, 0) @ rot_z(-90), COL['pin'], edges=False)
        for s in (-1, 1):
            for zs in (-1, 1):                                      # two roller bearings per joint on each face
                add('joint bearing', 'pins', make_prism(1.3, 3.7, 3.7, 3.7, 3.7, 14), frame,
                    trans(s * hw * 0.5, 0.6, zs * (thickness * 1.02)) @ rot_x(90 if zs > 0 else -90), COL['steel'], edges=False)
            add('hinge lug', 'phalanges', make_box(1.6, 14, thickness * 1.7), frame, trans(s * (hw - 0.4), 5.5, 0), COL['alu_dark'], edges=False)

    def link(name, group, frame, L, rx0, rz0, rx1, rz1, color, ghost=True):
        add(name, group, make_prism(L, rx0, rz0, rx1, rz1, 12, y0=g), frame, np.eye(4), color, ghost=ghost, edges=False)

    for f in range(1, 5):
        k, nm = FINGER_KEYS[f], FINGER_NAMES[f]
        Lp, Lm, Ld = P.finger_lengths[f - 1]
        hw = P.finger_half_width[f - 1]
        x_f, y_f = P.finger_x[f - 1], Lk + P.finger_y_offset[f - 1]
        dome = hw * 1.25
        link(f'{k} proximal', 'phalanges', f'{k}_p', Lp - 2 * g, hw * 0.96, ht * 0.96, hw * 0.92, ht * 0.92, COL['alu'])
        link(f'{k} middle', 'phalanges', f'{k}_m', Lm - 2 * g, hw * 0.92, ht * 0.92, hw * 0.88, ht * 0.88, COL['alu'])
        link(f'{k} distal', 'phalanges', f'{k}_d', Ld - 2 * g - dome, hw * 0.88, ht * 0.88, hw * 0.80, ht * 0.80, COL['gun'])
        add(f'{k} fingertip', 'phalanges', make_dome(hw * 0.80, ht * 0.80, dome), f'{k}_d', trans(0, Ld - g - dome, 0), COL['gun'], ghost=True, edges=False)
        for s in (-1, 1):
            add(f'{k} insert plate', 'phalanges', make_box(hw * 1.15, Lm * 0.44, 0.9), f'{k}_m', trans(0, Lm * 0.56, s * (ht * 0.92 + 0.3)), COL['white'], metal=False, edges=False)
        for fr, h_ in ((f'{k}_p', hw), (f'{k}_m', hw * 0.94), (f'{k}_d', hw * 0.9)):
            clevis(fr, h_, ht)
            A.axes.append((fr, (0, 0, 0), (1, 0, 0), h_ + 8))
        ex, ey = ends[f - 1]
        for sgn in (-1, 1):
            off = 2.6 * sgn
            A.tendons.append((f'tendon {k} {"a" if sgn < 0 else "b"}',
                              [(f'{k}_d', (off, Ld * 0.45, -ht * 0.80)), (f'{k}_m', (off, Lm * 0.5, -ht * 0.88)), (f'{k}_p', (off, Lp * 0.5, -ht * 0.94)),
                               ('palm', (x_f + off, y_f - 4, -hz + 2)), ('palm', (x_f * 0.75 + off * 0.5, Lk * 0.66, -hz + 1)),
                               ('palm', (x_f * 0.35 + ex * 0.5, Lk * 0.42, -hz + 0.5)), ('palm', (ex + off * 0.3, ey, -hz + 0.5))]))
        A.labels += [(f'{nm[:3]} PROX', 'phalanges', f'{k}_p', (0, Lp * 0.5, ht)), (f'{nm[:3]} MID', 'phalanges', f'{k}_m', (0, Lm * 0.5, ht)),
                     (f'{nm[:3]} DIST', 'phalanges', f'{k}_d', (0, Ld * 0.45, ht))]
    # ---------------- thumb ----------------
    L0, L1, L2 = P.thumb_lengths
    thw = P.thumb_half_width
    tdome = thw * 1.2
    link('thumb metacarpal', 'thumb', 'thumb_p', L0 - 2 * g, thw, ht * 1.15, thw * 0.95, ht * 1.1, COL['alu'])
    link('thumb proximal', 'thumb', 'thumb_m', L1 - 2 * g, thw * 0.92, ht * 1.05, thw * 0.88, ht, COL['alu'])
    link('thumb distal', 'thumb', 'thumb_d', L2 - 2 * g - tdome, thw * 0.86, ht * 0.95, thw * 0.80, ht * 0.88, COL['gun'])
    add('thumb fingertip', 'thumb', make_dome(thw * 0.80, ht * 0.88, tdome), 'thumb_d', trans(0, L2 - g - tdome, 0), COL['gun'], ghost=True, edges=False)
    for s in (-1, 1):
        add('thumb insert plate', 'thumb', make_box(thw * 1.1, L1 * 0.44, 0.9), 'thumb_m', trans(0, L1 * 0.55, s * (ht + 0.3)), COL['white'], metal=False, edges=False)
        add('thumb base bearing', 'thumb', make_prism(4.0, 9.5, 9.5, 9.5, 9.5, 20), 'thumb_p', trans(s * (thw + 1) - (0 if s > 0 else 4.0), 0, 0) @ rot_z(-90), COL['steel'], edges=False)
    for fr, h_ in (('thumb_p', thw), ('thumb_m', thw * 0.94), ('thumb_d', thw * 0.9)):
        clevis(fr, h_, ht * 1.05)
        A.axes.append((fr, (0, 0, 0), (1, 0, 0), h_ + 8))
    A.tendons.append(('tendon thumb', [('thumb_d', (0, L2 * 0.45, -ht * 0.9)), ('thumb_m', (0, L1 * 0.5, -ht)), ('thumb_p', (0, L0 * 0.5, -ht * 1.1)),
                                       ('palm', (-W * 0.42, Lk * 0.40, -hz + 1)), ('palm', (-W * 0.2, Lk * 0.24, -hz + 0.5)), ('palm', (-6, 14, -hz + 0.5))]))
    A.labels += [('THUMB META', 'thumb', 'thumb_p', (0, L0 * 0.5, ht)), ('THUMB PROX', 'thumb', 'thumb_m', (0, L1 * 0.5, ht)),
                 ('THUMB DIST', 'thumb', 'thumb_d', (0, L2 * 0.45, ht)), ('PALM MOTOR', 'actuators', 'palm', (W * 0.13, Lk * 0.46, -hz)),
                 ('THUMB MOTOR', 'actuators', 'palm', (-W * 0.44, Lk * 0.40, -hz)), ('SPUR GEARS', 'actuators', 'palm', (0, Lk * 0.2, -hz - 4)),
                 ('KNUCKLE RAILS', 'palm', 'palm', (0, Lk - 10, -hz)), ('GUSSET PLATE', 'palm', 'palm', (-16, Lk * 0.52, -hz - 2)),
                 ('WRIST BLOCK', 'wrist', 'forearm', (0, -3, -hz)), ('FOREARM', 'forearm', 'forearm', (P.forearm_rx, -17 - wl - 3 - fl * 0.8, 0))]
    return A



# ============================================================ software renderer
LIGHT1 = np.array([-0.58, 0.52, 0.62]) / np.linalg.norm([-0.58, 0.52, 0.62])
LIGHT2 = np.array([0.75, -0.20, 0.35]) / np.linalg.norm([0.75, -0.20, 0.35])
CAM_DIST = 1100.0
VIEW_PRESETS = {'ISO': (150.0, 24.0), 'PALM': (180.0, 5.0), 'DORSAL': (0.0, 0.0), 'SIDE': (90.0, 0.0), 'TOP': (180.0, 80.0)}
VIEW_ORDER = ['ISO', 'PALM', 'DORSAL', 'SIDE', 'TOP']
HAND_CENTER = np.array([0.0, 98.0, 0.0])


def make_light_background(w, h):
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = np.array((238, 238, 240), np.float32) * (1 - yy) + np.array((206, 206, 212), np.float32) * yy
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    xs = (np.arange(w, dtype=np.float32) - w / 2) / (w / 2)
    ys = (np.arange(h, dtype=np.float32) - h * 0.45) / (h / 2)
    bg *= (1.0 - 0.10 * np.clip(np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2) - 0.35, 0, 1))[:, :, None]
    return bg.astype(np.uint8)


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
        self.vis['forearm'] = False            # the reference model shows no forearm shell; toggle it on if wanted
        self.bg_style = 'LIGHT'                # soft studio background like a CAD viewport; 'DARK' = grid
        self.show_labels, self.show_ghost, self.use_imu, self.show_workspace = False, False, True, False
        self._ws = None
        self.view_name = 'PALM'
        self.yaw, self.pitch = VIEW_PRESETS['PALM']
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
        self.set_view('PALM')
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
        bkey = (w, h, self.bg_style)
        if bkey not in self._bg:
            self._bg = {bkey: (make_light_background(w, h) if self.bg_style == 'LIGHT' else make_grid_background(w, h))}
        img = self._bg[bkey].copy()
        k = 0.92 * h / 285.0 * self.zoom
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
            shade = 0.24 + 0.82 * lam1 + 0.26 * lam2
            base = np.asarray(part.color, float)
            col = base[None, :] * shade[:, None] + ((lam1[:, None] ** 10) * 50.0 + (lam1[:, None] ** 40) * 70.0) * (1.0 if part.metal else 0.0)
            col = np.clip(col, 0, 255).astype(int)
            edge = tuple(int(c * 0.35) for c in part.color) if part.edges else None
            z = cvw[idx, 2]
            for j, i in enumerate(idx):
                items.append((float(z[j]), 0, polys[i], (int(col[j, 0]), int(col[j, 1]), int(col[j, 2])), edge))
        # tendons: 3D polylines through frames, depth-sorted with the solids
        if self.vis.get('tendons', True):
            for name, route in self.asm.tendons:
                pts = np.array([(frames[fr] @ np.array([p[0], p[1], p[2], 1.0]))[:3] for fr, p in route])
                dense = catmull_rom(pts, 4)                     # smooth cable path through the routing points
                scr = self._project(dense, k, cx, cy)
                for a in range(len(dense) - 1):
                    zz = float((dense[a, 2] + dense[a + 1, 2]) / 2) + 0.5
                    th = max(1, int(round(0.9 * k * CAM_DIST / (CAM_DIST - zz))))
                    items.append((zz, 1, (int(scr[a, 0]), int(scr[a, 1])), (int(scr[a + 1, 0]), int(scr[a + 1, 1])), (COL['cable'], th)))
        if self.vis.get('axes', False):
            for fr, c, d, hl in self.asm.axes:
                p0 = (frames[fr] @ np.array([c[0] - d[0] * hl, c[1] - d[1] * hl, c[2] - d[2] * hl, 1.0]))[:3]
                p1 = (frames[fr] @ np.array([c[0] + d[0] * hl, c[1] + d[1] * hl, c[2] + d[2] * hl, 1.0]))[:3]
                s = self._project(np.array([p0, p1]), k, cx, cy)
                items.append((float((p0[2] + p1[2]) / 2) + 6.0, 1, (int(s[0, 0]), int(s[0, 1])), (int(s[1, 0]), int(s[1, 1])), ((90, 210, 90), 1)))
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
MODES = ['WORKBENCH', 'PLOTS', 'DIAGNOSTICS', 'SHOWCASE', 'KINEMATICS']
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
    chips = [(n, g, viewer.vis[g]) for n, g in GROUPS] + [('LABELS', 'labels', viewer.show_labels), ('FEEDBACK GHOST', 'ghost', viewer.show_ghost), ('WORKSPACE', 'workspace', viewer.show_workspace),
                                                          ('IMU ORIENT', 'imu', viewer.use_imu), ('LIGHT VIEWPORT', 'bg', viewer.bg_style == 'LIGHT')]
    ch = int(20 * S)
    layout, cx, cy = [], x + int(8 * S), y + int(30 * S)
    for name, g, on in chips:
        tw = text_w(name, 0.30) + int(12 * S)
        if cx + tw > x + w - int(6 * S):
            cx, cy = x + int(8 * S), cy + ch + int(4 * S)
        layout.append((cx, cy, tw, name, g, on))
        cx += tw + int(4 * S)
    pad = int(100 * S) if ui['mode'] == 'SHOWCASE' else 0
    for y0, y1 in ((y + 1, cy + ch + int(6 * S)), (y + h - pad - int(34 * S), y + h - pad)):   # translucent bands keep overlays legible on any background
        roi = c[y0:y1, x + 1:x + w]
        c[y0:y1, x + 1:x + w] = cv2.addWeighted(roi, 0.30, np.full_like(roi, (20, 22, 26)), 0.70, 0)
    put(c, '3D MECHANICAL TWIN', (x + int(10 * S), y + int(20 * S)), 0.46, TEXT)
    put_right(c, 'NOMINAL PROCEDURAL GEOMETRY - NOT CALIBRATED TO PHYSICAL ASSEMBLY', x + w - int(10 * S), y + int(20 * S), 0.32, AMBER)
    for cx, cy, tw, name, g, on in layout:
        cv2.rectangle(c, (cx, cy), (cx + tw, cy + ch), (62, 52, 20) if on else (30, 32, 36), -1)
        cv2.rectangle(c, (cx, cy), (cx + tw, cy + ch), CYAN if on else BORDER, 1)
        put(c, name, (cx + int(6 * S), cy + int(ch * 0.70)), 0.30, TEXT if on else TEXT_FAINT)
        ui['hits'].append(((cx, cy, tw, ch), ('vis', g)))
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
    lines = ['KEYS', 'D light/dark viewport   1-5 mode   V next view   L labels   G feedback ghost   I IMU orientation on/off   F pose source   P pause plots   W plot window',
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
                elif arg == 'bg':
                    v.bg_style = 'DARK' if v.bg_style == 'LIGHT' else 'LIGHT'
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
        return dict(now=now, plot_now=plot_now, store=self.store, chips=chips, ui_fps=self.ui_fps, draw_ms=self.draw_ms,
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
        return self.viewer.render(w, h, self.pose, fb, R, self.dim)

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
            return False
        ch = chr(key) if 0 < key < 128 else ''
        if ch and ch in '12345':
            self.set_mode(MODES[int(ch) - 1])
        simple = {'v': lambda: self.viewer.next_view(), 'l': lambda: self.handle_action(('vis', 'labels')),
                  'g': lambda: self.handle_action(('vis', 'ghost')), 'i': lambda: self.handle_action(('vis', 'imu')),
                  'f': lambda: self.handle_action('pose_next'), 'w': self._next_window, 'p': self._toggle_pause,
                  'h': self._toggle_help, 'k': lambda: self.handle_action('cam_next'), 'c': lambda: self.handle_action('serial_toggle'),
                  's': lambda: self.handle_action('port_next'), 'r': lambda: self.handle_action('port_refresh'),
                  't': lambda: self.handle_action('tx_toggle'), 'e': lambda: self.handle_action('export_csv'),
                  'x': lambda: self.handle_action('export_log'), 'b': self._gyro_cal, 'z': self._zero_yaw, 'u': self._tare_fsr, 'j': self._next_kin_finger, 'd': lambda: self.handle_action(('vis', 'bg'))}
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


def list_parts():
    """Print part names (for --cad-map) and joint frame names."""
    v = Viewer3D(HandParams())
    seen = {}
    for p in v.asm.parts:
        seen.setdefault((p.name, p.frame), 0)
        seen[(p.name, p.frame)] += 1
    print('PART NAME @ FRAME   (use "name" or "name@frame" as a key in the --cad-map JSON; STL axes: origin at the joint, +Y along the link, X = joint axis)')
    for (n, f), c in sorted(seen.items()):
        print(f'  {n}@{f}' + (f'   x{c}' if c > 1 else ''))
    print('FRAMES:', ', '.join(sorted(forward_kinematics(v.P, [0] * 5))))


def vision_selftest():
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
        assert len(v.asm.parts) > 150 and len(v.asm.tendons) >= 9 and v.asm.axes
        assert {'spur gear', 'palm motor', 'thumb motor', 'knuckle rail upper', 'joint pin', 'hinge lug', 'index insert plate'} <= {p.name for p in v.asm.parts}
        g = next(p for p in v.asm.parts if p.name == 'spur gear').mesh
        radial = g.c[:, [0, 2]]
        side = np.abs(g.n[:, 1]) < 0.3
        assert (np.einsum('ij,ij->i', g.n[side][:, [0, 2]], radial[side]) > 0).all(), 'gear side normals point inward'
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
        json.dump({'parts': {'pinky-side plate': {'file': 'cube.stl', 'scale': 1.0, 'offset': [0, 40, 14]}, 'no such part': {'file': 'cube.stl'}}},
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


def vision_main(argv=None):
    ap = argparse.ArgumentParser(description=f'{APP_NAME} v{VERSION}')
    ap.add_argument('--cam', type=int, default=0, help='initial camera index')
    ap.add_argument('--no-camera', action='store_true', help='do not start the camera automatically')
    ap.add_argument('--port', default=None, help='serial port to pre-select and connect (e.g. COM5); TX still starts DISABLED')
    ap.add_argument('--baud', type=int, default=115200, choices=SerialLink.BAUDS)
    ap.add_argument('--hand-params', default=None, help='JSON file overriding nominal HandParams')
    ap.add_argument('--export-dir', default=None, help='folder for CSV exports (default ./exports)')
    ap.add_argument('--mode', choices=MODES, default='WORKBENCH')
    ap.add_argument('--cad-map', default=None, help='JSON mapping part names to STL files exported from your CAD tool')
    ap.add_argument('--list-parts', action='store_true', help='print the part names usable in a --cad-map file and exit')
    ap.add_argument('--selftest', action='store_true', help='run headless self-tests and exit')
    ap.add_argument('--no-hello', action='store_true', help='do not send the HELLO handshake after connecting')
    args = ap.parse_args(argv)
    if args.list_parts:
        list_parts()
        return 0
    if args.selftest:
        return vision_selftest()
    app = App(args)
    app.link.send_hello = not args.no_hello
    app.events.info(f'{APP_NAME} v{VERSION} started - TX is DISABLED until you arm it')
    app.run()
    return 0




# ============================================================
# IBPAS PLATFORM (gateway, data service, mobile web, SMS, EMG adapter)
# ============================================================

import argparse
import base64
import hashlib
import hmac
import http.client
import http.server
import json
import math
import os
import queue
import re
import secrets
import shutil
import socket
import sqlite3
import ssl
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field, fields
from datetime import datetime
from http.cookies import SimpleCookie

import numpy as np

core = sys.modules[__name__]          # single-file build: the desktop dashboard code above is "core"

PLATFORM_VERSION = '1.0'
SEVERITY = {'INFO': 0, 'WARN': 1, 'ERROR': 2, 'CRITICAL': 3}


# ============================================================ configuration (secrets only via environment)
class ConfigError(Exception):
    pass


@dataclass
class PlatformConfig:
    host: str = '127.0.0.1'
    web_port: int = 8443
    tls_cert: str = ''
    tls_key: str = ''
    allow_insecure_lan: bool = False          # permits plain HTTP on a non-loopback address (passwords cross the network in clear text)
    allowed_hosts: tuple = ()                  # extra Host header names accepted (IP literals and localhost always are)
    db_path: str = 'ibpas_data/ibpas.sqlite3'
    retention_days: int = 14
    db_min_interval_s: float = 0.2             # per-channel down-sampling for the database (non-OK samples are always kept)
    # remote control
    remote_control_enabled: bool = False       # OFF by default; must also be switched to MOBILE mode locally
    allow_mode_commands: bool = False          # MODE,CAM / MODE,IMU: firmware support NOT verified
    mobile_angle_cap: int = 100                # highest angle the mobile API may command (0..180)
    mobile_close_angle: int = 90
    ramp_dps: float = 60.0                     # max angular speed of mobile-commanded motion
    command_ttl_s: float = 3.0                 # a queued command that cannot start within this time expires
    command_min_interval_s: float = 0.4
    observe_s: float = 2.0
    heartbeat_s: float = 5.0                   # mobile control falls back to HOLD if no authenticated poll arrives
    serial_stale_s: float = 2.0                # movement refused/aborted when no frame arrived within this time
    fsr_overload_raw: float = core.FSR_OVERLOAD_RAW   # raw firmware units, NOT calibrated newtons
    # web security
    session_idle_s: int = 900
    session_max_s: int = 28800
    login_max_failures: int = 5
    login_lockout_s: int = 60
    # SMS
    sms_enabled: bool = False
    sms_provider: str = 'twilio'               # twilio | generic
    sms_min_severity: str = 'ERROR'
    sms_max_per_hour: int = 6
    sms_dedupe_window_s: int = 900
    sms_poll_interval_s: float = 5.0
    sms_poll_attempts: int = 6

    @classmethod
    def load(cls, path=None):
        cfg = cls()
        if path:
            data = {k: v for k, v in json.load(open(path, 'r', encoding='utf-8')).items() if not k.startswith('_')}   # '_comment' etc. ignored
            known = {f.name for f in fields(cls)}
            bad = sorted(set(data) - known)
            if bad:
                raise ConfigError(f'unknown config key(s): {bad}')
            secret_like = [k for k in data if any(s in k.lower() for s in ('password', 'token', 'secret', 'auth', 'api_key'))]
            if secret_like:
                raise ConfigError(f'secrets must be set as environment variables, not in the config file: {secret_like}')
            for k, v in data.items():
                setattr(cfg, k, tuple(v) if isinstance(getattr(cfg, k), tuple) else v)
        cfg.validate()
        return cfg

    def is_loopback(self):
        return self.host in ('127.0.0.1', 'localhost', '::1')

    def validate(self):
        if not 0 <= self.mobile_angle_cap <= 180 or not 0 <= self.mobile_close_angle <= self.mobile_angle_cap:
            raise ConfigError('mobile_angle_cap must be 0..180 and mobile_close_angle <= mobile_angle_cap')
        if self.ramp_dps <= 0 or self.ramp_dps > 360:
            raise ConfigError('ramp_dps must be in (0, 360]')
        if self.sms_min_severity not in SEVERITY:
            raise ConfigError(f'sms_min_severity must be one of {list(SEVERITY)}')
        if bool(self.tls_cert) != bool(self.tls_key):
            raise ConfigError('tls_cert and tls_key must be given together')
        if not self.is_loopback() and not self.tls_cert and not self.allow_insecure_lan:
            raise ConfigError('binding to a non-loopback address requires TLS (tls_cert + tls_key, see --make-cert). '
                              'Plain HTTP on a network would expose the password; override only on an isolated test LAN '
                              'with allow_insecure_lan=true.')


CONFIG_TEMPLATE = {
    '_comment': 'No secrets here. Passwords/tokens go in environment variables (see env.example.txt).',
    **{f.name: (list(getattr(PlatformConfig(), f.name)) if isinstance(getattr(PlatformConfig(), f.name), tuple) else getattr(PlatformConfig(), f.name))
       for f in fields(PlatformConfig)}}
ENV_TEMPLATE = """# Copy these into PowerShell for the current session (do NOT commit real values):
#   $env:IBPAS_WEB_PASSWORD      = "choose-a-long-random-passphrase"     # operator login (required; random one is generated if unset)
#   $env:IBPAS_WEB_VIEW_PASSWORD = "optional-read-only-passphrase"       # viewer login (optional)
# SMS via Twilio:
#   $env:IBPAS_SMS_PROVIDER = "twilio"
#   $env:TWILIO_ACCOUNT_SID = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
#   $env:TWILIO_AUTH_TOKEN  = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
#   $env:TWILIO_FROM        = "+10000000000"
#   $env:IBPAS_SMS_TO       = "+910000000000"
# SMS via another HTTP gateway (e.g. Fast2SMS / MSG91 - check their docs for the exact fields):
#   $env:IBPAS_SMS_PROVIDER      = "generic"
#   $env:IBPAS_SMS_URL           = "https://gateway.example/api/send"
#   $env:IBPAS_SMS_HEADERS_JSON  = '{"authorization": "YOUR_KEY"}'
#   $env:IBPAS_SMS_BODY_JSON     = '{"to": "{to}", "message": "{message}"}'
#   $env:IBPAS_SMS_TO            = "+910000000000"
"""


# ============================================================ data-quality checks
class QualityChecker:
    """Flags (never silently fixes) suspect samples. Ranges only where the hardware defines them."""
    RULES = {'servo': dict(lo=0, hi=4095),                  # PCA9685 counts are 12-bit
             'target': dict(lo=0, hi=180), 'cmd': dict(lo=0, hi=180),
             'imu.roll': dict(lo=-180, hi=180), 'imu.pitch': dict(lo=-180, hi=180), 'imu.yaw': dict(lo=-180, hi=180)}

    def __init__(self, gap_s=1.5):
        self.gap_s = gap_s
        self._last = {}

    def check(self, key, value, t_mono):
        flags = []
        if not math.isfinite(value):
            flags.append('NONFINITE')
        rule = self.RULES.get(key) or self.RULES.get(key.split('.')[0])
        if rule and math.isfinite(value) and not (rule['lo'] <= value <= rule['hi']):
            flags.append('OUT_OF_RANGE')
        prev = self._last.get(key)
        if prev is not None and t_mono - prev > self.gap_s and not key.startswith(('target', 'age')):
            flags.append('GAP')
        self._last[key] = t_mono
        return '|'.join(flags) if flags else 'OK'


# ============================================================ SQLite data service (async, never blocks readers)
class DataService:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS telemetry(t_wall REAL, channel TEXT, value REAL, unit TEXT, source TEXT, quality TEXT);
    CREATE INDEX IF NOT EXISTS ix_tel ON telemetry(channel, t_wall);
    CREATE TABLE IF NOT EXISTS events(t_wall REAL, level TEXT, message TEXT);
    CREATE TABLE IF NOT EXISTS commands(id INTEGER, t_wall REAL, source TEXT, user TEXT, ip TEXT, action TEXT, detail TEXT,
                                        state TEXT, reason TEXT, t_update REAL);
    CREATE INDEX IF NOT EXISTS ix_cmd ON commands(id);
    CREATE TABLE IF NOT EXISTS alerts(t_wall REAL, key TEXT, severity TEXT, message TEXT, sms_decision TEXT);
    CREATE TABLE IF NOT EXISTS sms_log(t_wall REAL, alert_key TEXT, provider TEXT, request_ok INTEGER, status TEXT, ref TEXT, detail TEXT);
    CREATE TABLE IF NOT EXISTS status(t_wall REAL, component TEXT, state TEXT, detail TEXT);
    """

    def __init__(self, cfg: PlatformConfig, quality=None):
        self.cfg, self.quality = cfg, quality or QualityChecker()
        os.makedirs(os.path.dirname(os.path.abspath(cfg.db_path)), exist_ok=True)
        self.q = queue.Queue(maxsize=20000)
        self.dropped = 0
        self.written = 0
        self._last = {}
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name='data-writer', daemon=True)

    def start(self):
        self._thread.start()
        self._ready.wait(5.0)

    def _put(self, item):
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    # listeners wired to TelemetryStore / EventLog (called from camera/serial threads: must be cheap)
    def on_sample(self, key, value, t_mono, t_wall):
        flag = self.quality.check(key, value, t_mono)
        if flag == 'OK' and t_mono - self._last.get(key, 0.0) < self.cfg.db_min_interval_s:
            return
        self._last[key] = t_mono
        self._put(('tel', (t_wall, key, value, CHANNELS[key][1], CHANNELS[key][2], flag)))

    def on_event(self, level, msg, t_wall):
        self._put(('evt', (t_wall, level, msg)))

    def command(self, c):
        self._put(('cmd_new', (c.id, time.time(), 'mobile', c.user, c.ip, c.action, json.dumps(c.target), c.state, c.reason, time.time())))

    def command_update(self, c):
        self._put(('cmd_upd', (c.state, c.reason, time.time(), c.id)))

    def alert(self, key, sev, msg, decision=''):
        self._put(('alert', (time.time(), key, sev, msg, decision)))

    def sms(self, key, provider, ok, status, ref, detail):
        self._put(('sms', (time.time(), key, provider, int(bool(ok)), status, ref, detail)))

    def status(self, component, state, detail=''):
        self._put(('status', (time.time(), component, state, detail)))

    SQL = {'tel': 'INSERT INTO telemetry VALUES(?,?,?,?,?,?)', 'evt': 'INSERT INTO events VALUES(?,?,?)',
           'cmd_new': 'INSERT INTO commands VALUES(?,?,?,?,?,?,?,?,?,?)',
           'cmd_upd': 'UPDATE commands SET state=?, reason=?, t_update=? WHERE id=?',
           'alert': 'INSERT INTO alerts VALUES(?,?,?,?,?)', 'sms': 'INSERT INTO sms_log VALUES(?,?,?,?,?,?,?)',
           'status': 'INSERT INTO status VALUES(?,?,?,?)'}

    def _run(self):
        con = sqlite3.connect(self.cfg.db_path, timeout=10)
        con.execute('PRAGMA journal_mode=WAL')
        con.execute('PRAGMA synchronous=NORMAL')
        con.executescript(self.SCHEMA)
        cutoff = time.time() - self.cfg.retention_days * 86400
        for t in ('telemetry', 'events', 'alerts', 'sms_log', 'status'):
            con.execute(f'DELETE FROM {t} WHERE t_wall < ?', (cutoff,))
        con.commit()
        self._ready.set()
        pending, last_commit = 0, time.time()
        while True:
            try:
                kind, row = self.q.get(timeout=0.4)
                con.execute(self.SQL[kind], row)
                pending += 1
                self.written += 1
            except queue.Empty:
                if self._stop.is_set():
                    break
            if pending and (pending >= 200 or time.time() - last_commit > 0.5):
                con.commit()
                pending, last_commit = 0, time.time()
        con.commit()
        con.close()

    def flush(self, timeout=5.0):
        t0 = time.time()
        while not self.q.empty() and time.time() - t0 < timeout:
            time.sleep(0.02)
        time.sleep(0.7)

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _read(self, sql, args=()):
        con = sqlite3.connect(self.cfg.db_path, timeout=5)
        try:
            return con.execute(sql, args).fetchall()
        finally:
            con.close()

    def history(self, channel, seconds, max_points=600):
        if channel not in CHANNELS:
            raise KeyError(channel)
        rows = self._read('SELECT t_wall, value, quality FROM telemetry WHERE channel=? AND t_wall>=? ORDER BY t_wall',
                          (channel, time.time() - seconds))
        if len(rows) > max_points:
            step = len(rows) / max_points
            rows = [rows[int(i * step)] for i in range(max_points)]
        return rows

    def recent_events(self, n=60):
        return self._read('SELECT t_wall, level, message FROM events ORDER BY t_wall DESC LIMIT ?', (n,))[::-1]

    def recent_commands(self, n=10):
        return self._read('SELECT id, t_wall, action, state, reason, user FROM commands ORDER BY id DESC LIMIT ?', (n,))


# ============================================================ alerts + SMS
class SmsProvider:
    name = 'base'

    def send(self, to, body):
        raise NotImplementedError

    def poll(self, ref):
        return None


class DryRunProvider(SmsProvider):
    name = 'dry-run'

    def send(self, to, body):
        return dict(request_ok=True, status='NOT_SENT_DRY_RUN', ref='', detail='no SMS credentials configured')


def _http(method, url, headers=None, data=None, timeout=10.0, ctx=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class TwilioProvider(SmsProvider):
    name = 'twilio'

    def __init__(self, sid, token, sender, base='https://api.twilio.com'):
        self.sid, self.token, self.sender, self.base = sid, token, sender, base.rstrip('/')

    def _auth(self):
        return {'Authorization': 'Basic ' + base64.b64encode(f'{self.sid}:{self.token}'.encode()).decode()}

    def send(self, to, body):
        url = f'{self.base}/2010-04-01/Accounts/{self.sid}/Messages.json'
        data = urllib.parse.urlencode({'To': to, 'From': self.sender, 'Body': body}).encode()
        try:
            code, raw = _http('POST', url, {**self._auth(), 'Content-Type': 'application/x-www-form-urlencoded'}, data)
        except Exception as e:
            return dict(request_ok=False, status='REQUEST_FAILED', ref='', detail=f'{type(e).__name__}: {e}')
        try:
            js = json.loads(raw.decode('utf-8', 'replace'))
        except ValueError:
            js = {}
        if 200 <= code < 300 and js.get('sid'):
            return dict(request_ok=True, status='ACCEPTED_BY_PROVIDER', ref=js['sid'], detail=f"provider status={js.get('status')}")
        return dict(request_ok=False, status='REJECTED_BY_PROVIDER', ref='', detail=f'HTTP {code}: {js.get("message", "")[:120]}')

    def poll(self, ref):
        try:
            code, raw = _http('GET', f'{self.base}/2010-04-01/Accounts/{self.sid}/Messages/{ref}.json', self._auth())
            st = json.loads(raw.decode('utf-8', 'replace')).get('status') if 200 <= code < 300 else None
        except Exception:
            return None
        return {'delivered': 'DELIVERED', 'undelivered': 'UNDELIVERED', 'failed': 'FAILED', 'sent': 'SENT_TO_CARRIER_NOT_CONFIRMED',
                'queued': 'ACCEPTED_BY_PROVIDER', 'sending': 'ACCEPTED_BY_PROVIDER'}.get(st)


class GenericHttpProvider(SmsProvider):
    """POSTs JSON to a gateway. A 2xx reply means ACCEPTED only - delivery is never claimed."""
    name = 'generic'

    def __init__(self, url, headers_json, body_json):
        self.url, self.headers, self.body = url, json.loads(headers_json or '{}'), body_json or '{"to": "{to}", "message": "{message}"}'

    def send(self, to, body):
        payload = self.body.replace('{to}', json.dumps(to)[1:-1]).replace('{message}', json.dumps(body)[1:-1])
        try:
            code, raw = _http('POST', self.url, {'Content-Type': 'application/json', **self.headers}, payload.encode())
        except Exception as e:
            return dict(request_ok=False, status='REQUEST_FAILED', ref='', detail=f'{type(e).__name__}: {e}')
        ok = 200 <= code < 300
        return dict(request_ok=ok, status='ACCEPTED_BY_PROVIDER' if ok else 'REJECTED_BY_PROVIDER', ref='',
                    detail=f'HTTP {code}: {raw[:120].decode("utf-8", "replace")}')


def build_sms_provider(cfg: PlatformConfig, env=os.environ):
    to = env.get('IBPAS_SMS_TO', '')
    prov = env.get('IBPAS_SMS_PROVIDER', cfg.sms_provider)
    if not cfg.sms_enabled or not to:
        return DryRunProvider(), to
    if prov == 'twilio' and all(env.get(k) for k in ('TWILIO_ACCOUNT_SID', 'TWILIO_AUTH_TOKEN', 'TWILIO_FROM')):
        return TwilioProvider(env['TWILIO_ACCOUNT_SID'], env['TWILIO_AUTH_TOKEN'], env['TWILIO_FROM'], env.get('IBPAS_TWILIO_BASE', 'https://api.twilio.com')), to
    if prov == 'generic' and env.get('IBPAS_SMS_URL'):
        return GenericHttpProvider(env['IBPAS_SMS_URL'], env.get('IBPAS_SMS_HEADERS_JSON'), env.get('IBPAS_SMS_BODY_JSON')), to
    return DryRunProvider(), to


def mask_number(n):
    return ('*' * max(0, len(n) - 4)) + n[-4:] if n else '(none)'


class SmsService:
    """Queues alert SMS, applies duplicate suppression and an hourly rate limit, and logs what the provider says.
    'DELIVERED' is only ever recorded when the provider's status endpoint says so."""

    def __init__(self, cfg, provider, to, data, events):
        self.cfg, self.provider, self.to, self.data, self.events = cfg, provider, to, data, events
        self._q = queue.Queue(maxsize=50)
        self._sent = deque()
        self._dedupe = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.results = deque(maxlen=50)
        self._thread = threading.Thread(target=self._run, name='sms-worker', daemon=True)

    def start(self):
        self._thread.start()

    def notify(self, key, severity, message):
        if not self.cfg.sms_enabled:
            return 'DISABLED'
        if SEVERITY[severity] < SEVERITY[self.cfg.sms_min_severity]:
            return 'BELOW_MIN_SEVERITY'
        now = time.time()
        with self._lock:
            if now - self._dedupe.get(key, 0.0) < self.cfg.sms_dedupe_window_s:
                return 'SUPPRESSED_DUPLICATE'
            while self._sent and now - self._sent[0] > 3600:
                self._sent.popleft()
            if len(self._sent) >= self.cfg.sms_max_per_hour:
                return 'SUPPRESSED_RATE_LIMIT'
            self._dedupe[key] = now
            self._sent.append(now)
        try:
            self._q.put_nowait((key, f'IBPAS {severity}: {message}'[:300]))
        except queue.Full:
            return 'SUPPRESSED_QUEUE_FULL'
        return 'QUEUED'

    def _run(self):
        while not self._stop.is_set():
            try:
                key, body = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            res = self.provider.send(self.to, body)
            self.data.sms(key, self.provider.name, res['request_ok'], res['status'], res['ref'], res['detail'])
            self.events.info(f"SMS to {mask_number(self.to)} for '{key}': {res['status']} ({res['detail'][:80]})")
            final = res['status']
            if res['request_ok'] and res['ref']:
                for _ in range(self.cfg.sms_poll_attempts):
                    if self._stop.wait(self.cfg.sms_poll_interval_s):
                        break
                    st = self.provider.poll(res['ref'])
                    if st:
                        final = st
                        self.data.sms(key, self.provider.name, True, st, res['ref'], 'status poll')
                        if st in ('DELIVERED', 'UNDELIVERED', 'FAILED'):
                            break
            self.results.append((key, final))

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)


class AlertBus:
    def __init__(self, events, data, sms=None):
        self.events, self.data, self.sms = events, data, sms
        self.active = {}
        self._lock = threading.Lock()

    def raise_alert(self, key, severity, message):
        with self._lock:
            if key in self.active:
                self.active[key]['last_seen'] = time.time()
                return False
            self.active[key] = dict(key=key, severity=severity, message=message, since=time.time(), last_seen=time.time())
        decision = self.sms.notify(key, severity, message) if self.sms else 'NO_SMS_SERVICE'
        self.events.add('ERROR' if SEVERITY[severity] >= 2 else 'WARN', f'ALERT {key}: {message} (sms: {decision})')
        self.data.alert(key, severity, message, decision)
        return True

    def clear(self, key):
        with self._lock:
            gone = self.active.pop(key, None)
        if gone:
            self.events.info(f'alert cleared: {key}')

    def snapshot(self):
        with self._lock:
            return sorted(self.active.values(), key=lambda a: -SEVERITY[a['severity']])


class FaultMonitor:
    """1 Hz evaluation of connection/data health. Raising is immediate; clearing needs 3 s of good state."""

    def __init__(self, app, cfg, alerts, data):
        self.app, self.cfg, self.alerts, self.data = app, cfg, alerts, data
        self._clear_since, self._was_connected, self._err_hist = {}, False, deque()
        self._last_dropped, self._overload_since = 0, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='fault-monitor', daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def evaluate(self, now=None):
        now = time.monotonic() if now is None else now
        a, link = self.app, self.app.link
        dev = a.dev.snapshot()
        cam = a.cam.snapshot()
        conds = {}
        if link.state == 'CONNECTED':
            self._was_connected = True
        conds['serial_disconnected'] = (('ERROR', f'serial link {link.state}: {link.error or "disconnected"}')
                                        if (link.state == 'ERROR' or (self._was_connected and link.state == 'DISCONNECTED')) else None)
        age = lambda k: (now - dev['rx'][k]) if dev['rx'][k] else None
        any_age = age('ANY')
        conds['serial_timeout'] = (('ERROR', f'no data from Arduino for {any_age:.1f}s')
                                   if link.connected and any_age is not None and any_age > self.cfg.serial_stale_s else None)
        conds['fsr_stale'] = (('WARN', f'FSR data stale ({age("FSR"):.1f}s)')
                              if link.connected and dev['rx']['FSR'] and age('FSR') > STALE_FSR_S else None)
        conds['imu_stale'] = (('WARN', f'IMU data stale ({age("IMU"):.1f}s)')
                              if link.connected and dev['rx']['IMU'] and age('IMU') > STALE_IMU_S else None)
        conds['servo_stale'] = (('WARN', f'servo feedback stale ({age("SERVO"):.1f}s)')
                                if link.connected and dev['rx']['SERVO'] and age('SERVO') > STALE_SERVO_S else None)
        errs = dev['imu']['read_errors']
        self._err_hist.append((now, errs))
        while self._err_hist and now - self._err_hist[0][0] > 60:
            self._err_hist.popleft()
        conds['imu_read_errors'] = (('WARN', f'{errs - self._err_hist[0][1]} IMU read errors in the last minute')
                                    if errs - self._err_hist[0][1] >= 3 else None)
        fsr = dev['fsr_raw']
        if fsr is not None and fsr >= self.cfg.fsr_overload_raw:
            self._overload_since = self._overload_since or now
        else:
            self._overload_since = None
        conds['fsr_overload'] = (('ERROR', f'FSR raw {fsr:g} >= overload threshold {self.cfg.fsr_overload_raw:g} (uncalibrated units)')
                                 if self._overload_since and now - self._overload_since > 0.5 else None)
        conds['camera_failure'] = (('ERROR', f'camera {a.cam.status}: {a.cam.error or "no frames"}') if a.cam.status in ('FAILED', 'NO FRAMES') else None)
        conds['db_dropping'] = (('WARN', f'database queue dropped {self.data.dropped - self._last_dropped} samples')
                                if self.data.dropped > self._last_dropped else None)
        self._last_dropped = self.data.dropped
        for key, hit in conds.items():
            if hit:
                self._clear_since.pop(key, None)
                self.alerts.raise_alert(key, hit[0], hit[1])
            elif key in self.alerts.active and key != 'control_watchdog':
                since = self._clear_since.setdefault(key, now)
                if now - since >= 3.0:
                    self.alerts.clear(key)
                    self._clear_since.pop(key, None)
        return conds

    def _run(self):
        while not self._stop.wait(1.0):
            try:
                self.evaluate()
            except Exception as e:
                self.app.events.error(f'fault monitor: {type(e).__name__}: {e}')


# ============================================================ command broker (the ONLY path to the serial write)
ANGLES_RE = re.compile(r'^ANGLES,(\d{1,3}),(\d{1,3}),(\d{1,3}),(\d{1,3}),(\d{1,3})$')
MODE_RE = re.compile(r'^MODE,(CAM|IMU)$')


@dataclass
class Command:
    id: int
    action: str
    target: list
    user: str
    ip: str
    ttl: float
    state: str = 'PENDING'
    reason: str = ''
    created: float = field(default_factory=time.monotonic)
    updated: float = field(default_factory=time.monotonic)
    observe_until: float = 0.0
    baseline_pwm: list = None

    def public(self):
        return dict(id=self.id, action=self.action, target=self.target, state=self.state, reason=self.reason,
                    age=round(time.monotonic() - self.created, 1))


STATE_HELP = {'DONE': 'executed by the gateway itself (HOLD engaged; nothing was written to the Arduino)', 'PENDING': 'queued, not yet sent', 'EXECUTING': 'ramping toward target', 'SENT': 'written to serial; no feedback seen yet',
              'OBSERVED': 'servo feedback changed after the command (movement observed, target not guaranteed)',
              'NO_FEEDBACK': 'sent, but no servo-feedback change was seen', 'REJECTED': 'refused by safety/allowlist',
              'EXPIRED': 'could not start before its time-to-live', 'ABORTED': 'stopped before completion'}


class CommandBroker:
    MODES = ('VISION', 'MOBILE', 'HOLD')

    def __init__(self, cfg, app, data, alerts):
        self.cfg, self.app, self.data, self.alerts = cfg, app, data, alerts
        self.link, self.dev, self.events = app.link, app.dev, app.events
        self.mode = 'VISION'
        self.lock = threading.RLock()
        self.active = None
        self.recent = deque(maxlen=20)
        self._next_id = 1
        self.last_pose, self.last_pose_t = None, 0.0
        self.last_heartbeat = 0.0
        self._last_submit = 0.0
        self._rej_log = 0.0
        self.counts = dict(vision_ok=0, vision_rejected=0, mobile_ok=0, mobile_rejected=0)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='command-ramp', daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    # ---------------------------------------------------------------- allowlist + single write funnel
    def allowlisted(self, line):
        if line == 'HELLO':
            return True, ''
        m = ANGLES_RE.match(line)
        if m:
            return (True, '') if all(0 <= int(g) <= 180 for g in m.groups()) else (False, 'angle outside 0..180')
        if MODE_RE.match(line):
            return (True, '') if self.cfg.allow_mode_commands else (False, 'MODE,* is not verified for this firmware (allow_mode_commands=false)')
        return False, 'not on the command allowlist'

    def write(self, source, line):
        ok, why = self.allowlisted(line)
        if not ok:
            return False, why
        with self.lock:
            if line.startswith('ANGLES'):
                if self.mode == 'HOLD':
                    return False, 'HOLD engaged: no motion commands are forwarded'
                if (source == 'vision') != (self.mode == 'VISION'):
                    return False, f'control mode is {self.mode}; {source} may not command motion'
            if not self.link.connected:
                return False, 'serial not connected'
            if self.link.send_line(line):
                if line.startswith('ANGLES'):
                    self.last_pose, self.last_pose_t = [int(x) for x in line.split(',')[1:]], time.monotonic()
                return True, ''
            return False, 'serial write failed'

    def write_vision(self, line):
        ok, why = self.write('vision', line)
        self.counts['vision_ok' if ok else 'vision_rejected'] += 1
        if not ok and time.monotonic() - self._rej_log > 30:
            self._rej_log = time.monotonic()
            self.events.info(f'vision command not forwarded: {why}')
        return ok

    # ---------------------------------------------------------------- mode / heartbeat
    def set_mode(self, new, by, why=''):
        with self.lock:
            if new not in self.MODES:
                return False, 'unknown mode'
            if new == 'MOBILE':
                if not self.cfg.remote_control_enabled:
                    return False, 'remote control is disabled in the configuration'
                if not self.link.connected:
                    return False, 'serial not connected'
            old, self.mode = self.mode, new
            if new != 'MOBILE' and self.active:
                self._finish(self.active, 'ABORTED', f'mode changed to {new}')
            if new == 'MOBILE':
                self.last_heartbeat = time.monotonic()
        if old != new:
            self.events.warn(f'control mode {old} -> {new} by {by}' + (f' ({why})' if why else ''))
        return True, ''

    def heartbeat(self):
        self.last_heartbeat = time.monotonic()

    def current_pose(self, now=None):
        now = time.monotonic() if now is None else now
        if self.last_pose and now - self.last_pose_t < 120:
            return [float(x) for x in self.last_pose]
        servo = self.dev.snapshot()['servo']
        if servo:
            return [float(v) for v in np.clip((np.asarray(servo, float) - SERVO_MIN) / (SERVO_MAX - SERVO_MIN) * 180.0, 0, 180)]
        return None

    # ---------------------------------------------------------------- mobile commands
    def _telemetry_ok(self):
        dev = self.dev.snapshot()
        any_t = dev['rx']['ANY']
        if not self.link.connected or not any_t:
            return False, 'serial not connected / no telemetry yet'
        if time.monotonic() - any_t > self.cfg.serial_stale_s:
            return False, f'telemetry stale (no frame for {time.monotonic() - any_t:.1f}s)'
        return True, ''

    def _overload(self):
        fsr = self.dev.snapshot()['fsr_raw']
        return fsr is not None and fsr >= self.cfg.fsr_overload_raw

    def submit_mobile(self, action, angles, user, ip):
        with self.lock:
            cmd = Command(self._next_id, action, [], user, ip, self.cfg.command_ttl_s)
            self._next_id += 1
            self.recent.appendleft(cmd)
        reason = self._validate_mobile(cmd, action, angles)
        self.data.command(cmd)
        if reason:
            self._finish(cmd, 'REJECTED', reason)
            self.counts['mobile_rejected'] += 1
            return cmd
        if action == 'hold':
            self._finish(cmd, 'DONE', 'HOLD engaged: gateway stopped forwarding motion commands')
            return cmd
        with self.lock:
            if self.active:
                self._finish(self.active, 'ABORTED', 'superseded by a newer command')
            self.active = cmd
        return cmd

    def _validate_mobile(self, cmd, action, angles):
        if action == 'hold':
            return None if self.set_mode('HOLD', f'mobile:{cmd.user}')[0] else 'could not enter HOLD'
        if action not in ('open', 'close', 'pose'):
            return 'unsupported action'
        if self.mode != 'MOBILE':
            return f'control mode is {self.mode}: the local operator must switch the system to MOBILE first'
        if not self.cfg.remote_control_enabled:
            return 'remote control is disabled in the configuration'
        if time.monotonic() - self._last_submit < self.cfg.command_min_interval_s:
            return 'too many commands (rate limit)'
        if action == 'open':
            target = [0] * 5
        elif action == 'close':
            target = [self.cfg.mobile_close_angle] * 5
        else:
            if not (isinstance(angles, list) and len(angles) == 5 and all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in angles)):
                return 'pose needs exactly 5 numeric angles'
            target = [int(round(a)) for a in angles]
        if any(a < 0 or a > self.cfg.mobile_angle_cap for a in target):
            return f'angle outside 0..{self.cfg.mobile_angle_cap} (mobile cap)'
        ok, why = self._telemetry_ok()
        if not ok:
            return why
        cur = self.current_pose()
        if cur is None:
            return 'current hand pose unknown (no prior command and no servo feedback)'
        if self._overload() and any(t > c + 0.5 for t, c in zip(target, cur)):
            return 'FSR overload: commands that close the hand are blocked (opening is allowed)'
        self._last_submit = time.monotonic()
        cmd.target = target
        return None

    def _finish(self, cmd, state, reason=''):
        with self.lock:
            cmd.state, cmd.reason, cmd.updated = state, reason, time.monotonic()
            if self.active is cmd and state not in ('EXECUTING', 'PENDING', 'SENT'):
                self.active = None
        self.data.command_update(cmd)

    # ---------------------------------------------------------------- ramp / watchdog thread
    def _watchdog(self, now):
        if self.mode == 'MOBILE' and now - self.last_heartbeat > self.cfg.heartbeat_s:
            self.set_mode('HOLD', 'watchdog', f'no authenticated mobile poll for {self.cfg.heartbeat_s:.0f}s')
            self.alerts.raise_alert('control_watchdog', 'WARN', 'mobile control lost (no heartbeat) - system moved to HOLD')

    def _run(self):
        last = time.monotonic()
        pose = None
        while not self._stop.wait(0.05):
            now = time.monotonic()
            dt, last = now - last, now
            try:
                self._watchdog(now)
                cmd = self.active
                if cmd is None:
                    pose = None
                    continue
                if cmd.state == 'PENDING':
                    if now - cmd.created > cmd.ttl:
                        self._finish(cmd, 'EXPIRED', f'not started within {cmd.ttl:.0f}s')
                        continue
                    base = self.current_pose(now)
                    if base is None:
                        self._finish(cmd, 'REJECTED', 'current pose unknown')
                        continue
                    pose = base
                    cmd.baseline_pwm = (self.dev.snapshot()['servo'] or [])[:]
                    cmd.state = 'EXECUTING'
                    self.data.command_update(cmd)
                if cmd.state == 'EXECUTING':
                    ok, why = self._telemetry_ok()
                    if not ok:
                        self._finish(cmd, 'ABORTED', why)
                        continue
                    if self._overload() and any(t > p + 0.5 for t, p in zip(cmd.target, pose)):
                        self._finish(cmd, 'ABORTED', 'FSR overload while closing')
                        continue
                    step = self.cfg.ramp_dps * min(dt, 0.2)
                    pose = [p + float(np.clip(t - p, -step, step)) for p, t in zip(pose, cmd.target)]
                    line = 'ANGLES,' + ','.join(str(int(round(p))) for p in pose)
                    ok, why = self.write('mobile', line)
                    if not ok:
                        self._finish(cmd, 'ABORTED', why)
                        continue
                    self.counts['mobile_ok'] += 1
                    if all(abs(p - t) < 0.5 for p, t in zip(pose, cmd.target)):
                        cmd.state, cmd.observe_until = 'SENT', now + self.cfg.observe_s
                        self.data.command_update(cmd)
                elif cmd.state == 'SENT':
                    servo = self.dev.snapshot()['servo']
                    base = cmd.baseline_pwm or []
                    if servo and base and max(abs(a - b) for a, b in zip(servo, base)) >= 5:
                        self._finish(cmd, 'OBSERVED', 'servo feedback changed')
                    elif now > cmd.observe_until:
                        self._finish(cmd, 'NO_FEEDBACK', 'no servo-feedback change seen' if base else 'no servo feedback available')
            except Exception as e:
                self.events.error(f'command ramp: {type(e).__name__}: {e}')
                if self.active:
                    self._finish(self.active, 'ABORTED', 'internal error')


# ============================================================ future EMG adapter (nothing here produces motion)
@dataclass
class EmgSample:
    t_mono: float
    values: tuple
    quality: float = None          # 0..1 signal quality if the acquisition hardware supplies one
    source: str = 'unknown'


class EmgSource:
    """Acquisition layer. Real hardware drivers subclass this. No synthetic data is ever generated at runtime."""
    label = 'abstract'

    def start(self):
        pass

    def stop(self):
        pass

    def read(self):
        return []


class NullEmgSource(EmgSource):
    label = 'none (EMG not installed)'


class CsvReplayEmgSource(EmgSource):
    """Replays a RECORDED file (t_seconds,ch1,ch2,...[,quality]) for offline development; labelled as replay."""
    label = 'replay of recorded file'

    def __init__(self, path):
        self.rows = [tuple(float(x) for x in line.split(',')) for line in open(path) if line.strip() and not line.startswith('#')]
        self.i = 0

    def read(self):
        out = []
        while self.i < len(self.rows) and len(out) < 64:
            r = self.rows[self.i]
            out.append(EmgSample(r[0], tuple(r[1:]), None, 'REPLAY'))
            self.i += 1
        return out


class EmgEnvelope:
    """Filtering stage: rectification + moving average (placeholder for band-pass/notch once the front-end is known)."""

    def __init__(self, window=50):
        self.buf = deque(maxlen=window)

    def push(self, s: EmgSample):
        self.buf.append(np.abs(np.asarray(s.values, float)))
        return np.mean(self.buf, axis=0)


class EmgFeatures:
    def __init__(self, window=200):
        self.win = deque(maxlen=window)

    def push(self, s: EmgSample):
        self.win.append(np.asarray(s.values, float))
        w = np.array(self.win)
        return dict(rms=np.sqrt(np.mean(w ** 2, axis=0)), mav=np.mean(np.abs(w), axis=0),
                    zc=np.sum(np.diff(np.signbit(w), axis=0) != 0, axis=0)) if len(w) >= 2 else None


class EmgClassifier:
    """Refuses to classify until it has been calibrated AND validated against labelled recordings."""
    calibrated = False

    def classify(self, feats):
        return None if not self.calibrated else 'UNIMPLEMENTED'


class EmgPipeline:
    def __init__(self, source: EmgSource = None):
        self.source, self.envelope, self.features, self.classifier = source or NullEmgSource(), EmgEnvelope(), EmgFeatures(), EmgClassifier()
        self.validated = False          # flips only after offline validation, by a deliberate code/config change
        self.last = {}

    def poll(self):
        for s in self.source.read():
            self.last = dict(env=self.envelope.push(s), feats=self.features.push(s), quality=s.quality, source=s.source)
        return self.last

    def control_allowed(self):
        return self.validated and self.classifier.calibrated and self.last.get('quality') is not None

    def command_for_hand(self):
        """Hand-command generation stays separate and is blocked unless the whole chain is validated."""
        if not self.control_allowed():
            return None
        return None                      # no mapping exists yet - intentionally not invented


# ============================================================ authentication / sessions
@dataclass
class Session:
    token: str
    role: str
    csrf: str
    ip: str
    created: float
    last_seen: float


class AuthManager:
    """Passwords come from the environment, are held only as PBKDF2 hashes, and are compared in constant time."""
    ITER = 200_000

    def __init__(self, cfg, events, operator_pw, viewer_pw=None):
        self.cfg, self.events = cfg, events
        self.salt = secrets.token_bytes(16)
        self._op = self._hash(operator_pw)
        self._vw = self._hash(viewer_pw) if viewer_pw else None
        self.sessions, self.failures = {}, {}
        self.lock = threading.Lock()

    def _hash(self, pw):
        return hashlib.pbkdf2_hmac('sha256', pw.encode('utf-8'), self.salt, self.ITER)

    def login(self, ip, password):
        now = time.time()
        with self.lock:
            cnt, until = self.failures.get(ip, (0, 0.0))
            if until > now:
                return dict(ok=False, code=429, error=f'too many failed attempts; try again in {int(until - now) + 1}s')
        key = self._hash(password if isinstance(password, str) else '')
        is_op = hmac.compare_digest(key, self._op)
        is_vw = bool(self._vw) and hmac.compare_digest(key, self._vw)
        with self.lock:
            if not (is_op or is_vw):
                cnt = self.failures.get(ip, (0, 0.0))[0] + 1
                lock = now + self.cfg.login_lockout_s if cnt >= self.cfg.login_max_failures else 0.0
                self.failures[ip] = (0 if lock else cnt, lock)
                self.events.warn(f'web login failed from {ip}' + (' - locked out' if lock else ''))
                return dict(ok=False, code=401, error='invalid credentials')
            self.failures.pop(ip, None)
            s = Session(secrets.token_urlsafe(32), 'operator' if is_op else 'viewer', secrets.token_urlsafe(24), ip, now, now)
            self.sessions[s.token] = s
        self.events.info(f'web login ok: role={s.role} from {ip}')
        return dict(ok=True, session=s)

    def get(self, token):
        if not token:
            return None
        now = time.time()
        with self.lock:
            s = self.sessions.get(token)
            if not s:
                return None
            if now - s.last_seen > self.cfg.session_idle_s or now - s.created > self.cfg.session_max_s:
                self.sessions.pop(token, None)
                return None
            s.last_seen = now
            return s

    def logout(self, token):
        with self.lock:
            self.sessions.pop(token, None)

    def count(self):
        with self.lock:
            return len(self.sessions)


# ============================================================ mobile web UI (no external resources, CSP-safe)
INDEX_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>IBPAS</title><link rel="stylesheet" href="/app.css"></head>
<body><header><b>IBPAS</b><span id="mode" class="pill">--</span><span id="conn" class="pill">--</span><button id="logout" hidden>Log out</button></header>
<main id="login"><h2>Sign in</h2><input id="pw" type="password" autocomplete="current-password" placeholder="Password">
<button id="go">Sign in</button><p id="lmsg" class="warn"></p></main>
<main id="dash" hidden>
<section><h3>Alerts</h3><div id="alerts"></div></section>
<section><h3>Connection</h3><div id="connrows" class="kv"></div></section>
<section><h3>Sensors <small>(as reported; uncalibrated)</small></h3><div id="sensors" class="kv"></div></section>
<section><h3>Fingers / servos</h3><div id="fingers"></div></section>
<section id="ctl"><h3>Control</h3><p id="ctlmsg" class="note"></p>
<div class="row"><button id="bopen">OPEN</button><button id="bclose">CLOSE</button><button id="bhold" class="danger">HOLD</button></div>
<p class="note">HOLD stops the gateway from sending new angles. It does not cut servo power and is not an emergency stop.</p>
<div id="sliders"></div><button id="bsend">Send pose</button><div id="cmds"></div></section>
<section><h3>History</h3><select id="chan"></select><select id="win"><option value="300">5 min</option><option value="3600">1 h</option><option value="86400">24 h</option></select>
<canvas id="chart" width="600" height="220"></canvas><div id="hnote" class="note"></div></section>
<section><h3>Notes</h3><ul id="notes" class="note"></ul></section></main>
<script src="/app.js"></script></body></html>"""

APP_CSS = """*{box-sizing:border-box}body{margin:0;font:15px system-ui,sans-serif;background:#14161a;color:#e8e8e6}
header{display:flex;gap:8px;align-items:center;padding:10px 12px;background:#1d2026;position:sticky;top:0}
main{padding:10px 12px;max-width:760px;margin:auto}section{background:#1d2026;border:1px solid #333a44;border-radius:8px;padding:10px;margin:10px 0}
h3{margin:0 0 8px;font-size:15px;color:#4fd0e8}h2{color:#4fd0e8}small,.note{color:#9aa0a8;font-size:12px}
.pill{padding:2px 8px;border-radius:10px;background:#333a44;font-size:12px}.ok{background:#1f5c36}.warn{color:#ffb020}.bad{background:#7a2323}
button{background:#2b3340;color:#e8e8e6;border:1px solid #4a5566;border-radius:6px;padding:10px 14px;font-size:15px;margin:3px}
button:disabled{opacity:.4}.danger{background:#6b2222}.row{display:flex}.row button{flex:1}input,select{padding:9px;margin:3px;border-radius:6px;border:1px solid #4a5566;background:#14161a;color:#e8e8e6}
.kv div{display:flex;justify-content:space-between;border-bottom:1px solid #2a2f38;padding:3px 0}.bar{height:8px;background:#2a2f38;border-radius:4px}.bar i{display:block;height:8px;background:#4fd0e8;border-radius:4px}
.alert{padding:6px 8px;margin:4px 0;border-radius:6px;background:#3a2c10}.alert.ERROR,.alert.CRITICAL{background:#4a1a1a}.cmd{font-size:13px;padding:3px 0;border-bottom:1px solid #2a2f38}canvas{width:100%;background:#101216;border-radius:6px}"""

APP_JS = r"""(function(){
var csrf='',role='',timer=null,sliders=[];
function $(i){return document.getElementById(i)}
function el(t,txt,cls){var e=document.createElement(t);if(txt!==undefined)e.textContent=txt;if(cls)e.className=cls;return e}
function api(p,o){o=o||{};o.credentials='same-origin';o.headers=o.headers||{};if(o.body){o.headers['Content-Type']='application/json';o.headers['X-CSRF-Token']=csrf}
return fetch(p,o).then(function(r){return r.json().then(function(j){j._status=r.status;return j})})}
function kv(box,rows){box.textContent='';rows.forEach(function(r){var d=el('div');d.appendChild(el('span',r[0]));d.appendChild(el('b',r[1],r[2]));box.appendChild(d)})}
function show(auth){$('login').hidden=auth;$('dash').hidden=!auth;$('logout').hidden=!auth;if(!auth&&timer){clearInterval(timer);timer=null}}
function session(){api('/api/session').then(function(j){if(j.authenticated){csrf=j.csrf;role=j.role;start()}else show(false)})}
function start(){show(true);build();poll();if(!timer)timer=setInterval(poll,700)}
function build(){var s=$('sliders');if(s.childNodes.length)return;['Thumb','Index','Middle','Ring','Pinky'].forEach(function(n,i){var d=el('div');d.appendChild(el('span',n+' '));var r=document.createElement('input');r.type='range';r.min=0;r.max=100;r.value=0;r.id='sl'+i;var v=el('span','0');v.id='sv'+i;r.oninput=function(){v.textContent=r.value};d.appendChild(r);d.appendChild(v);s.appendChild(d)})}
function poll(){api('/api/state').then(function(j){if(j._status==401){show(false);return}render(j)}).catch(function(){$('conn').textContent='no link to gateway';$('conn').className='pill bad'})}
function render(j){var m=$('mode');m.textContent='mode '+j.system.mode;m.className='pill '+(j.system.mode=='HOLD'?'bad':j.system.mode=='MOBILE'?'':'ok');
var c=$('conn');c.textContent='serial '+j.serial.state;c.className='pill '+(j.serial.state=='CONNECTED'?'ok':'bad');
var a=$('alerts');a.textContent='';if(!j.alerts.length)a.appendChild(el('div','No active alerts','note'));j.alerts.forEach(function(x){a.appendChild(el('div',x.severity+': '+x.message,'alert '+x.severity))});
kv($('connrows'),[['Serial',j.serial.state+' '+j.serial.port+' @'+j.serial.baud],['Last frame age',fmt(j.serial.age_s,'s'),j.serial.age_s!==null&&j.serial.age_s>2?'warn':''],['Camera',j.camera.status+' '+j.camera.fps+' fps'],['Tracking',j.camera.tracking],['Remote control',j.system.remote_control_enabled?'enabled in config':'DISABLED in config'],['Web sessions',String(j.system.web_sessions)]]);
var s=j.sensors;kv($('sensors'),[['FSR raw',s.fsr.value===null?'--':String(s.fsr.value),s.fsr.quality=='OK'?'':'warn'],['FSR data',s.fsr.quality+' '+fmt(s.fsr.age_s,'s')],['IMU',s.imu.quality+' '+fmt(s.imu.age_s,'s'),s.imu.quality=='OK'?'':'warn'],['Roll/Pitch/Yaw (est.)',s.imu.ready?[s.imu.roll,s.imu.pitch,s.imu.yaw].join(' / ')+' deg':'--'],['Accel',s.imu.ready?[s.imu.ax,s.imu.ay,s.imu.az].join(' '):'--'],['Gyro',s.imu.ready?[s.imu.gx,s.imu.gy,s.imu.gz].join(' '):'--'],['Servo feedback',s.servo.quality+' '+fmt(s.servo.age_s,'s'),s.servo.quality=='OK'?'':'warn']]);
var f=$('fingers');f.textContent='';j.fingers.forEach(function(x){var d=el('div');d.appendChild(el('span',x.name+'  cmd '+(x.cmd===null?'--':x.cmd)+'  pwm '+(x.pwm===null?'--':x.pwm)+'  (~'+(x.nominal_deg===null?'--':x.nominal_deg)+' deg nominal)','note'));var b=el('div','','bar');var i=el('i');i.style.width=(x.nominal_deg===null?0:Math.min(100,x.nominal_deg/180*100))+'%';b.appendChild(i);d.appendChild(b);f.appendChild(d)});
var ctl=j.system.remote_control_enabled&&j.system.mode=='MOBILE'&&role=='operator';
$('ctlmsg').textContent=role!='operator'?'Read-only login: control is not available.':!j.system.remote_control_enabled?'Remote control is OFF in the gateway configuration.':j.system.mode!='MOBILE'?'Mode is '+j.system.mode+'. The local operator must switch the system to MOBILE at the PC.':'Remote control active. Limits: angle cap '+j.limits.angle_cap+', close = '+j.limits.close_angle+'.';
['bopen','bclose','bsend'].forEach(function(i){$(i).disabled=!ctl});$('bhold').disabled=role!='operator';
var cm=$('cmds');cm.textContent='';j.commands.forEach(function(x){cm.appendChild(el('div','#'+x.id+' '+x.action+' -> '+x.state+(x.reason?' ('+x.reason+')':'')+' | '+x.help,'cmd'))});
var n=$('notes');n.textContent='';j.notes.forEach(function(t){n.appendChild(el('li',t))})}
function fmt(v,u){return v===null?'--':v.toFixed(1)+u}
function send(action,angles){var b={action:action};if(angles)b.angles=angles;api('/api/command',{method:'POST',body:JSON.stringify(b)}).then(function(j){if(j._status!=200)alert(j.error||'refused')})}
function bind(){$('go').onclick=function(){api('/api/login',{method:'POST',body:JSON.stringify({password:$('pw').value})}).then(function(j){$('pw').value='';if(j.ok){csrf=j.csrf;role=j.role;start()}else $('lmsg').textContent=j.error||'failed'})};
$('pw').onkeydown=function(e){if(e.key=='Enter')$('go').click()};
$('logout').onclick=function(){api('/api/logout',{method:'POST',body:'{}'}).then(function(){show(false)})};
$('bopen').onclick=function(){send('open')};$('bclose').onclick=function(){if(confirm('Close the hand?'))send('close')};$('bhold').onclick=function(){send('hold')};
$('bsend').onclick=function(){var a=[];for(var i=0;i<5;i++)a.push(Number($('sl'+i).value));if(confirm('Send pose '+a.join(', ')+'?'))send('pose',a)};
['chan','win'].forEach(function(i){$(i).onchange=hist});hist.tried=0}
function hist(){var ch=$('chan').value;if(!ch)return;api('/api/history?channel='+encodeURIComponent(ch)+'&seconds='+$('win').value).then(function(j){draw(j.rows||[],j.unit||'');$('hnote').textContent=(j.rows||[]).length+' samples; quality flags other than OK are drawn as red dots'})}
function draw(rows){var c=$('chart'),g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);if(rows.length<2){g.fillStyle='#9aa0a8';g.fillText('no data',10,20);return}
var t0=rows[0][0],t1=rows[rows.length-1][0],lo=Infinity,hi=-Infinity;rows.forEach(function(r){lo=Math.min(lo,r[1]);hi=Math.max(hi,r[1])});if(hi==lo){hi+=1;lo-=1}
function X(t){return 36+(t-t0)/(t1-t0||1)*(c.width-44)}function Y(v){return c.height-14-(v-lo)/(hi-lo)*(c.height-28)}
g.strokeStyle='#4fd0e8';g.beginPath();rows.forEach(function(r,i){i?g.lineTo(X(r[0]),Y(r[1])):g.moveTo(X(r[0]),Y(r[1]))});g.stroke();
g.fillStyle='#ff5555';rows.forEach(function(r){if(r[2]!='OK'){g.beginPath();g.arc(X(r[0]),Y(r[1]),3,0,6.3);g.fill()}});
g.fillStyle='#9aa0a8';g.fillText(hi.toFixed(2),2,12);g.fillText(lo.toFixed(2),2,c.height-4)}
function chans(){api('/api/channels').then(function(j){var s=$('chan');(j.channels||[]).forEach(function(k){var o=el('option',k.label+' ['+k.unit+']');o.value=k.key;s.appendChild(o)});hist()})}
bind();session();setTimeout(function(){if(!$('dash').hidden)chans()},1200);setInterval(function(){if(!$('dash').hidden){if(!$('chan').options.length)chans();else hist()}},5000);
})();"""

SECURITY_HEADERS = {'X-Content-Type-Options': 'nosniff', 'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer',
                    'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                                               "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
                    'Cross-Origin-Resource-Policy': 'same-origin'}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


def make_handler(plat):
    import ipaddress

    cfg = plat.cfg

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version, sys_version, protocol_version, timeout = 'IBPAS', '', 'HTTP/1.1', 15

        def setup(self):
            super().setup()
            if isinstance(self.request, ssl.SSLSocket):
                self.request.settimeout(10)
                self.request.do_handshake()

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='application/json', extra=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(_clean(body), allow_nan=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype + ('; charset=utf-8' if ctype.startswith('text') or 'json' in ctype or 'javascript' in ctype else ''))
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            for k, v in {**SECURITY_HEADERS, **(extra or {})}.items():
                self.send_header(k, v)
            if plat.tls:
                self.send_header('Strict-Transport-Security', 'max-age=31536000')
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def _err(self, code, msg):
            self._send(code, {'ok': False, 'error': msg})

        def _host_ok(self):
            host = (self.headers.get('Host') or '').rsplit(':', 1)[0].strip('[]').lower()
            if host in ('localhost', '127.0.0.1', '::1') or host in cfg.allowed_hosts:
                return True
            try:
                ipaddress.ip_address(host)
                return True
            except ValueError:
                return False

        def _session(self):
            c = SimpleCookie(self.headers.get('Cookie', ''))
            return plat.auth.get(c['ibpas_session'].value) if 'ibpas_session' in c else None

        def _body(self):
            n = int(self.headers.get('Content-Length') or 0)
            if n > 4096:
                raise ValueError('request body too large')
            return json.loads(self.rfile.read(n) or b'{}') if n else {}

        def _guard(self, need_role=None, post=False):
            s = self._session()
            if not s:
                self._err(401, 'not authenticated')
                return None
            if need_role and s.role != need_role:
                self._err(403, f'{need_role} role required')
                return None
            if post:
                origin = self.headers.get('Origin')
                if origin and urllib.parse.urlparse(origin).netloc != (self.headers.get('Host') or ''):
                    self._err(403, 'cross-origin request refused')
                    return None
                if not hmac.compare_digest(self.headers.get('X-CSRF-Token', ''), s.csrf):
                    self._err(403, 'missing or invalid CSRF token')
                    return None
            return s

        def do_GET(self):
            try:
                if not self._host_ok():
                    return self._err(400, 'unexpected Host header')
                u = urllib.parse.urlparse(self.path)
                if u.path == '/':
                    return self._send(200, INDEX_HTML, 'text/html')
                if u.path == '/app.js':
                    return self._send(200, APP_JS, 'application/javascript')
                if u.path == '/app.css':
                    return self._send(200, APP_CSS, 'text/css')
                if u.path == '/api/session':
                    s = self._session()
                    return self._send(200, dict(authenticated=bool(s), role=s.role if s else None, csrf=s.csrf if s else None))
                s = self._guard()
                if not s:
                    return
                q = urllib.parse.parse_qs(u.query)
                if u.path == '/api/state':
                    if s.role == 'operator':
                        plat.broker.heartbeat()
                    return self._send(200, plat.public_state(s.role))
                if u.path == '/api/channels':
                    return self._send(200, dict(channels=[dict(key=k, label=v[0], unit=v[1]) for k, v in CHANNELS.items() if not k.startswith('age.')]))
                if u.path == '/api/history':
                    ch = q.get('channel', [''])[0]
                    if ch not in CHANNELS:
                        return self._err(400, 'unknown channel')
                    sec = float(np.clip(float(q.get('seconds', ['300'])[0]), 5, plat.cfg.retention_days * 86400))
                    rows = plat.data.history(ch, sec)
                    return self._send(200, dict(ok=True, channel=ch, unit=CHANNELS[ch][1], source=CHANNELS[ch][2], rows=[list(r) for r in rows]))
                if u.path == '/api/events':
                    n = int(np.clip(int(q.get('n', ['60'])[0]), 1, 300))
                    return self._send(200, dict(ok=True, events=[list(r) for r in plat.data.recent_events(n)]))
                if u.path == '/api/commands':
                    return self._send(200, dict(ok=True, commands=[c.public() | dict(help=STATE_HELP[c.state]) for c in plat.broker.recent]))
                return self._err(404, 'not found')
            except (ValueError, KeyError) as e:
                self._err(400, f'bad request: {e}')
            except Exception as e:
                plat.app.events.error(f'web GET {self.path[:40]}: {type(e).__name__}: {e}')
                self._err(500, 'internal error')

        do_HEAD = do_GET

        def do_POST(self):
            try:
                if not self._host_ok():
                    return self._err(400, 'unexpected Host header')
                path = urllib.parse.urlparse(self.path).path
                if path == '/api/login':
                    body = self._body()
                    res = plat.auth.login(self.client_address[0], body.get('password'))
                    if not res['ok']:
                        return self._err(res['code'], res['error'])
                    s = res['session']
                    cookie = f'ibpas_session={s.token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={plat.cfg.session_max_s}' + ('; Secure' if plat.tls else '')
                    return self._send(200, dict(ok=True, role=s.role, csrf=s.csrf), extra={'Set-Cookie': cookie})
                if path == '/api/logout':
                    s = self._guard(post=True)
                    if s:
                        plat.auth.logout(s.token)
                        self._send(200, {'ok': True}, extra={'Set-Cookie': 'ibpas_session=; Max-Age=0; Path=/; HttpOnly; SameSite=Strict'})
                    return
                if path == '/api/command':
                    s = self._guard('operator', post=True)
                    if not s:
                        return
                    body = self._body()
                    cmd = plat.broker.submit_mobile(str(body.get('action', '')), body.get('angles'), s.role, self.client_address[0])
                    return self._send(200, dict(ok=cmd.state not in ('REJECTED',), id=cmd.id, state=cmd.state, reason=cmd.reason, help=STATE_HELP[cmd.state],
                                                error=cmd.reason if cmd.state == 'REJECTED' else None))
                if path == '/api/mode':
                    s = self._guard('operator', post=True)
                    if not s:
                        return
                    if self._body().get('mode') != 'HOLD':
                        return self._err(403, 'only HOLD can be requested remotely; other modes are set at the PC')
                    ok, why = plat.broker.set_mode('HOLD', 'mobile')
                    return self._send(200, dict(ok=ok, mode=plat.broker.mode, reason=why))
                return self._err(404, 'not found')
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self._err(400, f'bad request: {e}')
            except Exception as e:
                plat.app.events.error(f'web POST {self.path[:40]}: {type(e).__name__}: {e}')
                self._err(500, 'internal error')

    return Handler


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, tls_ctx=None):
        self.tls_ctx = tls_ctx
        super().__init__(addr, handler)

    def get_request(self):
        sock, addr = self.socket.accept()
        if self.tls_ctx:
            sock = self.tls_ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def handle_error(self, request, client_address):
        pass


# ============================================================ platform wiring
class Platform:
    """Creates every service around an existing core.App and wires them together (single serial owner stays in App.link)."""

    def __init__(self, app, cfg: PlatformConfig, env=None):
        env = os.environ if env is None else env
        self.app, self.cfg, self.tls, self.web, self._thread = app, cfg, bool(cfg.tls_cert), None, None
        self.quality = QualityChecker()
        self.data = DataService(cfg, self.quality)
        provider, to = build_sms_provider(cfg, env)
        self.sms = SmsService(cfg, provider, to, self.data, app.events)
        self.alerts = AlertBus(app.events, self.data, self.sms)
        self.broker = CommandBroker(cfg, app, self.data, self.alerts)
        self.faults = FaultMonitor(app, cfg, self.alerts, self.data)
        self.emg = EmgPipeline()
        pw, self.generated_password = env.get('IBPAS_WEB_PASSWORD'), None
        if not pw:
            pw = self.generated_password = secrets.token_urlsafe(12)
        self.auth = AuthManager(cfg, app.events, pw, env.get('IBPAS_WEB_VIEW_PASSWORD'))
        self.started = False

    def start(self, with_web=True):
        self.data.start()
        self.sms.start()
        self.app.store.listeners.append(self.data.on_sample)
        self.app.events.listeners.append(self.data.on_event)
        self.app.gate.sender = self.broker.write_vision
        self.broker.start()
        self.faults.start()
        if with_web:
            ctx = None
            if self.tls:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                ctx.load_cert_chain(self.cfg.tls_cert, self.cfg.tls_key)
            self.web = _Server((self.cfg.host, self.cfg.web_port), make_handler(self), ctx)
            self._thread = threading.Thread(target=self.web.serve_forever, kwargs={'poll_interval': 0.2}, name='web-server', daemon=True)
            self._thread.start()
            self.app.events.info(f'web dashboard: {"https" if self.tls else "http"}://{self.cfg.host}:{self.port}/')
        self.started = True

    @property
    def port(self):
        return self.web.server_address[1] if self.web else None

    def stop(self):
        if not self.started:
            return
        self.started = False
        self.broker.set_mode('HOLD', 'shutdown')
        if self.web:
            self.web.shutdown()
            self.web.server_close()
            self._thread.join(timeout=3.0)
        self.faults.stop()
        self.broker.stop()
        self.sms.stop()
        for lst, fn in ((self.app.store.listeners, self.data.on_sample), (self.app.events.listeners, self.data.on_event)):
            if fn in lst:
                lst.remove(fn)
        self.data.flush()
        self.data.close()

    def public_state(self, role):
        a, now = self.app, time.monotonic()
        dev, cam = a.dev.snapshot(), a.cam.snapshot()
        im = dev['imu']
        age = lambda k: round(now - dev['rx'][k], 2) if dev['rx'][k] else None
        qual = lambda ag, st: 'NO_DATA' if ag is None else ('STALE' if ag > st else 'OK')
        servo = dev['servo']
        nominal = ([round(float(v), 1) for v in np.clip((np.asarray(servo, float) - SERVO_MIN) / (SERVO_MAX - SERVO_MIN) * 180.0, 0, 180)]
                   if servo else [None] * 5)
        pose = self.broker.last_pose
        trk = a.cam.snapshot()
        tstate = 'no hand yet' if trk['angles'] is None else ('tracked' if now - trk['angles_t'] < core.TRACK_OK_S else 'lost')
        return dict(
            ok=True, role=role, t=time.time(),
            system=dict(mode=self.broker.mode, remote_control_enabled=self.cfg.remote_control_enabled, web_sessions=self.auth.count(),
                        tx_gate=a.gate.status(now)),
            serial=dict(state=a.link.state, port=a.link.port_name, baud=a.link.baud, error=a.link.error, age_s=age('ANY')),
            camera=dict(status=a.cam.status, fps=round(cam['fps'], 1), tracking=tstate),
            sensors=dict(fsr=dict(value=dev['fsr_raw'], age_s=age('FSR'), quality=qual(age('FSR'), STALE_FSR_S), note='raw firmware units, not calibrated to force'),
                         imu=dict(ready=bool(im['ready']), age_s=age('IMU'), quality=qual(age('IMU'), STALE_IMU_S), ax=round(im['ax'], 2), ay=round(im['ay'], 2),
                                  az=round(im['az'], 2), gx=round(im['gx'], 2), gy=round(im['gy'], 2), gz=round(im['gz'], 2), roll=round(im['roll'], 1),
                                  pitch=round(im['pitch'], 1), yaw=round(im['yaw'], 1), read_errors=im['read_errors']),
                         servo=dict(pwm=servo, age_s=age('SERVO'), quality=qual(age('SERVO'), STALE_SERVO_S))),
            fingers=[dict(name=FINGER_NAMES[i].title(), cmd=pose[i] if pose else None, pwm=servo[i] if servo else None, nominal_deg=nominal[i]) for i in range(5)],
            alerts=[dict(key=x['key'], severity=x['severity'], message=x['message'], since_s=round(time.time() - x['since'])) for x in self.alerts.snapshot()],
            commands=[c.public() | dict(help=STATE_HELP[c.state]) for c in list(self.broker.recent)[:8]],
            limits=dict(angle_cap=self.cfg.mobile_angle_cap, close_angle=self.cfg.mobile_close_angle),
            notes=['FSR, IMU and servo values are shown exactly as the firmware reports them; units are not verified.',
                   'Servo degrees are a nominal mapping of PWM counts (110..500 -> 0..180) and are not calibrated.',
                   'A command is never "confirmed": OBSERVED means servo feedback changed afterwards.',
                   'Research prototype - not a medical device. Test unloaded and away from people.'])


# ============================================================ desktop integration
class PlatformApp(core.App):
    """The IBPAS VISION X desktop dashboard with the platform attached."""

    def __init__(self, args, cfg, **kw):
        super().__init__(args, **kw)
        self.platform = Platform(self, cfg)

    def start(self):
        self.platform.start()
        p = self.platform
        scheme = 'https' if p.tls else 'http'
        self.events.info(f'mobile dashboard: {scheme}://{cfg_host_for_display(p.cfg)}:{p.port}/   (control mode VISION; press M to cycle VISION/MOBILE/HOLD)')
        if p.generated_password:
            print(f'\n  One-time web password (set IBPAS_WEB_PASSWORD to choose your own): {p.generated_password}\n')
        super().start()

    def build_snapshot(self, now):
        snap = super().build_snapshot(now)
        p = self.platform
        snap['chips'] += [('CTRL ' + p.broker.mode, {'VISION': 'off', 'MOBILE': 'warn', 'HOLD': 'bad'}[p.broker.mode]),
                          (f'WEB {p.auth.count()}', 'ok' if p.web else 'off'),
                          (f'ALERTS {len(p.alerts.active)}', 'warn' if p.alerts.active else 'ok')]
        return snap

    def handle_key(self, key):
        if key == ord('m'):
            order = CommandBroker.MODES
            nxt = order[(order.index(self.platform.broker.mode) + 1) % 3]
            ok, why = self.platform.broker.set_mode(nxt, 'local operator')
            if not ok:
                self.events.warn(f'cannot enter {nxt}: {why}')
            return True
        return super().handle_key(key)

    def close(self):
        super().close()
        self.platform.stop()


def cfg_host_for_display(cfg):
    return cfg.host if cfg.host not in ('0.0.0.0', '') else (local_ip() or '127.0.0.1')


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))           # no packet is sent
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


# ============================================================ tools: certificate, templates, backup / rollback
def make_self_signed_cert(cert_path, key_path, hostnames=('localhost',), ips=('127.0.0.1',)):
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'ibpas-local')])
    san = [x509.DNSName(h) for h in hostnames] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]
    now = datetime.now(__import__('datetime').timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - __import__('datetime').timedelta(minutes=5)).not_valid_after(now + __import__('datetime').timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName(san), critical=False).sign(key, hashes.SHA256()))
    open(cert_path, 'wb').write(cert.public_bytes(serialization.Encoding.PEM))
    open(key_path, 'wb').write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass


def write_templates(folder='.'):
    out = []
    for name, text in (('ibpas_config.example.json', json.dumps(CONFIG_TEMPLATE, indent=2)), ('env.example.txt', ENV_TEMPLATE)):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            out.append(f'{path}: already exists, left untouched')
        else:
            open(path, 'w', encoding='utf-8').write(text + '\n')
            out.append(f'{path}: written')
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def backup_file(path, backup_dir='backups'):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    os.makedirs(backup_dir, exist_ok=True)
    dst = os.path.join(backup_dir, f'{os.path.basename(path)}.{datetime.now().strftime("%Y%m%d_%H%M%S")}.bak')
    shutil.copy2(path, dst)
    digest = _sha256(path)
    if _sha256(dst) != digest:
        os.remove(dst)
        raise IOError('backup verification failed (hash mismatch)')
    open(dst + '.sha256', 'w').write(digest + '\n')
    return dst, digest


def rollback_file(backup_path, target):
    side = backup_path + '.sha256'
    want = open(side).read().strip() if os.path.exists(side) else None
    if want and _sha256(backup_path) != want:
        raise IOError('backup file does not match its recorded SHA-256; refusing to restore')
    kept = None
    if os.path.exists(target):
        kept = f'{target}.replaced_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        shutil.copy2(target, kept)
    shutil.copy2(backup_path, target)
    if _sha256(target) != _sha256(backup_path):
        raise IOError('restored file does not match the backup')
    return kept


# ============================================================ headless mode
def run_headless(app, plat, args):
    plat.start()
    p = plat
    print(f'\nIBPAS platform running without a window. Web: {"https" if p.tls else "http"}://{cfg_host_for_display(p.cfg)}:{p.port}/')
    if p.generated_password:
        print(f'One-time web password (set IBPAS_WEB_PASSWORD to choose your own): {p.generated_password}')
    if not args.no_camera:
        app.cam.start()
    if args.port:
        app.refresh_ports()
        app.toggle_serial()
    print('Console commands: status | mode vision|mobile|hold | connect | disconnect | quit\n')
    stop = threading.Event()

    def console():
        for line in sys.stdin:
            w = line.strip().lower().split()
            if not w:
                continue
            if w[0] == 'quit':
                stop.set()
                return
            if w[0] == 'mode' and len(w) > 1:
                ok, why = p.broker.set_mode(w[1].upper(), 'console')
                print('ok' if ok else f'refused: {why}')
            elif w[0] == 'connect':
                app.refresh_ports()
                app.toggle_serial() if app.link.state not in ('CONNECTED', 'CONNECTING') else None
            elif w[0] == 'disconnect':
                app.toggle_serial() if app.link.state in ('CONNECTED', 'CONNECTING') else None
            elif w[0] == 'status':
                s = p.public_state('operator')
                print(json.dumps(_clean({k: s[k] for k in ('system', 'serial', 'camera', 'alerts')}), indent=1))

    if sys.stdin and sys.stdin.isatty():
        threading.Thread(target=console, name='console', daemon=True).start()
    try:
        while not stop.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


# ============================================================ SELF-TEST
class _StreamPort:
    """Fake Arduino: streams FSR / SERVO / IMU lines continuously; values can be changed by the test."""

    def __init__(self):
        self.fsr, self.pwm, self.alive, self.written, self.closed = 0.0, [150, 150, 150, 150, 150], True, [], False
        self.in_waiting, self._t0, self._nx = 0, time.monotonic(), dict(f=0.0, s=0.0, i=0.0)

    def read(self, n):
        time.sleep(0.01)
        t = time.monotonic()
        if not self.alive:
            return b''
        if t >= self._nx['f']:
            self._nx['f'] = t + 0.02
            return f'FSR:{self.fsr:.3f}\n'.encode()
        if t >= self._nx['s']:
            self._nx['s'] = t + 0.05
            return ('SERVO,' + ','.join(str(int(p)) for p in self.pwm) + '\n').encode()
        if t >= self._nx['i']:
            self._nx['i'] = t + 0.05
            return f'IMU,{int((t - self._t0) * 1000)},0.1,0.2,9.7,1,2,3,4,5\n'.encode()
        return b''

    def write(self, b):
        self.written.append(b.decode())
        for ln in b.decode().splitlines():
            if ln.startswith('ANGLES,'):                       # servo feedback follows the command (test fixture only)
                self.pwm = [int(110 + int(a) / 180 * 390) for a in ln.split(',')[1:]]

    def close(self):
        self.closed = True


def run_selftest():
    import traceback
    results = []
    tmp = tempfile.mkdtemp(prefix='ibpas_test_')

    def check(name, fn):
        try:
            fn()
            results.append((name, True))
            print(f'  PASS  {name}')
        except Exception as e:                                         # noqa: BLE001
            results.append((name, False))
            print(f'  FAIL  {name}: {type(e).__name__}: {e}')
            traceback.print_exc()

    def wait_for(cond, timeout=5.0, step=0.02):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond():
                return True
            time.sleep(step)
        return False

    def make(cfg_over=None, env=None, tls=None, port=None, start_web=True, connect=True):
        import types
        cfg = PlatformConfig(db_path=os.path.join(tmp, f'db_{time.time_ns()}.sqlite3'), web_port=0, **(cfg_over or {}))
        if tls:
            cfg.tls_cert, cfg.tls_key = tls
        cfg.validate()
        ns = types.SimpleNamespace(cam=0, port=None, baud=115200, hand_params=None, export_dir=tmp, quiet=True, mode='WORKBENCH',
                                   no_camera=True, cad_map=None)
        sp = port or _StreamPort()
        app = core.App(ns, port_factory=lambda p, b: sp, settle_s=0.05, capture_factory=lambda i: core._FakeCap(), backend_factory=core._FakeBackend)
        plat = Platform(app, cfg, env={'IBPAS_WEB_PASSWORD': 'op-pass-123', 'IBPAS_WEB_VIEW_PASSWORD': 'view-pass-456', **(env or {})})
        plat.start(with_web=start_web)
        if connect:
            app.link.connect('COM_T', 115200)
            assert wait_for(lambda: app.link.connected and app.dev.counts['SERVO'] > 2), 'fake Arduino did not connect'
        return app, plat, sp

    def shut(app, plat):
        plat.stop()
        app.close()

    # ---------------------------------------------------------------- tests
    def t_config():
        PlatformConfig().validate()
        for bad in (dict(mobile_angle_cap=200), dict(ramp_dps=0), dict(sms_min_severity='LOUD'), dict(host='0.0.0.0')):
            try:
                PlatformConfig(**bad).validate()
                raise AssertionError(f'accepted {bad}')
            except ConfigError:
                pass
        PlatformConfig(host='0.0.0.0', allow_insecure_lan=True).validate()
        p = os.path.join(tmp, 'c.json')
        json.dump({'web_port': 9000, 'remote_control_enabled': True}, open(p, 'w'))
        assert PlatformConfig.load(p).web_port == 9000
        json.dump({'twilio_auth_token': 'x'}, open(p, 'w'))
        for payload in ({'twilio_auth_token': 'x'}, {'nonsense': 1}):
            json.dump(payload, open(p, 'w'))
            try:
                PlatformConfig.load(p)
                raise AssertionError('bad config accepted')
            except ConfigError:
                pass
        assert len(write_templates(os.path.join(tmp))) == 2
        keys = json.load(open(os.path.join(tmp, 'ibpas_config.example.json')))
        assert not [k for k in keys if any(s in k.lower() for s in ('password', 'token', 'secret', 'auth', 'api_key'))], 'secret-like key in template'
        PlatformConfig.load(os.path.join(tmp, 'ibpas_config.example.json'))

    def t_quality():
        q = QualityChecker(gap_s=1.0)
        assert q.check('servo.0', 100, 0.0) == 'OK' and q.check('servo.0', 9999, 0.1) == 'OUT_OF_RANGE'
        assert q.check('servo.0', 100, 5.0) == 'GAP' and q.check('fsr.raw', float('nan'), 0.0) == 'NONFINITE'
        assert q.check('target.index', 200, 0.0) == 'OUT_OF_RANGE' and q.check('fsr.raw', 3.0, 0.1) == 'OK'

    def t_data_service():
        app, plat, sp = make(start_web=False)
        sp.fsr = 1.25
        time.sleep(1.2)
        plat.data.on_sample('servo.0', 99999, time.monotonic(), time.time())          # flagged samples are always kept
        t0 = time.perf_counter()
        for i in range(30000):                                                         # flood of flagged samples: must never block the caller
            plat.data.on_sample('servo.1', 99999.0, time.monotonic() + i * 1e-6, time.time())
        assert time.perf_counter() - t0 < 3.0, 'producer blocked'
        plat.data.flush()
        h = plat.data.history('fsr.raw', 60)
        assert h and any(abs(r[1] - 1.25) < 1e-6 for r in h) and plat.data.written > 20
        assert any(r[2] == 'OUT_OF_RANGE' for r in plat.data.history('servo.0', 60)), 'quality flag not stored'
        assert plat.data.recent_events(20), 'events not stored'
        try:
            plat.data.history('nope', 5)
            raise AssertionError('unknown channel accepted')
        except KeyError:
            pass
        shut(app, plat)
        # retention purge on start
        import sqlite3 as sq
        con = sq.connect(plat.cfg.db_path)
        con.execute('INSERT INTO telemetry VALUES(?,?,?,?,?,?)', (time.time() - 40 * 86400, 'fsr.raw', 1, 'raw', 's', 'OK'))
        con.commit(); con.close()
        d2 = DataService(plat.cfg)
        d2.start()
        assert not any(r[0] < time.time() - 20 * 86400 for r in d2._read('SELECT t_wall FROM telemetry'))
        d2.close()

    def t_allowlist():
        app, plat, sp = make(start_web=False)
        b = plat.broker
        assert b.allowlisted('HELLO')[0] and b.allowlisted('ANGLES,0,10,20,30,180')[0]
        for bad in ('ANGLES,0,10,20,30,181', 'ANGLES,1,2,3', 'ANGLES,a,b,c,d,e', 'MODE,CAM', 'MODE,IMU', 'RESET', 'ANGLES,1,2,3,4,5\nHELLO', 'angles,1,2,3,4,5', ''):
            assert not b.allowlisted(bad)[0], bad
        b.cfg.allow_mode_commands = True
        assert b.allowlisted('MODE,CAM')[0] and not b.allowlisted('MODE,EVIL')[0]
        shut(app, plat)

    def t_broker_modes_and_safety():
        app, plat, sp = make(dict(remote_control_enabled=True, ramp_dps=300.0, heartbeat_s=0.6, command_min_interval_s=0.0, observe_s=1.0))
        b = plat.broker
        # vision may write only in VISION mode; mobile only in MOBILE
        assert b.write('vision', 'ANGLES,0,0,0,0,0')[0] and not b.write('mobile', 'ANGLES,0,0,0,0,0')[0]
        assert not b.write('vision', 'MODE,CAM')[0]
        ok, why = b.set_mode('MOBILE', 'test')
        assert ok, why
        assert not b.write('vision', 'ANGLES,5,5,5,5,5')[0] and b.write('mobile', 'ANGLES,0,0,0,0,0')[0]
        # open works, ramp steps are bounded, final state observed from feedback
        sent0 = len(sp.written)
        sp.pwm = [300] * 5                                   # hand currently ~87 deg by nominal map
        b.last_pose = None
        time.sleep(0.25)
        keep = threading.Event()
        threading.Thread(target=lambda: [(b.heartbeat(), time.sleep(0.2)) for _ in iter(keep.is_set, True)], name='hb-test', daemon=True).start()
        cmd = b.submit_mobile('open', None, 'op', '127.0.0.1')
        assert cmd.state in ('PENDING', 'EXECUTING'), (cmd.state, cmd.reason)
        assert wait_for(lambda: cmd.state in ('OBSERVED', 'NO_FEEDBACK', 'ABORTED'), 6), cmd.state
        assert cmd.state == 'OBSERVED', (cmd.state, cmd.reason)
        angs = [[int(x) for x in w.strip().split(',')[1:]] for w in sp.written[sent0:] if w.startswith('ANGLES')]
        assert angs and angs[-1] == [0] * 5
        steps = [max(abs(a - b_) for a, b_ in zip(x, y)) for x, y in zip(angs, angs[1:])]
        assert max(steps or [0]) <= 300 * 0.2 + 1, f'ramp step too large {max(steps)}'
        # caps, bad payloads, rate of rejection reasons
        for payload, frag in (('pose', [0, 0, 0, 0, 101]), ('pose', [0, 0, 0]), ('pose', ['a'] * 5), ('pose', [True] * 5), ('fly', None)):
            c = b.submit_mobile(payload, frag, 'op', 'ip')
            assert c.state == 'REJECTED', (payload, frag, c.state)
        # FSR overload blocks closing but not opening
        sp.fsr = 9.0
        assert wait_for(lambda: (plat.app.dev.snapshot()['fsr_raw'] or 0) >= 9.0)
        c = b.submit_mobile('close', None, 'op', 'ip')
        assert c.state == 'REJECTED' and 'overload' in c.reason, (c.state, c.reason)
        assert b.submit_mobile('open', None, 'op', 'ip').state != 'REJECTED'
        assert wait_for(lambda: b.active is None, 5)
        sp.fsr = 0.0
        time.sleep(0.2)
        # stale telemetry blocks commands
        sp.alive = False
        assert wait_for(lambda: not b._telemetry_ok()[0], 5)
        c = b.submit_mobile('close', None, 'op', 'ip')
        assert c.state == 'REJECTED' and 'stale' in c.reason, (c.state, c.reason)
        sp.alive = True
        assert wait_for(lambda: b._telemetry_ok()[0], 5)
        # expiry
        b.cfg.command_ttl_s = 0.0
        c = b.submit_mobile('close', None, 'op', 'ip')
        assert wait_for(lambda: c.state in ('EXPIRED', 'REJECTED', 'ABORTED'), 3) and c.state == 'EXPIRED', (c.state, c.reason)
        b.cfg.command_ttl_s = 3.0
        keep.set()
        time.sleep(0.3)
        # heartbeat watchdog drops to HOLD and HOLD blocks motion from every source
        b.heartbeat()
        assert wait_for(lambda: b.mode == 'HOLD', 4), 'watchdog did not engage HOLD'
        assert 'control_watchdog' in plat.alerts.active
        assert not b.write('mobile', 'ANGLES,1,1,1,1,1')[0] and not b.write('vision', 'ANGLES,1,1,1,1,1')[0]
        assert b.submit_mobile('open', None, 'op', 'ip').state == 'REJECTED'
        assert b.submit_mobile('hold', None, 'op', 'ip').state == 'DONE'
        # remote control disabled in config
        b.cfg.remote_control_enabled = False
        assert not b.set_mode('MOBILE', 'test')[0]
        plat.data.flush()
        assert plat.data.recent_commands(30), 'commands not logged to the database'
        shut(app, plat)

    def t_hold_aborts_motion():
        app, plat, sp = make(dict(remote_control_enabled=True, ramp_dps=20.0, command_min_interval_s=0.0))
        b = plat.broker
        sp.pwm = [110] * 5
        b.last_pose = [0] * 5
        b.last_pose_t = time.monotonic()
        assert b.set_mode('MOBILE', 't')[0]
        c = b.submit_mobile('pose', [90] * 5, 'op', 'ip')
        assert wait_for(lambda: c.state == 'EXECUTING', 3)
        b.heartbeat()
        n = len(sp.written)
        b.set_mode('HOLD', 'test')
        assert c.state == 'ABORTED'
        time.sleep(0.4)
        assert len([w for w in sp.written[n:] if w.startswith('ANGLES')]) == 0, 'motion continued after HOLD'
        shut(app, plat)

    def t_gate_routes_through_broker():
        app, plat, sp = make(start_web=False)
        n = len(sp.written)
        g = app.gate
        g.enabled, g.suspended, g._tracked_since = True, False, time.monotonic() - 5
        assert g.update(True, [10, 20, 30, 40, 50], time.monotonic() + 1)
        assert sp.written[-1] == 'ANGLES,10,20,30,40,50\n'
        plat.broker.set_mode('HOLD', 't')
        assert g.update(True, [10, 20, 30, 40, 50], time.monotonic() + 2) is False and plat.broker.counts['vision_rejected'] >= 1
        shut(app, plat)

    def t_faults():
        app, plat, sp = make(dict(serial_stale_s=0.5), start_web=False)
        fm = plat.faults
        assert not fm.evaluate()['serial_timeout']
        sp.alive = False
        time.sleep(0.8)
        c = fm.evaluate()
        assert c['serial_timeout'] and 'serial_timeout' in plat.alerts.active
        sp.alive = True
        assert wait_for(lambda: not fm.evaluate()['serial_timeout'], 3)
        assert wait_for(lambda: (fm.evaluate(), 'serial_timeout' not in plat.alerts.active)[1], 8), 'alert did not clear after recovery'
        sp.fsr = 9.9
        time.sleep(0.9)
        fm.evaluate()
        time.sleep(0.7)
        assert fm.evaluate()['fsr_overload'] and 'fsr_overload' in plat.alerts.active
        app.link.disconnect()
        assert fm.evaluate()['serial_disconnected']
        app.cam.status = 'FAILED'
        assert fm.evaluate()['camera_failure']
        app.cam.status = 'STOPPED'
        shut(app, plat)

    class Client:
        def __init__(self, port, tls=False):
            self.port, self.tls, self.cookie, self.csrf = port, tls, None, ''

        def req(self, method, path, body=None, headers=None, csrf=True):
            conn = (http.client.HTTPSConnection('127.0.0.1', self.port, context=ssl._create_unverified_context(), timeout=10) if self.tls
                    else http.client.HTTPConnection('127.0.0.1', self.port, timeout=10))
            h = dict(headers or {})
            if self.cookie:
                h['Cookie'] = self.cookie
            if body is not None:
                h['Content-Type'] = 'application/json'
                if csrf and self.csrf:
                    h['X-CSRF-Token'] = self.csrf
            conn.request(method, path, json.dumps(body) if body is not None else None, h)
            r = conn.getresponse()
            raw = r.read()
            sc = r.getheader('Set-Cookie')
            if sc and 'ibpas_session=' in sc and 'Max-Age=0' not in sc:
                self.cookie = sc.split(';')[0]
            conn.close()
            try:
                js = json.loads(raw)
            except ValueError:
                js = {'raw': raw[:80]}
            return r.status, js, r

        def login(self, pw):
            st, js, r = self.req('POST', '/api/login', {'password': pw})
            if st == 200:
                self.csrf = js['csrf']
            return st, js, r

    def t_web_security():
        app, plat, sp = make(dict(remote_control_enabled=True, login_max_failures=3, login_lockout_s=2, command_min_interval_s=0.0, ramp_dps=300.0))
        c = Client(plat.port)
        st, js, r = c.req('GET', '/')
        assert st == 200
        assert 'default-src' in r.getheader('Content-Security-Policy') and r.getheader('X-Frame-Options') == 'DENY'
        for path in ('/api/state', '/api/history?channel=fsr.raw', '/api/events', '/api/commands', '/api/channels'):
            assert c.req('GET', path)[0] == 401, path
        assert c.req('POST', '/api/command', {'action': 'open'})[0] == 401
        assert c.req('GET', '/api/state', headers={'Host': 'evil.example.com'})[0] == 400, 'DNS-rebinding host accepted'
        # wrong passwords, then lockout (even the right password is refused while locked)
        assert c.login('wrong')[0] == 401 and c.login('wrong2')[0] == 401 and c.login('wrong3')[0] == 401
        assert c.login('op-pass-123')[0] == 429
        time.sleep(2.3)
        st, js, r = c.login('op-pass-123')
        assert st == 200 and js['role'] == 'operator' and 'HttpOnly' in r.getheader('Set-Cookie') and 'SameSite=Strict' in r.getheader('Set-Cookie')
        assert 'Secure' not in r.getheader('Set-Cookie'), 'Secure flag on plain HTTP'
        st, js, _ = c.req('GET', '/api/state')
        assert st == 200 and js['system']['mode'] == 'VISION' and len(js['fingers']) == 5 and js['sensors']['fsr']['note']
        assert js['sensors']['fsr']['quality'] == 'OK' and 'not calibrated' in js['sensors']['fsr']['note']
        assert json.dumps(js).count('op-pass') == 0
        st, js, _ = c.req('GET', '/api/history?channel=fsr.raw&seconds=60')
        assert st == 200 and js['unit'] == 'raw' and 'uncalibrated' in js['source']
        assert c.req('GET', '/api/history?channel=../../etc/passwd')[0] == 400
        # CSRF / origin / body limits / malformed JSON
        assert c.req('POST', '/api/command', {'action': 'open'}, csrf=False)[0] == 403
        assert c.req('POST', '/api/command', {'action': 'open'}, headers={'Origin': 'http://evil.example'})[0] == 403
        assert c.req('POST', '/api/command', {'x': 'y' * 6000})[0] == 400
        conn = http.client.HTTPConnection('127.0.0.1', plat.port, timeout=5)
        conn.request('POST', '/api/command', '{not json', {'Cookie': c.cookie, 'X-CSRF-Token': c.csrf, 'Content-Type': 'application/json', 'Content-Length': '9'})
        assert conn.getresponse().status == 400
        # command flow: refused while in VISION mode, accepted after local switch to MOBILE
        st, js, _ = c.req('POST', '/api/command', {'action': 'open'})
        assert st == 200 and js['state'] == 'REJECTED' and 'MOBILE' in js['reason']
        assert c.req('POST', '/api/mode', {'mode': 'MOBILE'})[0] == 403, 'remote mode escalation allowed'
        assert plat.broker.set_mode('MOBILE', 'local test')[0]
        sp.pwm = [300] * 5
        time.sleep(0.25)
        st, js, _ = c.req('POST', '/api/command', {'action': 'open'})
        assert st == 200 and js['state'] in ('PENDING', 'EXECUTING') and 'help' in js, js
        assert wait_for(lambda: plat.broker.active is None, 6)
        st, js, _ = c.req('GET', '/api/state')
        assert js['commands'][0]['state'] in ('OBSERVED', 'NO_FEEDBACK', 'SENT') and js['commands'][0]['help']
        st, js, _ = c.req('POST', '/api/command', {'action': 'pose', 'angles': [0, 0, 0, 0, 500]})
        assert js['state'] == 'REJECTED' and 'cap' in js['reason']
        # HOLD from the phone is allowed and sticks
        st, js, _ = c.req('POST', '/api/command', {'action': 'hold'})
        assert js['state'] == 'DONE' and js['ok']
        assert plat.broker.mode == 'HOLD'
        assert c.req('POST', '/api/command', {'action': 'open'})[1]['state'] == 'REJECTED'
        # viewer role: read only
        v = Client(plat.port)
        assert v.login('view-pass-456')[1]['role'] == 'viewer'
        assert v.req('GET', '/api/state')[0] == 200 and v.req('POST', '/api/command', {'action': 'hold'})[0] == 403
        # logout kills the session
        assert c.req('POST', '/api/logout', {})[0] == 200
        assert c.req('GET', '/api/state')[0] == 401
        # idle expiry
        plat.cfg.session_idle_s = 0
        time.sleep(0.05)
        assert v.req('GET', '/api/state')[0] == 401, 'idle session did not expire'
        shut(app, plat)

    def t_tls():
        cert, key = os.path.join(tmp, 'c.pem'), os.path.join(tmp, 'k.pem')
        make_self_signed_cert(cert, key, ('localhost',), ('127.0.0.1',))
        app, plat, sp = make(dict(host='127.0.0.1'), tls=(cert, key))
        c = Client(plat.port, tls=True)
        st, js, r = c.login('op-pass-123')
        assert st == 200 and 'Secure' in r.getheader('Set-Cookie') and r.getheader('Strict-Transport-Security')
        assert c.req('GET', '/api/state')[0] == 200
        try:
            conn = http.client.HTTPConnection('127.0.0.1', plat.port, timeout=3)
            conn.request('GET', '/api/state')
            resp = conn.getresponse()
            assert resp.status != 200, 'plain HTTP served on a TLS port'
        except (http.client.HTTPException, ConnectionError, OSError):
            pass
        shut(app, plat)

    def _mock_sms(script):
        calls = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get('Content-Length', 0))).decode()
                calls.append(('POST', self.path, self.headers.get('Authorization', ''), body))
                out = json.dumps(script['post']).encode()
                self.send_response(script.get('post_code', 201))
                self.send_header('Content-Length', str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self):
                calls.append(('GET', self.path, '', ''))
                st = script['polls'].pop(0) if len(script['polls']) > 1 else script['polls'][0]
                out = json.dumps({'status': st}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True, name='mock-sms').start()
        return srv, calls

    def t_sms():
        srv, calls = _mock_sms({'post': {'sid': 'SM1', 'status': 'queued'}, 'polls': ['sent', 'delivered']})
        env = {'IBPAS_SMS_TO': '+910000001234', 'TWILIO_ACCOUNT_SID': 'ACtest', 'TWILIO_AUTH_TOKEN': 'secret-token-xyz', 'TWILIO_FROM': '+15550001111',
               'IBPAS_TWILIO_BASE': f'http://127.0.0.1:{srv.server_address[1]}'}
        app, plat, sp = make(dict(sms_enabled=True, sms_poll_interval_s=0.05, sms_max_per_hour=2, sms_dedupe_window_s=60), env=env, start_web=False)
        assert isinstance(plat.sms.provider, TwilioProvider)
        assert plat.sms.notify('k1', 'WARN', 'minor') == 'BELOW_MIN_SEVERITY'
        assert plat.sms.notify('k1', 'ERROR', 'serial timeout') == 'QUEUED'
        assert plat.sms.notify('k1', 'ERROR', 'serial timeout') == 'SUPPRESSED_DUPLICATE'
        assert plat.sms.notify('k2', 'ERROR', 'other') == 'QUEUED'
        assert plat.sms.notify('k3', 'ERROR', 'third') == 'SUPPRESSED_RATE_LIMIT'
        assert wait_for(lambda: len(plat.sms.results) >= 2, 5)
        plat.data.flush()
        rows = plat.data._read('SELECT status FROM sms_log WHERE alert_key="k1" ORDER BY t_wall')
        sts = [r[0] for r in rows]
        assert sts[0] == 'ACCEPTED_BY_PROVIDER' and 'SENT_TO_CARRIER_NOT_CONFIRMED' in sts and sts[-1] == 'DELIVERED', sts
        post = next(c for c in calls if c[0] == 'POST')
        assert 'Basic' in post[2] and 'To=%2B910000001234' in post[3]
        logs = ' '.join(str(r) for r in plat.data._read('SELECT * FROM sms_log')) + ' '.join(m[3] for m in plat.app.events.recent(200))
        assert 'secret-token-xyz' not in logs and '+910000001234' not in logs, 'credential or full number leaked to logs'
        shut(app, plat)
        srv.shutdown()
        # failed delivery must never be reported as delivered; provider rejection is reported as such
        srv, calls = _mock_sms({'post': {'sid': 'SM2', 'status': 'queued'}, 'polls': ['failed']})
        env['IBPAS_TWILIO_BASE'] = f'http://127.0.0.1:{srv.server_address[1]}'
        app, plat, sp = make(dict(sms_enabled=True, sms_poll_interval_s=0.05), env=env, start_web=False)
        plat.sms.notify('f1', 'CRITICAL', 'x')
        assert wait_for(lambda: plat.sms.results, 5) and plat.sms.results[-1][1] == 'FAILED', list(plat.sms.results)
        shut(app, plat)
        srv.shutdown()
        srv, calls = _mock_sms({'post': {'message': 'bad number'}, 'post_code': 400, 'polls': ['queued']})
        env['IBPAS_TWILIO_BASE'] = f'http://127.0.0.1:{srv.server_address[1]}'
        app, plat, sp = make(dict(sms_enabled=True), env=env, start_web=False)
        plat.sms.notify('r1', 'ERROR', 'x')
        assert wait_for(lambda: plat.sms.results, 5) and plat.sms.results[-1][1] == 'REJECTED_BY_PROVIDER'
        shut(app, plat)
        srv.shutdown()
        # generic gateway: 2xx = accepted only; no credentials = dry run
        srv, calls = _mock_sms({'post': {'ok': True}, 'post_code': 200, 'polls': ['x']})
        env2 = {'IBPAS_SMS_TO': '+910000001234', 'IBPAS_SMS_PROVIDER': 'generic', 'IBPAS_SMS_URL': f'http://127.0.0.1:{srv.server_address[1]}/send',
                'IBPAS_SMS_HEADERS_JSON': '{"authorization": "K"}', 'IBPAS_SMS_BODY_JSON': '{"to": "{to}", "message": "{message}"}'}
        app, plat, sp = make(dict(sms_enabled=True), env=env2, start_web=False)
        plat.sms.notify('g1', 'ERROR', 'say "hi"')
        assert wait_for(lambda: plat.sms.results, 5) and plat.sms.results[-1][1] == 'ACCEPTED_BY_PROVIDER'
        assert json.loads(calls[0][3])['message'].endswith('say "hi"'), calls[0][3]
        shut(app, plat)
        srv.shutdown()
        app, plat, sp = make(dict(sms_enabled=True), env={}, start_web=False)
        assert isinstance(plat.sms.provider, DryRunProvider)
        plat.sms.notify('d1', 'ERROR', 'x')
        assert wait_for(lambda: plat.sms.results, 5) and plat.sms.results[-1][1] == 'NOT_SENT_DRY_RUN'
        shut(app, plat)

    def t_emg():
        e = EmgPipeline()
        assert isinstance(e.source, NullEmgSource) and e.poll() == {} and not e.control_allowed() and e.command_for_hand() is None
        p = os.path.join(tmp, 'emg.csv')
        open(p, 'w').write('# test fixture, not real EMG\n' + '\n'.join(f'{i*0.001},{(-1)**i * 0.5},{(-1)**i * 0.2},0.9' for i in range(300)))
        e.source = CsvReplayEmgSource(p)
        r = e.poll()
        assert r['source'] == 'REPLAY' and r['feats'] is not None
        e.validated = True
        assert not e.control_allowed() and e.command_for_hand() is None, 'EMG control allowed without calibration/validation'
        assert EmgClassifier().classify({}) is None

    def t_backup_rollback():
        src = os.path.join(tmp, 'true_hand.py')
        open(src, 'w').write('print("original")\n')
        bak, digest = backup_file(src, os.path.join(tmp, 'backups'))
        open(src, 'w').write('print("modified")\n')
        kept = rollback_file(bak, src)
        assert open(src).read() == 'print("original")\n' and kept and open(kept).read() == 'print("modified")\n'
        open(bak, 'a').write('tamper')
        try:
            rollback_file(bak, src)
            raise AssertionError('tampered backup restored')
        except IOError:
            pass

    def t_desktop_integration():
        app, plat, sp = make(start_web=False)
        pa = PlatformApp.__new__(PlatformApp)
        pa.__dict__.update(app.__dict__)
        pa.platform = plat
        snap = PlatformApp.build_snapshot(pa, time.monotonic())
        labels = [c[0] for c in snap['chips']]
        assert any(x.startswith('CTRL') for x in labels) and any(x.startswith('WEB') for x in labels)
        for mode in core.MODES:
            core.ui['mode'] = mode
            img = core.draw_ui(1366, 768, snap, app.viewer, app.render_view)
            assert img.shape == (768, 1366, 3)
        core.ui['mode'] = 'WORKBENCH'
        shut(app, plat)

    def t_shutdown():
        time.sleep(0.5)
        bad = [t.name for t in threading.enumerate() if t.name in ('serial-link', 'camera-worker', 'data-writer', 'sms-worker', 'fault-monitor',
                                                                  'command-ramp', 'web-server', 'mock-sms')]
        assert not bad, f'threads still alive: {bad}'

    print(f'IBPAS platform v{PLATFORM_VERSION} self-test (temp dir {tmp})')
    for name, fn in [('configuration rules + templates', t_config), ('data-quality flags', t_quality), ('SQLite data service (async, bounded)', t_data_service),
                     ('command allowlist', t_allowlist), ('broker: modes, safety guard, ramp, expiry, watchdog, logging', t_broker_modes_and_safety),
                     ('HOLD aborts motion immediately', t_hold_aborts_motion), ('vision TX gate routed through broker', t_gate_routes_through_broker),
                     ('fault detection + alert clearing', t_faults), ('web: auth, lockout, CSRF, roles, host check, commands', t_web_security),
                     ('web over TLS (Secure cookie, HSTS)', t_tls), ('SMS: providers, status truthfulness, rate limit, dedupe, no secret leakage', t_sms),
                     ('EMG adapter cannot produce commands', t_emg), ('backup + rollback with hash verification', t_backup_rollback),
                     ('desktop integration (chips + all modes render)', t_desktop_integration), ('no leftover threads', t_shutdown)]:
        check(name, fn)
    bad = [n for n, ok in results if not ok]
    print(f'\n{len(results) - len(bad)}/{len(results)} passed')
    return 1 if bad else 0


# ============================================================ entry point
def main(argv=None):
    ap = argparse.ArgumentParser(description=f'IBPAS platform v{PLATFORM_VERSION} (desktop dashboard + serial gateway + mobile web + SMS)')
    ap.add_argument('--config', default=None, help='JSON config (no secrets); see --write-config-template')
    ap.add_argument('--headless', action='store_true', help='no desktop window; gateway + web service only')
    ap.add_argument('--no-web', action='store_true')
    ap.add_argument('--cam', type=int, default=0)
    ap.add_argument('--no-camera', action='store_true')
    ap.add_argument('--port', default=None, help='serial port to connect at start (e.g. COM5). TX stays DISABLED.')
    ap.add_argument('--baud', type=int, default=115200, choices=core.SerialLink.BAUDS)
    ap.add_argument('--no-hello', action='store_true')
    ap.add_argument('--hand-params', default=None)
    ap.add_argument('--cad-map', default=None)
    ap.add_argument('--export-dir', default=None)
    ap.add_argument('--mode', choices=core.MODES, default='WORKBENCH')
    ap.add_argument('--host', default=None, help='bind address (default 127.0.0.1)')
    ap.add_argument('--lan', action='store_true', help='bind 0.0.0.0 (requires TLS: --tls-cert/--tls-key or --make-cert)')
    ap.add_argument('--web-port', type=int, default=None)
    ap.add_argument('--tls-cert', default=None)
    ap.add_argument('--tls-key', default=None)
    ap.add_argument('--make-cert', action='store_true', help='create ibpas_cert.pem/ibpas_key.pem (self-signed, needs: pip install cryptography)')
    ap.add_argument('--enable-remote-control', action='store_true', help='allow MOBILE control mode (still needs local switch to MOBILE)')
    ap.add_argument('--write-config-template', action='store_true')
    ap.add_argument('--backup', metavar='FILE', default=None, help='copy FILE (e.g. true_hand.py) to ./backups with a SHA-256 and exit')
    ap.add_argument('--rollback', metavar='BACKUP', default=None, help='restore BACKUP over --to FILE and exit')
    ap.add_argument('--to', default=None)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--selftest-vision', action='store_true', help='run only the desktop-dashboard self-test')
    ap.add_argument('--list-parts', action='store_true', help='print the part names usable in a --cad-map file and exit')
    args = ap.parse_args(argv)
    if args.list_parts:
        core.list_parts()
        return 0
    if args.selftest_vision:
        return vision_selftest()
    if args.selftest:
        return run_selftest()
    if args.write_config_template:
        print('\n'.join(write_templates('.')))
        return 0
    if args.backup:
        dst, digest = backup_file(args.backup)
        print(f'backup written: {dst}\nsha256: {digest}\nrestore with: python ibpas_platform.py --rollback "{dst}" --to "{args.backup}"')
        return 0
    if args.rollback:
        if not args.to:
            print('--rollback needs --to <file to restore>')
            return 2
        kept = rollback_file(args.rollback, args.to)
        print(f'restored {args.to} from {args.rollback}' + (f'; previous version kept as {kept}' if kept else ''))
        return 0
    if args.make_cert:
        ips = tuple({'127.0.0.1', *(x for x in [local_ip()] if x)})
        make_self_signed_cert('ibpas_cert.pem', 'ibpas_key.pem', ('localhost', socket.gethostname()), ips)
        print(f'created ibpas_cert.pem / ibpas_key.pem for {ips}. Browsers will warn once about the self-signed certificate.\n'
              f'Run with:  python ibpas_platform.py --lan --tls-cert ibpas_cert.pem --tls-key ibpas_key.pem')
        return 0
    try:
        cfg = PlatformConfig.load(args.config) if args.config else PlatformConfig()
        if args.lan:
            cfg.host = '0.0.0.0'
        if args.host:
            cfg.host = args.host
        if args.web_port:
            cfg.web_port = args.web_port
        if args.tls_cert:
            cfg.tls_cert, cfg.tls_key = args.tls_cert, args.tls_key or ''
        if args.enable_remote_control:
            cfg.remote_control_enabled = True
        cfg.validate()
    except ConfigError as e:
        print(f'configuration error: {e}')
        return 2
    app = PlatformApp(args, cfg)
    app.link.send_hello = not args.no_hello
    app.events.info(f'IBPAS platform v{PLATFORM_VERSION} starting - TX DISABLED, control mode VISION, remote control '
                    f'{"ENABLED in config" if cfg.remote_control_enabled else "disabled"}')
    if args.headless:
        run_headless(app, app.platform, args)
    else:
        app.run()
    return 0


if __name__ == '__main__':
    sys.exit(main())

# IBPAS: Integrated Biomedical Prosthetic Articulated System

A five-finger, servo-actuated prosthetic hand research prototype that combines embedded control, biosignal input, force and motion sensing, computer vision and a 3D digital twin.

> **Status:** experimental prototype under integration. It is not a medical device and has not been clinically validated.

![IBPAS prototype](media/prototype.jpg)

## Demonstration

- [Hand motion, clip 1](media/demo_hand_motion_1.mp4)
- [Hand motion, clip 2](media/demo_hand_motion_2.mp4)

## Problem and objective

A hand that only moves on fixed commands demonstrates actuation and little else. IBPAS aims to provide an accessible, extensible platform where user intent, finger motion and contact feedback can be observed together.

## Features

| Feature | Description | Status |
|---|---|---|
| Five-finger actuation | Servos driven through a PCA9685 | Demonstrated |
| Vision-based hand tracking | Webcam landmarks estimate finger flexion | Prototype, accuracy not measured |
| Dashboard and digital twin | Live data and 3D hand model in Python | Prototype |
| EMG open/close control | Single-channel input on A1 | Implemented in firmware, validation pending |
| Force sensing | FSR contact detection and protective logic | Implemented in firmware, force not calibrated |
| Motion sensing | MPU6050/6500 orientation | Implemented in firmware, validation pending |
| Grasp planning | Object outline scan and suggested finger pose | Preview only, sends no servo commands |

## System architecture

```mermaid
flowchart LR
    EMG[EMG shield] --> P[Primary Arduino Uno]
    FSR[Force sensor] --> P
    IMU[IMU] --> P
    PC[Python host with webcam] <-->|USB serial| P
    P -->|I2C| D[PCA9685] --> S[5 servos]
    P -->|SoftwareSerial| M[Secondary Uno] --> O[OLED display]
```

## Hardware

- 2 x Arduino Uno (controller and monitor)
- PCA9685 16-channel PWM driver (I2C address 0x40)
- 5 x MG995 servo motors
- Force-sensitive resistor
- MPU6050-compatible IMU (I2C address 0x68)
- Upside Down Labs Muscle BioAmp Shield (EMG)
- 0.96 inch SSD1306 OLED (SPI)
- External power supply for the servos, and a webcam

### Key connections

| Signal | Pin |
|---|---|
| Force sensor | Primary A0 |
| EMG output | Primary A1 |
| Servos, thumb to little finger | PCA9685 channels 0 to 4 |
| Monitor link | Primary D11 (TX) to secondary D10 (RX), common ground |
| OLED MOSI, CLK, DC, RST, CS | Secondary D7, D13, D9, D8, D6 |

**Power the servos from an external supply, never from the Arduino 5 V pin.** Join all grounds.

## Repository structure

| Path | Contents |
|---|---|
| `firmware/` | Arduino sketches for both boards |
| `software/ibpas_platform.py` | Dashboard, data logging, web interface and alerts |
| `software/ibpas_vision_x.py` | Vision dashboard and 3D digital twin |
| `software/grasp_scanner.py` | Object scanning and grasp preview |
| `software/legacy/` | Earlier dashboard version, kept for reference |
| `docs/` | Design proposal and expo poster |
| `media/` | Photographs and demonstration videos |

## Getting started

1. Install the Arduino libraries **Adafruit PWM Servo Driver**, **Adafruit GFX** and **Adafruit SSD1306**.
2. Upload each sketch in `firmware/` to its board.
3. Install the Python packages and start the dashboard:

```bash
pip install -r requirements.txt
python software/ibpas_platform.py
```

Use `--port COM5` (replace with your port) to preselect the board. Serial transmission to the hand starts disabled.

## Documentation note

The [design proposal](docs/IBPAS_Review1_Design_Proposal.pdf) describes a planned architecture, including parts that are not in the current build (such as a Raspberry Pi 5 and GSM alerts). Its evaluation graphs are a framework and hypothesis, **not measured results**.

## Roadmap

- Calibrate the force sensor and servo limits
- Measure EMG and vision accuracy and response time
- Integrate and test all inputs together

## Early prototype

![Early cardboard prototype](media/early_prototype.jpg)

## Author

**Jeyavishnu. M**, B.Tech Electronics and Communication Engineering, Vellore Institute of Technology, Vellore

## Usage rights

All rights reserved. Please contact the author before reusing this work.

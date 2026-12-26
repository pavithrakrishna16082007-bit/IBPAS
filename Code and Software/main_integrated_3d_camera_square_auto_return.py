import os
import json
import html
import cv2
import numpy as np
import time

from io import BytesIO
from datetime import datetime
from PIL import Image
from rembg import remove, new_session
from ultralytics import YOLO
import ibpas_vision_x as twin


CAMERA_INDEX = 0
ROI_SIZE = 450
MIN_CONTOUR_AREA = 150
ALPHA_THRESHOLD = 60
PERSON_CONFIDENCE = 0.35
PERSON_DILATION = 13
YOLO_IMAGE_SIZE = 416
OUTPUT_FOLDER = "captured_objects"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Loading foreground segmentation model...")
foreground_model = new_session("birefnet-general-lite")

print("Loading human segmentation model...")
person_model = YOLO("yolo11n-seg.pt")

print("Models loaded.")


def open_working_camera(preferred_index=CAMERA_INDEX, max_index=5):
    """Open a camera only after confirming it returns a real frame."""
    backend_options = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    indices = [preferred_index] + [i for i in range(max_index + 1) if i != preferred_index]
    for index in indices:
        for backend in backend_options:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                print(f"Webcam opened: camera index {index}, backend {backend}")
                return cap
            cap.release()
    return None


camera = open_working_camera()

if camera is None:
    print("ERROR: No camera returned a video frame.")
    print("Close Camera/Teams/Zoom/browser apps, check Windows Settings > Privacy & security > Camera,")
    print("and make sure desktop apps are allowed to access the camera. Then run the scanner again.")
    raise SystemExit(1)



FINGERS = list(twin.FINGER_KEYS)
FINGER_NAMES = list(twin.FINGER_NAMES)
OUTPUT_JSON = "grasp_plan.json"
OUTPUT_PREVIEW = "grasp_preview.png"
OUTPUT_HTML = "grasp_preview.html"


def latest_capture(root="captured_objects"):
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Scanner output folder not found: {os.path.abspath(root)}")
    folders = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if name.startswith("object_") and os.path.isdir(path):
            if os.path.isfile(os.path.join(path, "shape_data.json")) and os.path.isfile(os.path.join(path, "mask.png")):
                folders.append(path)
    if not folders:
        raise FileNotFoundError("No completed scanner capture found. Capture an object with main.py first.")
    return max(folders, key=os.path.getmtime)


def load_capture(folder):
    data_path = os.path.join(folder, "shape_data.json")
    mask_path = os.path.join(folder, "mask.png")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read mask image: {mask_path}")
    coords = np.asarray(data.get("outline_coordinates", []), dtype=np.float32)
    if coords.ndim != 2 or coords.shape[0] < 3 or coords.shape[1] != 2:
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("No usable object contour in scanner output")
        contour = max(contours, key=cv2.contourArea)
        coords = contour.reshape(-1, 2).astype(np.float32)
    return data, mask, coords


def analyze_shape(data, mask, coords):
    area = float(data.get("contour_area_pixels", cv2.countNonZero(mask)))
    perimeter = float(data.get("perimeter_pixels", 0.0))
    if perimeter <= 0:
        perimeter = float(cv2.arcLength(coords.reshape(-1, 1, 2), True))
    circularity = float(4.0 * np.pi * area / max(perimeter * perimeter, 1e-9))
    circularity = float(np.clip(circularity, 0.0, 1.0))
    x, y, w, h = cv2.boundingRect(coords.astype(np.int32).reshape(-1, 1, 2))
    aspect = float(max(w, h) / max(1, min(w, h)))
    hull = cv2.convexHull(coords.astype(np.int32).reshape(-1, 1, 2))
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / max(hull_area, 1e-9))
    centered = coords - np.mean(coords, axis=0, keepdims=True)
    cov = np.cov(centered.T) if len(centered) > 2 else np.eye(2)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    axis = vecs[:, 0]
    orientation_deg = float(np.degrees(np.arctan2(axis[1], axis[0])))
    if circularity >= 0.72 and aspect < 1.35:
        shape_class = "round_or_compact"
        preferred = "POWER_WRAP"
    elif aspect >= 1.8:
        shape_class = "elongated"
        preferred = "SIDE_OR_LATERAL_PINCH"
    elif solidity < 0.82:
        shape_class = "irregular_or_concave"
        preferred = "ADAPTIVE_LIGHT_WRAP"
    else:
        shape_class = "compact"
        preferred = "THREE_POINT_OR_POWER_WRAP"
    return {
        "shape_class": shape_class,
        "preferred_strategy": preferred,
        "area_pixels_squared": round(area, 3),
        "perimeter_pixels": round(perimeter, 3),
        "circularity": round(circularity, 4),
        "aspect_ratio_long_over_short": round(aspect, 4),
        "solidity": round(solidity, 4),
        "principal_axis_orientation_degrees_image_frame": round(orientation_deg, 3),
        "bounding_box_pixels": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
        "image_size_pixels": {"width": int(data.get("image_width", mask.shape[1])), "height": int(data.get("image_height", mask.shape[0]))},
        "physical_dimensions": None,
        "physical_dimensions_note": "Not available: scanner pixels are not calibrated to millimetres."
    }


def candidate_poses(shape):
    """Return shape-conditioned, preview-only finger poses.

    This is a 2D silhouette heuristic, not a physically validated grasp planner.
    Different silhouette classes intentionally produce different pose sequences.
    """
    shape_class = shape.get("shape_class", "compact")

    open_pose = {
        "name": "OPEN_APPROACH",
        "description": "Open-hand approach pose; not a grasp",
        "flex_degrees": [8, 8, 8, 8, 8],
    }

    if shape_class == "round_or_compact":
        candidates = [
            {
                "name": "ROUND_POWER_WRAP",
                "description": "Higher, more even flexion for a compact rounded silhouette",
                "flex_degrees": [80, 75, 70, 65, 60],
            },
            {
                "name": "ROUND_SUPPORT_WRAP",
                "description": "Moderate wrap with the thumb opposing the fingers",
                "flex_degrees": [52, 48, 46, 40, 34],
            },
        ]
    elif shape_class == "elongated":
        candidates = [
            {
                "name": "ELONGATED_LATERAL_PINCH",
                "description": "Thumb-index emphasis with reduced ring and little finger flexion",
                "flex_degrees": [58, 50, 24, 12, 8],
            },
            {
                "name": "ELONGATED_THREE_POINT",
                "description": "Thumb, index, and middle-finger emphasis for a narrow elongated silhouette",
                "flex_degrees": [50, 42, 34, 14, 8],
            },
        ]
    elif shape_class == "irregular_or_concave":
        candidates = [
            {
                "name": "IRREGULAR_LIGHT_ADAPTIVE",
                "description": "Lower, uneven flexion intended as a cautious candidate for an irregular outline",
                "flex_degrees": [38, 32, 36, 26, 20],
            },
            {
                "name": "IRREGULAR_PARTIAL_WRAP",
                "description": "Partial wrap candidate with reduced little-finger flexion",
                "flex_degrees": [46, 40, 42, 30, 18],
            },
        ]
    else:
        candidates = [
            {
                "name": "COMPACT_THREE_POINT_PINCH",
                "description": "Thumb-index-middle emphasis for a compact non-round silhouette",
                "flex_degrees": [48, 40, 34, 16, 10],
            },
            {
                "name": "COMPACT_POWER_WRAP",
                "description": "Moderate multi-finger wrap candidate for a compact silhouette",
                "flex_degrees": [80, 75, 70, 65, 60],
            },
        ]

    result = [open_pose]
    for rank, item in enumerate(candidates):
        item["rank_hint"] = rank
        item["physical_execution_enabled"] = False
        item["data_kind"] = "MODELLED_HEURISTIC_PREVIEW_ONLY"
        result.append(item)
    return result


def twin_tip_positions(flex_degrees, hand_params_path=None):
    params = twin.HandParams.from_json(hand_params_path) if hand_params_path else twin.HandParams()
    frames = twin.forward_kinematics(params, flex_degrees)
    result = {}
    for key in FINGERS:
        p = frames[f"{key}_tip"][:3, 3]
        result[key] = [round(float(v), 3) for v in p]
    return result


def make_preview(folder, shape, candidates, hand_params_path=None):
    mask = cv2.imread(os.path.join(folder, "mask.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("mask.png disappeared while creating preview")

    panel_w, panel_h = 560, 440
    canvas = np.full((panel_h, panel_w * 2, 3), 246, dtype=np.uint8)
    cv2.putText(canvas, "SCANNED OBJECT (2D PIXELS)", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 35, 35), 2, cv2.LINE_AA)

    height, width = mask.shape
    scale = min((panel_w - 50) / max(width, 1), (panel_h - 100) / max(height, 1))
    nw, nh = max(1, int(width * scale)), max(1, int(height * scale))
    resized = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    x0, y0 = 20 + (panel_w - 40 - nw) // 2, 55 + (panel_h - 85 - nh) // 2
    roi = canvas[y0:y0 + nh, x0:x0 + nw]
    roi[resized > 0] = (170, 205, 235)
    contours, _ = cv2.findContours((resized > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(canvas, [c + np.array([[[x0, y0]]]) for c in contours], -1, (45, 95, 150), 2)
    cv2.putText(canvas, f"Class: {shape['shape_class']}", (20, panel_h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Pixels are not real-world dimensions", (20, panel_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 160), 1, cv2.LINE_AA)

    xoff = panel_w
    chosen = next((c for c in candidates if c["name"] != "OPEN_APPROACH"), candidates[0])
    params = twin.HandParams.from_json(hand_params_path) if hand_params_path else twin.HandParams()
    viewer = twin.Viewer3D(params)
    viewer.show_labels = False
    viewer.show_workspace = False
    for group in ("forearm", "actuators", "tendons", "fasteners", "pins", "axes", "wrist"):
        viewer.vis[group] = False
    hand_image = viewer.render(panel_w, panel_h, chosen["flex_degrees"])
    if hand_image is None or hand_image.shape[:2] != (panel_h, panel_w):
        raise RuntimeError("The digital-twin renderer did not return the expected preview image")
    canvas[:, xoff:xoff + panel_w] = hand_image
    cv2.rectangle(canvas, (xoff + 5, 5), (xoff + panel_w - 5, 42), (24, 27, 32), -1)
    cv2.putText(canvas, "3D DIGITAL TWIN — NOMINAL GEOMETRY", (xoff + 17, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Pose: {chosen['name']}", (xoff + 14, panel_h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Separate from object: no registration/contact test", (xoff + 14, panel_h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 170, 255), 1, cv2.LINE_AA)

    path = os.path.join(folder, OUTPUT_PREVIEW)
    if not cv2.imwrite(path, canvas):
        raise OSError(f"Could not write preview image: {path}")
    return path


def write_html(folder, shape, candidates, preview_path):
    rows = []
    for c in candidates:
        angles = ", ".join(f"{name} {angle}°" for name, angle in zip(FINGER_NAMES, c["flex_degrees"]))
        tips = "<br>".join(f"{html.escape(name.title())}: {vals[0]:.1f}, {vals[1]:.1f}, {vals[2]:.1f} mm" for name, vals in c["twin_fingertips_mm_in_palm_frame"].items())
        rows.append(f"<tr><td>{html.escape(c['name'])}</td><td>{html.escape(c['description'])}</td><td>{html.escape(angles)}</td><td>{tips}</td></tr>")
    preview_name = os.path.basename(preview_path)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>IBPAS Grasp Plan</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#20242a}}img{{max-width:100%;height:auto;border:1px solid #ddd}}table{{border-collapse:collapse;width:100%;display:block;overflow-x:auto}}th,td{{border:1px solid #ddd;padding:9px;text-align:left;vertical-align:top}}th{{background:#f1f3f5}}.warning{{padding:12px;background:#fff4dd;border-left:4px solid #c58a12}}code{{overflow-wrap:anywhere}}</style></head><body><h1>IBPAS — Grasp Planning Preview</h1><p>Generated: {html.escape(datetime.now().isoformat(timespec='seconds'))}</p><p class="warning"><strong>Preview only.</strong> No servo commands are generated or sent. Geometry is nominal, the object has only a 2D outline, and this output does not verify collision-free contact, grip force, object mass, or physical feasibility. Do not use these angles as calibrated motor commands.</p><h2>Scanner and twin overview</h2><p>Shape class: <strong>{html.escape(shape['shape_class'])}</strong> · Preferred heuristic: <strong>{html.escape(shape['preferred_strategy'])}</strong></p><img src="{html.escape(preview_name)}" alt="Scanned object and nominal twin fingertip preview"><h2>Shape features</h2><pre>{html.escape(json.dumps(shape, indent=2))}</pre><h2>Candidate poses</h2><table><thead><tr><th>Candidate</th><th>Heuristic</th><th>Model flex inputs</th><th>Twin fingertip coordinates (palm frame, mm)</th></tr></thead><tbody>{''.join(rows)}</tbody></table><p>Coordinates come from <code>ibpas_vision_x.forward_kinematics</code> and nominal <code>HandParams</code>. The object camera frame is not registered to the palm frame, so these are not object-relative contact points.</p></body></html>'''
    path = os.path.join(folder, OUTPUT_HTML)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path


def create_grasp_plan(folder=None, hand_params_path=None, open_preview=False):
    folder = os.path.abspath(folder or latest_capture())
    data, mask, coords = load_capture(folder)
    shape = analyze_shape(data, mask, coords)
    candidates = candidate_poses(shape)
    for c in candidates:
        c["twin_fingertips_mm_in_palm_frame"] = twin_tip_positions(c["flex_degrees"], hand_params_path)
        c["model_status"] = "NOMINAL_UNCALIBRATED"
        c["physical_execution_enabled"] = False
    plan = {
        "system": "IBPAS grasp planning preview",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "capture_folder": folder,
        "capture_time": data.get("capture_time"),
        "status": "PREVIEW_ONLY_NOT_FOR_DIRECT_ACTUATION",
        "physical_execution_enabled": False,
        "shape_analysis": shape,
        "candidates": candidates,
        "limitations": [
            "2D camera pixels are not calibrated to physical dimensions.",
            "Object pose is not registered to the hand/palm coordinate frame.",
            "Candidate flex inputs are heuristic values, not calibrated servo commands.",
            "No collision, force, friction, object mass, or grasp-stability solver is included.",
            "HandParams geometry is nominal unless calibrated against the actual assembly.",
            "This module never opens a serial port and never sends motor commands."
        ]
    }
    json_path = os.path.join(folder, OUTPUT_JSON)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    preview_path = make_preview(folder, shape, candidates, hand_params_path)
    html_path = write_html(folder, shape, candidates, preview_path)
    print("\nIBPAS GRASP PLAN CREATED (PREVIEW ONLY)")
    print(f"Capture: {folder}")
    print(f"Shape: {shape['shape_class']} | heuristic: {shape['preferred_strategy']}")
    print(f"Plan JSON: {json_path}")
    print(f"Preview PNG: {preview_path}")
    print(f"Preview HTML: {html_path}")
    print("No servo commands were generated or sent.")
    if open_preview:
        try:
            import webbrowser
            webbrowser.open("file:///" + html_path.replace(os.sep, "/"))
        except Exception:
            pass
    return plan



def detect_people(image):
    height, width = image.shape[:2]
    person_mask = np.zeros((height, width), dtype=np.uint8)

    results = person_model.predict(
        source=image,
        imgsz=YOLO_IMAGE_SIZE,
        conf=PERSON_CONFIDENCE,
        classes=[0],
        verbose=False,
        device="cpu"
    )

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return person_mask, False

    if result.masks is None:
        return person_mask, True

    for instance_mask in result.masks.data:
        mask = instance_mask.cpu().numpy()

        mask = cv2.resize(
            mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        person_mask[mask > 0.5] = 255

    return person_mask, True


def segment_foreground(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)

    result = remove(
        pil_image,
        session=foreground_model
    )

    if isinstance(result, bytes):
        result = Image.open(
            BytesIO(result)
        ).convert("RGBA")
    else:
        result = result.convert("RGBA")

    if result.size != (image.shape[1], image.shape[0]):
        result = result.resize(
            (image.shape[1], image.shape[0]),
            Image.Resampling.LANCZOS
        )

    return np.array(result)


def refine_mask(mask):
    mask = np.where(
        mask >= ALPHA_THRESHOLD,
        255,
        0
    ).astype(np.uint8)

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= MIN_CONTOUR_AREA
    ]

    if not valid:
        return None, None

    contour = max(
        valid,
        key=cv2.contourArea
    )

    final_mask = np.zeros_like(mask)

    cv2.drawContours(
        final_mask,
        [contour],
        -1,
        255,
        cv2.FILLED
    )

    return final_mask, contour


def next_capture_number():
    existing = [
        name
        for name in os.listdir(OUTPUT_FOLDER)
        if name.startswith("object_")
        and os.path.isdir(
            os.path.join(OUTPUT_FOLDER, name)
        )
    ]

    return len(existing) + 1


def save_object(image, rgba, mask, contour):
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    number = next_capture_number()

    folder_name = f"object_{number:04d}_{timestamp}"
    folder = os.path.join(OUTPUT_FOLDER, folder_name)

    os.makedirs(folder, exist_ok=True)

    outline = np.zeros_like(mask)

    cv2.drawContours(
        outline,
        [contour],
        -1,
        255,
        2
    )

    outlined_image = image.copy()

    cv2.drawContours(
        outlined_image,
        [contour],
        -1,
        (0, 255, 0),
        2
    )

    transparent = rgba.copy()
    transparent[:, :, 3] = mask
    transparent[mask == 0, :3] = 0

    x, y, width, height = cv2.boundingRect(contour)

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))

    polygon = cv2.approxPolyDP(
        contour,
        0.0015 * perimeter,
        True
    )

    coordinates = polygon.reshape(-1, 2).tolist()

    cv2.imwrite(
        os.path.join(folder, "original.png"),
        image
    )

    cv2.imwrite(
        os.path.join(folder, "mask.png"),
        mask
    )

    cv2.imwrite(
        os.path.join(folder, "outline.png"),
        outline
    )

    cv2.imwrite(
        os.path.join(folder, "outlined_image.png"),
        outlined_image
    )

    Image.fromarray(transparent).save(
        os.path.join(folder, "transparent_object.png")
    )

    data = {
        "capture_time": timestamp,
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0]),
        "contour_area_pixels": area,
        "perimeter_pixels": perimeter,
        "bounding_box": {
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height)
        },
        "outline_point_count": len(coordinates),
        "outline_coordinates": coordinates
    }

    with open(
        os.path.join(folder, "shape_data.json"),
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(data, file, indent=4)

    try:
        create_grasp_plan(folder)
    except Exception as error:
        print(f"Grasp-planning preview could not be created: {error}")

    print("\nOBJECT SAVED")
    print(f"Location: {os.path.abspath(folder)}")
    print(f"Area: {area:.2f} pixels")
    print(f"Perimeter: {perimeter:.2f} pixels")
    print(f"Outline points: {len(coordinates)}")

    cv2.imshow("Outlined Object", outlined_image)
    cv2.imshow("Object Mask", mask)
    cv2.imshow("Outline Only", outline)
    return folder


def process_capture(image):
    print("\nDetecting people...")

    person_mask, person_detected = detect_people(image)

    if person_detected and not np.any(person_mask):
        print(
            "A person was detected, but a reliable person mask "
            "was unavailable. Capture rejected."
        )
        return None

    if np.any(person_mask):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (PERSON_DILATION, PERSON_DILATION)
        )

        person_mask = cv2.dilate(
            person_mask,
            kernel,
            iterations=1
        )

    print("Extracting foreground...")

    rgba = segment_foreground(image)
    foreground_mask = rgba[:, :, 3].copy()

    if np.any(person_mask):
        foreground_mask[person_mask > 0] = 0

    final_mask, contour = refine_mask(foreground_mask)

    if contour is None:
        print(
            "No usable non-human object detected. "
            "Nothing was saved. Try repositioning the object inside the square."
        )
        return None

    print("Saving object and outline...")

    return save_object(
        image,
        rgba,
        final_mask,
        contour
    )


print("\nHUMAN-EXCLUDED OBJECT OUTLINE SCANNER")
print("Place the whole object inside the square.")
print("SPACE: Capture and return to dashboard for grasp animation")
print("Q: Cancel and return to dashboard")

captured_successfully = False

while True:
    success, raw_frame = camera.read()

    if not success or raw_frame is None:
        print("Unable to read webcam frame. The camera may have disconnected or become busy.")
        time.sleep(0.1)
        continue

    height, width = raw_frame.shape[:2]
    size = min(ROI_SIZE, height, width)
    x1 = (width - size) // 2
    y1 = (height - size) // 2
    x2 = x1 + size
    y2 = y1 + size

    # Show a clear locating square, but never include its drawn border in the saved capture.
    display_frame = raw_frame.copy()
    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(display_frame, "PLACE OBJECT INSIDE THE SQUARE", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(display_frame, "SPACE: CAPTURE   Q: CANCEL", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Object Outline Scanner", display_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):
        crop = raw_frame[y1:y2, x1:x2].copy()
        try:
            saved_folder = process_capture(crop)
            if saved_folder:
                captured_successfully = True
                print("Capture and grasp plan ready. Returning to dashboard for the grasp animation.")
                break
            print("Capture was not accepted. Adjust the object and press SPACE to try again.")
        except Exception as error:
            print(f"Capture failed: {error}")

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Scanner closed after successful capture." if captured_successfully else "Scanner cancelled.")
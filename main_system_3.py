import asyncio
import logging
import os
import signal
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import paramiko
import requests
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from ultralytics import YOLO

logger = logging.getLogger(__name__)

if os.name == "nt":
    # Avoid Proactor transport shutdown noise on disconnected browser sockets on Windows.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def suppress_windows_disconnect_noise(loop, context):
    exception = context.get("exception")
    message = context.get("message", "")
    if isinstance(exception, ConnectionResetError):
        return
    if "_ProactorBasePipeTransport._call_connection_lost" in message:
        return
    loop.default_exception_handler(context)

try:
    import torch
except ImportError:
    torch = None

try:
    import face_recognition
except ImportError:
    face_recognition = None

# ================= CONFIG =================
PI_HOST = "rpi.local"
PI_USER = "pi"
PI_PASS = "pi@123"
RTSP_URL = "rtsp://rpi.local:8554/stream"
PI_IP = None

connected = False
ssh_thread_running = False
video_thread_running = False
running = True
state_lock = threading.Lock()
connected_event = threading.Event()
frame_lock = threading.Lock()
latest_raw_frame = None
latest_annotated_frame = None
status_message = "Not connected"
stream_visible = False
uvicorn_server = None
shutdown_started = False
last_beep_time = 0.0

INFERENCE_EVERY_N_FRAMES = 3
YOLO_INPUT_SIZE = 320
JPEG_QUALITY = 70
YOLO_CONFIDENCE = 0.45
YOLO_TARGET_CLASS_IDS = [0, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
ANIMAL_CONFIDENCE_THRESHOLD = 0.60
HUMAN_CONFIDENCE_THRESHOLD = 0.25
MOTION_CHECK_SIZE = (320, 180)
MOTION_MIN_PIXELS = 900
UI_STREAM_MAX_WIDTH = 800
UNKNOWN_BEEP_COOLDOWN_SEC = 5
UNKNOWN_CONFIRM_FRAMES = 2

HUMAN_FACE_MATCH_TOLERANCE = 0.58
PET_MATCH_SCORE_THRESHOLD = 0.15
PET_ORB_FEATURES = 1500
MAX_PERSON_BOXES = 2
MAX_ANIMAL_BOXES = 2
RECOGNITION_RETRY_FRAMES = 2

REGISTERED_FACES_DIR = Path(__file__).resolve().parent / "Registered Faces"
REGISTERED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

model = YOLO("yolov8n.pt")
ANIMAL_CLASS_NAMES = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
}

registered_faces_lock = threading.Lock()
registered_faces_signature = None
registered_human_encodings_by_name = {}
registered_pet_templates_by_name = {}


def wait_for_http_service(url, timeout_sec=15):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            response = requests.get(url, timeout=2)
            if response.ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def wait_for_rtsp_stream(rtsp_url, timeout_sec=25):
    time.sleep(2)
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            ok, _ = cap.read()
            cap.release()
            if ok:
                return True
        else:
            cap.release()
        time.sleep(1.5)
    return False


def get_pi_ip_over_ssh(ssh_client):
    _, stdout, _ = ssh_client.exec_command("hostname -I")
    ip_line = stdout.read().decode("utf-8", errors="ignore").strip()
    if not ip_line:
        raise ValueError("Could not resolve Raspberry Pi IP via hostname -I")
    return ip_line.split()[0]


def is_animal_label(label):
    return label in ANIMAL_CLASS_NAMES


def initiate_shutdown():
    global running, status_message, stream_visible
    running = False
    connected_event.set()
    with state_lock:
        status_message = "Shutting down..."
        stream_visible = False


def mjpeg_stream(frame_getter):
    while running:
        with frame_lock:
            frame = frame_getter()

        if frame is None:
            time.sleep(0.1)
            continue

        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"


def encode_jpeg(frame):
    if frame is None:
        return False, None

    if frame.shape[1] > UI_STREAM_MAX_WIDTH:
        scale = UI_STREAM_MAX_WIDTH / float(frame.shape[1])
        target_h = max(1, int(frame.shape[0] * scale))
        frame = cv2.resize(frame, (UI_STREAM_MAX_WIDTH, target_h), interpolation=cv2.INTER_AREA)

    return cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])


def compute_registered_faces_signature():
    if not REGISTERED_FACES_DIR.exists():
        return None

    snapshot = []
    for category_name in ("Humans", "Pets"):
        category_dir = REGISTERED_FACES_DIR / category_name
        if not category_dir.exists():
            continue

        for image_path in sorted(category_dir.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in REGISTERED_IMAGE_EXTENSIONS:
                continue
            stat = image_path.stat()
            snapshot.append((str(image_path).lower(), stat.st_mtime_ns, stat.st_size))

    return tuple(snapshot)


def strip_letterbox_padding(image_bgr):
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr

    pad_value = 114
    diff = cv2.absdiff(image_bgr, (pad_value, pad_value, pad_value))
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 6, 255, cv2.THRESH_BINARY)
    points = cv2.findNonZero(mask)
    if points is None:
        return image_bgr

    x, y, w, h = cv2.boundingRect(points)
    if w < 20 or h < 20:
        return image_bgr

    return image_bgr[y:y + h, x:x + w]


def rotated_rgb_variants(rgb_image):
    return [
        rgb_image,
        cv2.rotate(rgb_image, cv2.ROTATE_180),
    ]


def extract_face_encodings_any_rotation(rgb_image):
    if face_recognition is None:
        return []

    for rotated in rotated_rgb_variants(rgb_image):
        try:
            encodings = face_recognition.face_encodings(rotated)
            if encodings:
                return encodings
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Face encoding failed for rotation: %s", exc)
            continue

    return []


def build_pet_template(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    image = strip_letterbox_padding(image)
    resized = cv2.resize(image, (320, 320), interpolation=cv2.INTER_AREA)
    hsv_image = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv_image],
        [0, 1, 2],
        None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256],
    )
    cv2.normalize(histogram, histogram)

    gray_image = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_image = cv2.equalizeHist(gray_image)
    orb = cv2.ORB_create(nfeatures=PET_ORB_FEATURES)
    _, descriptors = orb.detectAndCompute(gray_image, None)

    return {"path": str(image_path), "histogram": histogram, "descriptors": descriptors}


def load_registered_faces():
    humans = {}
    pets = {}

    if not REGISTERED_FACES_DIR.exists():
        return humans, pets

    if face_recognition is None:
        print("face_recognition unavailable; human identity matching disabled")

    human_root = REGISTERED_FACES_DIR / "Humans"
    if human_root.exists() and face_recognition is not None:
        for person_dir in sorted([p for p in human_root.iterdir() if p.is_dir()]):
            person_name = person_dir.name
            person_encodings = []
            for image_path in sorted(person_dir.rglob("*")):
                if not image_path.is_file() or image_path.suffix.lower() not in REGISTERED_IMAGE_EXTENSIONS:
                    continue
                try:
                    rgb_image = face_recognition.load_image_file(str(image_path))
                    person_encodings.extend(extract_face_encodings_any_rotation(rgb_image))
                except (OSError, ValueError, TypeError, RuntimeError) as exc:
                    print(f"Skipping human image {image_path}: {exc}")
            if person_encodings:
                humans[person_name] = person_encodings

    pet_root = REGISTERED_FACES_DIR / "Pets"
    if pet_root.exists():
        for pet_dir in sorted([p for p in pet_root.iterdir() if p.is_dir()]):
            pet_name = pet_dir.name
            templates = []
            for image_path in sorted(pet_dir.rglob("*")):
                if not image_path.is_file() or image_path.suffix.lower() not in REGISTERED_IMAGE_EXTENSIONS:
                    continue
                try:
                    template = build_pet_template(image_path)
                    if template is not None:
                        templates.append(template)
                except (OSError, ValueError, TypeError, RuntimeError, cv2.error) as exc:
                    print(f"Skipping pet image {image_path}: {exc}")
            if templates:
                pets[pet_name] = templates

    return humans, pets


def ensure_registered_faces_loaded(force=False):
    global registered_faces_signature, registered_human_encodings_by_name, registered_pet_templates_by_name

    signature = compute_registered_faces_signature()
    if not force and signature == registered_faces_signature:
        return

    humans, pets = load_registered_faces()
    with registered_faces_lock:
        registered_human_encodings_by_name = humans
        registered_pet_templates_by_name = pets
        registered_faces_signature = signature


def get_registered_faces_summary():
    ensure_registered_faces_loaded()
    with registered_faces_lock:
        human_names = sorted(registered_human_encodings_by_name.keys())
        pet_names = sorted(registered_pet_templates_by_name.keys())

    return {
        "human_count": len(human_names),
        "pet_count": len(pet_names),
        "human_names": human_names,
        "pet_names": pet_names,
    }


def unique_names(names):
    seen = set()
    ordered = []
    for name in names:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def clamp_box(x1, y1, x2, y2, width, height):
    return (
        max(0, min(width - 1, x1)),
        max(0, min(height - 1, y1)),
        max(0, min(width, x2)),
        max(0, min(height, y2)),
    )


def expand_box(x1, y1, x2, y2, width, height, scale=0.18):
    box_width = x2 - x1
    box_height = y2 - y1
    pad_x = max(4, int(box_width * scale))
    pad_y = max(4, int(box_height * scale))
    return clamp_box(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, width, height)


def best_human_match(encoding):
    if face_recognition is None:
        return None, None

    best_name = None
    best_distance = None

    for person_name, encodings in registered_human_encodings_by_name.items():
        if not encodings:
            continue
        distances = face_recognition.face_distance(encodings, encoding)
        if len(distances) == 0:
            continue
        distance = float(distances.min())
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_name = person_name

    if best_distance is not None and best_distance <= HUMAN_FACE_MATCH_TOLERANCE:
        return best_name, best_distance

    return None, best_distance


def encode_face_from_person_crop(frame, person_box):
    x1, y1, x2, y2 = person_box
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, frame_w, frame_h, scale=0.22)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    encodings = []
    try:
        encodings = face_recognition.face_encodings(rgb_crop)
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Face encoding failed on primary crop: %s", exc)
        encodings = []

    if not encodings:
        try:
            rotated = cv2.rotate(rgb_crop, cv2.ROTATE_180)
            encodings = face_recognition.face_encodings(rotated)
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Face encoding failed on rotated crop: %s", exc)
            encodings = []

    if encodings:
        return encodings[0]
    return None


def detect_human_matches(frame, person_boxes):
    matches = []
    if not person_boxes:
        return matches

    for box in person_boxes:
        encoding = encode_face_from_person_crop(frame, box)
        if encoding is None:
            matches.append({"box": box, "known": False, "name": None})
            continue

        name, _ = best_human_match(encoding)
        matches.append({"box": box, "known": name is not None, "name": name})

    return matches


def pet_match_score(template, candidate_histogram, candidate_descriptors):
    orb_score = 0.0
    histogram_score = 0.0

    template_descriptors = template["descriptors"]
    if template_descriptors is not None and candidate_descriptors is not None:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        try:
            knn_matches = matcher.knnMatch(template_descriptors, candidate_descriptors, k=2)
            good_matches = 0
            for pair in knn_matches:
                if len(pair) < 2:
                    continue
                first_match, second_match = pair
                if first_match.distance < 0.75 * second_match.distance:
                    good_matches += 1
            min_descriptor_count = max(1, min(len(template_descriptors), len(candidate_descriptors)))
            orb_score = good_matches / float(min_descriptor_count)
        except cv2.error:
            orb_score = 0.0

    if template["histogram"] is not None and candidate_histogram is not None:
        try:
            histogram_score = max(0.0, float(cv2.compareHist(template["histogram"], candidate_histogram, cv2.HISTCMP_CORREL)))
        except cv2.error:
            histogram_score = 0.0

    return (orb_score * 0.75) + (histogram_score * 0.25)


def candidate_pet_representations(pet_crop):
    candidates = []
    if pet_crop is None or pet_crop.size == 0:
        return candidates

    pet_crop = strip_letterbox_padding(pet_crop)
    variants = [
        pet_crop,
        cv2.rotate(pet_crop, cv2.ROTATE_180),
    ]

    orb = cv2.ORB_create(nfeatures=PET_ORB_FEATURES)
    for variant in variants:
        if variant is None or variant.size == 0:
            continue
        resized = cv2.resize(variant, (320, 320), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(histogram, histogram)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        _, descriptors = orb.detectAndCompute(gray, None)
        candidates.append({"histogram": histogram, "descriptors": descriptors})

    return candidates


def match_registered_pet(pet_crop):
    candidates = candidate_pet_representations(pet_crop)
    if not candidates:
        return None, 0.0

    best_name = None
    best_score = 0.0

    for pet_name, templates in registered_pet_templates_by_name.items():
        for template in templates:
            for candidate in candidates:
                score = pet_match_score(template, candidate["histogram"], candidate["descriptors"])
                if score > best_score:
                    best_score = score
                    best_name = pet_name

    if best_score >= PET_MATCH_SCORE_THRESHOLD:
        return best_name, best_score

    return None, best_score


def classify_motion_frame(frame, model_names):
    ensure_registered_faces_loaded()

    frame_height, frame_width = frame.shape[:2]
    results = model.predict(
        frame,
        verbose=False,
        conf=YOLO_CONFIDENCE,
        imgsz=YOLO_INPUT_SIZE,
        classes=YOLO_TARGET_CLASS_IDS,
    )

    person_candidates = []
    animal_candidates = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            label = model_names[class_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, frame_width, frame_height)

            if label == "person" and confidence >= HUMAN_CONFIDENCE_THRESHOLD:
                person_candidates.append((confidence, (x1, y1, x2, y2)))
            elif is_animal_label(label) and confidence >= ANIMAL_CONFIDENCE_THRESHOLD:
                animal_candidates.append((confidence, (x1, y1, x2, y2)))

    person_candidates.sort(key=lambda item: item[0], reverse=True)
    animal_candidates.sort(key=lambda item: item[0], reverse=True)
    person_boxes = [item[1] for item in person_candidates[:MAX_PERSON_BOXES]]
    animal_boxes = [item[1] for item in animal_candidates[:MAX_ANIMAL_BOXES]]

    human_matches = detect_human_matches(frame, person_boxes)
    known_human_names = [m["name"] for m in human_matches if m["known"] and m["name"]]
    unknown_human_detected = any(not m["known"] for m in human_matches)
    known_human_detected = len(known_human_names) > 0 and not unknown_human_detected

    pet_matches = []
    unknown_animal_detected = False
    for x1, y1, x2, y2 in animal_boxes:
        crop = frame[y1:y2, x1:x2]
        pet_name, score = match_registered_pet(crop)
        if pet_name:
            pet_matches.append({"box": (x1, y1, x2, y2), "known": True, "name": pet_name, "score": score})
        else:
            pet_matches.append({"box": (x1, y1, x2, y2), "known": False, "name": None, "score": score})
            unknown_animal_detected = True

    known_pet_names = [m["name"] for m in pet_matches if m["known"] and m["name"]]
    known_animal_detected = len(known_pet_names) > 0 and not unknown_animal_detected

    # Five-case priority mapping requested by user.
    if unknown_human_detected:
        case_status = "Motion detected, Unknown Human, Camera Triggered"
        show_stream = True
        should_beep = True
    elif known_human_detected:
        case_status = f"Motion detected, Known Human ({', '.join(unique_names(known_human_names))}), Camera Triggered"
        show_stream = True
        should_beep = False
    elif unknown_animal_detected:
        case_status = "Motion detected, Unknown Animal, Camera Triggered"
        show_stream = True
        should_beep = True
    elif known_animal_detected:
        case_status = f"Motion detected, Known Animal ({', '.join(unique_names(known_pet_names))}), Camera on Standby"
        show_stream = False
        should_beep = False
    else:
        case_status = "No Motion detected, Camera on Standby"
        show_stream = False
        should_beep = False

    overlays = []
    for match in human_matches:
        x1, y1, x2, y2 = match["box"]
        if match["known"]:
            label = f"human: {match['name']}"
            color = (0, 255, 0)
        else:
            label = "human: unknown"
            color = (0, 0, 255)
        overlays.append((x1, y1, x2, y2, label, color))

    for match in pet_matches:
        x1, y1, x2, y2 = match["box"]
        if match["known"]:
            label = f"pet: {match['name']}"
            color = (0, 200, 255)
        else:
            label = "animal: unknown"
            color = (0, 0, 255)
        overlays.append((x1, y1, x2, y2, label, color))

    return {
        "status_message": case_status,
        "show_stream": show_stream,
        "should_beep": should_beep,
        "overlays": overlays,
        "known_human_detected": known_human_detected,
        "unknown_human_detected": unknown_human_detected,
        "known_animal_detected": known_animal_detected,
        "unknown_animal_detected": unknown_animal_detected,
    }


# ================= SSH CONNECT =================
def ssh_connect_loop():
    global connected, ssh_thread_running, video_thread_running, RTSP_URL, PI_IP, status_message

    while running and not connected:
        with state_lock:
            if connected:
                ssh_thread_running = False
                return

        ssh = None
        try:
            print("Trying SSH...")
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            ssh.connect(PI_HOST, username=PI_USER, password=PI_PASS)
            pi_ip = get_pi_ip_over_ssh(ssh)
            rtsp_url = f"rtsp://{pi_ip}:8554/stream"

            ssh.exec_command("pkill -f mediamtx || true")
            ssh.exec_command("pkill -f 'python3 app.py' || true")
            ssh.exec_command("pkill -f 'python app.py' || true")

            ssh.exec_command("nohup /home/pi/mediamtx >/tmp/mediamtx.log 2>&1 < /dev/null &")
            ssh.exec_command("nohup bash -lc 'cd ~ && python3 app.py' >/tmp/app_service.log 2>&1 < /dev/null &")

            time.sleep(2)
            if not wait_for_http_service(f"http://{pi_ip}:8000/health"):
                _, app_stdout, app_stderr = ssh.exec_command("tail -n 40 /tmp/app_service.log 2>/dev/null || true")
                app_log = (app_stdout.read() + app_stderr.read()).decode("utf-8", errors="ignore").strip()
                raise OSError(
                    "Pi app.py service did not become ready in time. "
                    f"app log tail: {app_log or 'empty'}"
                )

            ssh.exec_command("pkill -f rpicam-vid || true")
            ssh.exec_command("pkill -f ffmpeg || true")

            ssh.exec_command(
                """
                nohup bash -lc 'rpicam-vid -t 0 \
                --width 640 --height 480 \
                --framerate 15 \
                --codec h264 \
                --bitrate 1000000 \
                --intra 15 \
                --inline \
                -o - | \
                ffmpeg -re -i - -c copy -f rtsp rtsp://localhost:8554/stream' \
                >/tmp/camera_stream.log 2>&1 < /dev/null &
                """
            )

            if not wait_for_rtsp_stream(rtsp_url):
                _, mediamtx_stdout, mediamtx_stderr = ssh.exec_command("tail -n 40 /tmp/mediamtx.log 2>/dev/null || true")
                _, camera_stdout, camera_stderr = ssh.exec_command("tail -n 40 /tmp/camera_stream.log 2>/dev/null || true")
                mediamtx_log = (mediamtx_stdout.read() + mediamtx_stderr.read()).decode("utf-8", errors="ignore").strip()
                camera_log = (camera_stdout.read() + camera_stderr.read()).decode("utf-8", errors="ignore").strip()
                raise OSError(
                    "RTSP stream did not become ready in time. "
                    f"mediamtx log tail: {mediamtx_log or 'empty'}. "
                    f"camera log tail: {camera_log or 'empty'}"
                )

            with state_lock:
                connected = True
                RTSP_URL = rtsp_url
                PI_IP = pi_ip
                status_message = "Connected"
                connected_event.set()

            with state_lock:
                if not video_thread_running:
                    video_thread_running = True
                    threading.Thread(target=video_stream, daemon=True).start()

            ssh_thread_running = False
            return

        except (paramiko.AuthenticationException, paramiko.SSHException, OSError, ValueError) as exc:
            print("Retrying SSH in 5 sec...", exc)
            if not running:
                break
            time.sleep(5)
        finally:
            if ssh is not None:
                ssh.close()

    ssh_thread_running = False


# ================= VIDEO STREAM =================
def video_stream():
    global latest_raw_frame, latest_annotated_frame, status_message, stream_visible, last_beep_time

    while running and not connected_event.wait(timeout=0.5):
        pass

    if not running:
        return

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

    if torch is not None and torch.cuda.is_available():
        model.to("cuda")
        print("YOLO using GPU: cuda")
    else:
        print("YOLO using CPU")

    model_names = model.names
    ensure_registered_faces_loaded(force=True)

    cap = None
    frame_index = 0
    analysis_index = 0
    last_analysis = {
        "status_message": "No Motion detected, Camera on Standby",
        "show_stream": False,
        "should_beep": False,
        "overlays": [],
        "known_human_detected": False,
        "unknown_human_detected": False,
        "known_animal_detected": False,
        "unknown_animal_detected": False,
    }
    last_overlays = []
    prev_motion_gray = None
    last_stable_known_analysis = None
    last_stable_known_time = 0.0
    unknown_human_streak = 0
    unknown_animal_streak = 0
    executor = ThreadPoolExecutor(max_workers=1)
    pending_future = None

    while running:
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                time.sleep(2)
                continue

        ret, frame = cap.read()
        if not ret:
            cap.release()
            cap = None
            time.sleep(1)
            continue

        frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

        ok, raw_buffer = encode_jpeg(frame)
        if ok:
            with frame_lock:
                latest_raw_frame = raw_buffer.tobytes()

        annotated_frame = frame.copy()

        motion_small = cv2.resize(frame, MOTION_CHECK_SIZE, interpolation=cv2.INTER_AREA)
        motion_gray = cv2.cvtColor(motion_small, cv2.COLOR_BGR2GRAY)
        motion_gray = cv2.GaussianBlur(motion_gray, (5, 5), 0)
        motion_detected = False

        if prev_motion_gray is not None:
            motion_delta = cv2.absdiff(prev_motion_gray, motion_gray)
            _, motion_mask = cv2.threshold(motion_delta, 22, 255, cv2.THRESH_BINARY)
            motion_mask = cv2.dilate(motion_mask, None, iterations=2)
            motion_pixels = cv2.countNonZero(motion_mask)
            motion_detected = motion_pixels >= MOTION_MIN_PIXELS

        prev_motion_gray = motion_gray

        if pending_future is not None and pending_future.done():
            try:
                candidate_analysis = pending_future.result()
            except (CancelledError, RuntimeError, ValueError, TypeError, cv2.error) as exc:
                logger.warning("Motion classification failed; reusing last analysis: %s", exc)
                candidate_analysis = last_analysis

            analysis_index += 1
            is_known_state = candidate_analysis.get("known_human_detected") or candidate_analysis.get("known_animal_detected")
            now = time.time()

            if candidate_analysis.get("unknown_human_detected"):
                unknown_human_streak += 1
            else:
                unknown_human_streak = 0

            if candidate_analysis.get("unknown_animal_detected"):
                unknown_animal_streak += 1
            else:
                unknown_animal_streak = 0

            if unknown_human_streak < UNKNOWN_CONFIRM_FRAMES:
                candidate_analysis["unknown_human_detected"] = False
            if unknown_animal_streak < UNKNOWN_CONFIRM_FRAMES:
                candidate_analysis["unknown_animal_detected"] = False

            if candidate_analysis.get("unknown_human_detected"):
                candidate_analysis["status_message"] = "Motion detected, Unknown Human, Camera Triggered"
                candidate_analysis["show_stream"] = True
                candidate_analysis["should_beep"] = True
            elif candidate_analysis.get("unknown_animal_detected"):
                candidate_analysis["status_message"] = "Motion detected, Unknown Animal, Camera Triggered"
                candidate_analysis["show_stream"] = True
                candidate_analysis["should_beep"] = True

            if is_known_state:
                last_stable_known_analysis = candidate_analysis
                last_stable_known_time = now

            is_unknown_state = candidate_analysis.get("unknown_human_detected") or candidate_analysis.get("unknown_animal_detected")
            if (
                is_unknown_state
                and last_stable_known_analysis is not None
                and (now - last_stable_known_time) <= 1.6
            ):
                last_analysis = last_stable_known_analysis
            else:
                last_analysis = candidate_analysis

            last_overlays = last_analysis["overlays"]
            pending_future = None

        if motion_detected and frame_index % INFERENCE_EVERY_N_FRAMES == 0 and pending_future is None:
            pending_future = executor.submit(classify_motion_frame, frame.copy(), model_names)
        elif not motion_detected:
            last_analysis = {
                "status_message": "No Motion detected, Camera on Standby",
                "show_stream": False,
                "should_beep": False,
                "overlays": [],
                "known_human_detected": False,
                "unknown_human_detected": False,
                "known_animal_detected": False,
                "unknown_animal_detected": False,
            }
            last_overlays = []
            unknown_human_streak = 0
            unknown_animal_streak = 0

        for x1, y1, x2, y2, box_label, color in last_overlays:
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated_frame,
                box_label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

        with state_lock:
            status_message = last_analysis["status_message"]
            stream_visible = bool(last_analysis["show_stream"])

        if last_analysis.get("should_beep"):
            now = time.time()
            if now - last_beep_time >= UNKNOWN_BEEP_COOLDOWN_SEC and PI_IP:
                try:
                    requests.get(f"http://{PI_IP}:8000/beep?seconds=2", timeout=5)
                    last_beep_time = now
                except requests.RequestException:
                    pass

        ok, annotated_buffer = encode_jpeg(annotated_frame)
        if ok:
            with frame_lock:
                latest_annotated_frame = annotated_buffer.tobytes()

        frame_index += 1

    if cap is not None:
        cap.release()
    if pending_future is not None:
        pending_future.cancel()
    executor.shutdown(wait=False, cancel_futures=True)


# ================= FASTAPI =================
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(suppress_windows_disconnect_noise)
        yield
    finally:
        initiate_shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <style>
            :root {
                --bg: #0b1320;
                --panel: rgba(17, 24, 39, 0.78);
                --border: rgba(148, 163, 184, 0.24);
                --text: #e5e7eb;
                --muted: #9ca3af;
                --accent: #22c55e;
                --accent2: #38bdf8;
                --danger: #ef4444;
            }
            * { box-sizing: border-box; }
            body {
                margin: 0;
                min-height: 100vh;
                color: var(--text);
                font-family: "Segoe UI", "Trebuchet MS", Arial, sans-serif;
                background:
                    radial-gradient(circle at 15% 15%, rgba(34, 197, 94, 0.17), transparent 32%),
                    radial-gradient(circle at 85% 25%, rgba(56, 189, 248, 0.17), transparent 26%),
                    linear-gradient(145deg, #020617, var(--bg));
            }
            .shell {
                width: min(1080px, 94vw);
                margin: 26px auto;
                display: grid;
                gap: 14px;
            }
            .panel {
                background: var(--panel);
                border: 1px solid var(--border);
                border-radius: 18px;
                box-shadow: 0 18px 40px rgba(2, 6, 23, 0.35);
            }
            .panel-pad { padding: 16px; }
            .hero {
                display: grid;
                grid-template-columns: 1.2fr auto;
                align-items: center;
                gap: 12px;
            }
            h1 {
                margin: 0;
                letter-spacing: -0.02em;
                font-size: clamp(1.8rem, 4vw, 2.8rem);
            }
            .sub { margin: 8px 0 0; color: var(--muted); }
            .controls {
                display: flex;
                flex-wrap: wrap;
                gap: 10px;
                justify-content: flex-end;
            }
            button {
                border: 0;
                border-radius: 999px;
                padding: 11px 16px;
                font-weight: 700;
                cursor: pointer;
                background: linear-gradient(135deg, var(--accent), #16a34a);
                color: #022312;
            }
            .chip {
                display: inline-flex;
                align-items: center;
                border-radius: 999px;
                padding: 9px 14px;
                border: 1px solid var(--border);
                color: var(--muted);
                background: rgba(2, 6, 23, 0.5);
            }
            .status {
                margin-top: 12px;
                border-radius: 12px;
                border: 1px solid var(--border);
                background: rgba(2, 6, 23, 0.5);
                padding: 12px;
            }
            .status strong { color: var(--accent2); }
            .grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 14px;
            }
            .metric {
                border-radius: 14px;
                border: 1px solid var(--border);
                background: rgba(2, 6, 23, 0.5);
                padding: 12px;
            }
            .metric h3 { margin: 0 0 8px; font-size: 1rem; color: var(--muted); }
            .metric .count { font-size: 1.9rem; font-weight: 800; margin-bottom: 6px; }
            .names { color: var(--text); min-height: 24px; }
            #streamWrap {
                display: none;
                padding: 12px;
            }
            #stream {
                width: min(900px, 100%);
                max-width: 100%;
                border-radius: 14px;
                border: 1px solid var(--border);
                display: block;
                margin: 0 auto;
            }
            @media (max-width: 860px) {
                .hero { grid-template-columns: 1fr; }
                .controls { justify-content: flex-start; }
                .grid { grid-template-columns: 1fr; }
            }
        </style>
    </head>
    <body>
        <div class="shell">
            <div class="panel panel-pad">
                <div class="hero">
                    <div>
                        <h1>Raspberry Pi Control</h1>
                        <p class="sub">Live motion analysis with known human/pet registry and selective alerting.</p>
                    </div>
                    <div class="controls">
                        <button onclick="connect()">Connect to Raspberry Pi</button>
                        <span class="chip" id="connectionChip">Standby</span>
                    </div>
                </div>
                <div class="status"><strong>Status:</strong> <span id="status">No Motion detected, Camera on Standby</span></div>
            </div>

            <div class="panel panel-pad">
                <div class="grid">
                    <div class="metric">
                        <h3>Registered Humans</h3>
                        <div class="count" id="humanCount">0</div>
                        <div class="names" id="humanNames">None</div>
                    </div>
                    <div class="metric">
                        <h3>Registered Pets</h3>
                        <div class="count" id="petCount">0</div>
                        <div class="names" id="petNames">None</div>
                    </div>
                </div>
            </div>

            <div class="panel" id="streamWrap">
                <img id="stream" />
            </div>
        </div>

        <script>
        const streamImage = document.getElementById("stream");
        const streamWrap = document.getElementById("streamWrap");
        const statusEl = document.getElementById("status");
        const connectionChip = document.getElementById("connectionChip");
        let streamActive = false;
        let firstFrameReceived = false;
        let retryTimer = null;

        function clearRetryTimer() {
            if (retryTimer) {
                clearTimeout(retryTimer);
                retryTimer = null;
            }
        }

        function startStreamConnection() {
            clearRetryTimer();
            firstFrameReceived = false;
            streamImage.src = "/annotated_feed?ts=" + Date.now();
            retryTimer = setTimeout(() => {
                if (!firstFrameReceived && streamActive) {
                    startStreamConnection();
                }
            }, 1500);
        }

        streamImage.onload = () => {
            firstFrameReceived = true;
            clearRetryTimer();
        };

        streamImage.onerror = () => {
            if (!streamActive) {
                return;
            }
            clearRetryTimer();
            retryTimer = setTimeout(() => {
                startStreamConnection();
            }, 700);
        };

        function setStreamVisible(visible) {
            if (visible) {
                if (!streamActive) {
                    streamActive = true;
                    startStreamConnection();
                }
                streamWrap.style.display = "block";
                return;
            }

            streamActive = false;
            firstFrameReceived = false;
            clearRetryTimer();
            streamWrap.style.display = "none";
            streamImage.removeAttribute("src");
        }

        function renderNames(el, names) {
            if (!names || names.length === 0) {
                el.textContent = "None";
                return;
            }
            el.textContent = names.join(", ");
        }

        async function connect() {
            statusEl.innerText = "Connecting...";
            connectionChip.innerText = "Connecting...";
            await fetch('/connect');
        }

        async function refreshStatus() {
            const res = await fetch('/status');
            const data = await res.json();
            statusEl.innerText = data.status;
            setStreamVisible(Boolean(data.show_stream));
            connectionChip.innerText = data.show_stream ? "Monitoring" : "Standby";
        }

        async function refreshRegistry() {
            const res = await fetch('/registry');
            const data = await res.json();
            document.getElementById("humanCount").innerText = data.human_count;
            document.getElementById("petCount").innerText = data.pet_count;
            renderNames(document.getElementById("humanNames"), data.human_names || []);
            renderNames(document.getElementById("petNames"), data.pet_names || []);
        }

        setInterval(refreshStatus, 1000);
        setInterval(refreshRegistry, 4000);
        refreshStatus();
        refreshRegistry();
        setStreamVisible(false);
        </script>
    </body>
    </html>
    """


@app.get("/connect")
def connect():
    global ssh_thread_running

    if not running:
        return {"status": "shutting down"}

    with state_lock:
        if connected:
            return {"status": "already connected"}
        if ssh_thread_running:
            return {"status": "already running"}
        ssh_thread_running = True

    threading.Thread(target=ssh_connect_loop, daemon=True).start()
    return {"status": "started"}


@app.get("/status")
def status():
    with state_lock:
        if connected:
            return {"status": status_message or "Connected", "show_stream": stream_visible}
        if ssh_thread_running:
            return {"status": "Connecting...", "show_stream": False}
    return {"status": "No Motion detected, Camera on Standby", "show_stream": False}


@app.get("/registry")
def registry():
    return get_registered_faces_summary()


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_stream(lambda: latest_raw_frame),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/annotated_feed")
def annotated_feed():
    return StreamingResponse(
        mjpeg_stream(lambda: latest_annotated_frame),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/beep")
def beep():
    if not PI_IP:
        return {"status": "not connected"}

    try:
        requests.get(f"http://{PI_IP}:8000/beep?seconds=2", timeout=5)
        return {"status": "triggered"}
    except requests.RequestException:
        return {"status": "failed"}


def handle_shutdown_signal(signum, frame):
    global shutdown_started

    if shutdown_started:
        if uvicorn_server is not None:
            uvicorn_server.should_exit = True
            uvicorn_server.force_exit = True
        return

    shutdown_started = True
    initiate_shutdown()
    if uvicorn_server is not None:
        uvicorn_server.should_exit = True
        uvicorn_server.force_exit = True

    def _force_exit_if_stuck():
        time.sleep(3)
        os._exit(0)

    threading.Thread(target=_force_exit_if_stuck, daemon=True).start()


# ================= MAIN =================
if __name__ == "__main__":
    config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=9000,
        loop="asyncio",
        timeout_graceful_shutdown=1,
        access_log=False,
    )
    uvicorn_server = uvicorn.Server(config)
    uvicorn_server.install_signal_handlers = lambda: None

    signal.signal(signal.SIGINT, handle_shutdown_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_shutdown_signal)

    try:
        uvicorn_server.run()
    except KeyboardInterrupt:
        pass
    finally:
        initiate_shutdown()

import logging
import os
import re
import signal
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import paramiko
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ================= CONFIG =================
PI_HOST = "rpi.local"
PI_USER = "pi"
PI_PASS = "pi@123"
RTSP_URL = "rtsp://rpi.local:8554/stream"
REGISTERED_FACES_DIR = Path(__file__).resolve().parent / "Registered Faces"
TARGET_CAPTURE_COUNT = 5
YOLO_IMAGE_SIZE = 640
JPEG_QUALITY = 90

# ================= GLOBAL STATE =================
running = True
connected = False
PI_IP = None
status_message = "Idle"
uvicorn_server = None
shutdown_started = False

state_lock = threading.Lock()
frame_lock = threading.Lock()
ssh_lock = threading.Lock()

ssh_client = None
stream_thread_running = False
latest_frame_bgr = None
latest_frame_jpeg = None

registration_state = {
	"active": False,
	"entity_type": None,
	"name": None,
	"display_name": None,
	"captured_count": 0,
	"target_count": TARGET_CAPTURE_COUNT,
	"folder": None,
	"completed": False,
}


class StartRegistrationRequest(BaseModel):
	entity_type: str
	name: str


def wait_for_rtsp_stream(rtsp_url, timeout_sec=30):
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


def get_pi_ip_over_ssh(client):
	_, stdout, _ = client.exec_command("hostname -I")
	ip_line = stdout.read().decode("utf-8", errors="ignore").strip()
	if not ip_line:
		raise ValueError("Could not resolve Raspberry Pi IP")
	return ip_line.split()[0]


def sanitize_name(raw_name):
	cleaned = re.sub(r"[^A-Za-z0-9 _-]+", "", raw_name.strip())
	cleaned = re.sub(r"\s+", " ", cleaned)
	return cleaned


def normalize_entity_type(entity_type):
	value = (entity_type or "").strip().lower()
	if value in ("human", "humans", "person", "people"):
		return "human", "Humans"
	if value in ("pet", "pets", "animal", "animals"):
		return "pet", "Pets"
	return None, None


def get_registry_summary():
	humans_root = REGISTERED_FACES_DIR / "Humans"
	pets_root = REGISTERED_FACES_DIR / "Pets"

	human_names = sorted([p.name for p in humans_root.iterdir() if p.is_dir()]) if humans_root.exists() else []
	pet_names = sorted([p.name for p in pets_root.iterdir() if p.is_dir()]) if pets_root.exists() else []

	return {
		"human_count": len(human_names),
		"pet_count": len(pet_names),
		"human_names": human_names,
		"pet_names": pet_names,
	}


def start_pi_stream_pipeline(client):
	# Stop stale processes from previous runs before starting a fresh pipeline.
	client.exec_command("pkill -f mediamtx || true")
	client.exec_command("pkill -f rpicam-vid || true")
	client.exec_command("pkill -f ffmpeg || true")

	client.exec_command("nohup /home/pi/mediamtx >/tmp/mediamtx_register.log 2>&1 < /dev/null &")
	time.sleep(1.2)

	client.exec_command(
		"""
		nohup bash -lc 'rpicam-vid -t 0 \
		--width 1280 --height 720 \
		--framerate 20 \
		--codec h264 \
		--bitrate 2000000 \
		--inline \
		-o - | \
		ffmpeg -re -i - -c copy -f rtsp rtsp://localhost:8554/stream' \
		>/tmp/camera_register_stream.log 2>&1 < /dev/null &
		"""
	)


def stop_pi_stream_pipeline(client):
	try:
		client.exec_command("pkill -f rpicam-vid || true")
		client.exec_command("pkill -f ffmpeg || true")
		client.exec_command("pkill -f mediamtx || true")
	except (paramiko.SSHException, OSError) as exc:
		logger.warning("Unable to stop Pi stream pipeline cleanly: %s", exc)


def connect_ssh_and_stream():
	global ssh_client, connected, PI_IP, RTSP_URL, status_message

	with ssh_lock:
		if ssh_client is not None and connected:
			return True, "already connected"

		client = None
		try:
			client = paramiko.SSHClient()
			client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
			client.connect(PI_HOST, username=PI_USER, password=PI_PASS, timeout=10)

			pi_ip = get_pi_ip_over_ssh(client)
			rtsp_url = f"rtsp://{pi_ip}:8554/stream"
			start_pi_stream_pipeline(client)

			if not wait_for_rtsp_stream(rtsp_url):
				_, stream_stdout, stream_stderr = client.exec_command("tail -n 40 /tmp/camera_register_stream.log 2>/dev/null || true")
				stream_log = (stream_stdout.read() + stream_stderr.read()).decode("utf-8", errors="ignore").strip()
				raise OSError(f"RTSP stream did not become ready. stream log tail: {stream_log or 'empty'}")

			ssh_client = client
			connected = True
			PI_IP = pi_ip
			RTSP_URL = rtsp_url
			status_message = "Connected to Raspberry Pi"
			return True, "connected"
		except (paramiko.AuthenticationException, paramiko.SSHException, OSError, ValueError) as exc:
			if client is not None:
				try:
					client.close()
				except (paramiko.SSHException, OSError) as close_exc:
					logger.warning("Error while closing SSH client after failed connect: %s", close_exc)
			connected = False
			PI_IP = None
			status_message = f"Connection failed: {exc}"
			return False, str(exc)


def disconnect_ssh_cleanly():
	global ssh_client, connected, PI_IP, status_message

	with ssh_lock:
		if ssh_client is None:
			connected = False
			PI_IP = None
			return

		try:
			stop_pi_stream_pipeline(ssh_client)
			# Explicitly send exit as requested, then close transport.
			ssh_client.exec_command("exit")
		except (paramiko.SSHException, OSError) as exc:
			logger.warning("Error during SSH disconnect sequence: %s", exc)
		finally:
			try:
				ssh_client.close()
			except (paramiko.SSHException, OSError) as close_exc:
				logger.warning("Error while closing SSH client: %s", close_exc)
			ssh_client = None
			connected = False
			PI_IP = None
			status_message = "Disconnected"


def ensure_stream_thread():
	global stream_thread_running
	with state_lock:
		if stream_thread_running:
			return
		stream_thread_running = True
	threading.Thread(target=stream_reader_loop, daemon=True).start()


def encode_jpeg(frame):
	return cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])


def stream_reader_loop():
	global latest_frame_bgr, latest_frame_jpeg, stream_thread_running

	cap = None
	while running:
		if not connected:
			if cap is not None:
				cap.release()
				cap = None
			time.sleep(0.2)
			continue

		if cap is None or not cap.isOpened():
			cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
			cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
			if not cap.isOpened():
				time.sleep(1.0)
				continue

		ok, frame = cap.read()
		if not ok:
			cap.release()
			cap = None
			time.sleep(0.4)
			continue

		ok, buffer = encode_jpeg(frame)
		if ok:
			with frame_lock:
				latest_frame_bgr = frame.copy()
				latest_frame_jpeg = buffer.tobytes()

	if cap is not None:
		cap.release()
	with state_lock:
		stream_thread_running = False


def mjpeg_stream():
	while running:
		with frame_lock:
			frame = latest_frame_jpeg

		if frame is None:
			time.sleep(0.1)
			continue

		yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"


def yolo_letterbox(frame, target=YOLO_IMAGE_SIZE):
	height, width = frame.shape[:2]
	scale = min(target / float(width), target / float(height))
	resized_w = max(1, int(round(width * scale)))
	resized_h = max(1, int(round(height * scale)))

	resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
	canvas = cv2.copyMakeBorder(
		resized,
		(target - resized_h) // 2,
		target - resized_h - (target - resized_h) // 2,
		(target - resized_w) // 2,
		target - resized_w - (target - resized_w) // 2,
		cv2.BORDER_CONSTANT,
		value=(114, 114, 114),
	)
	return canvas


def start_registration(entity_type, raw_name):
	global status_message

	normalized_type, folder_group = normalize_entity_type(entity_type)
	if normalized_type is None:
		return False, "Invalid entity type"

	cleaned_name = sanitize_name(raw_name)
	if not cleaned_name:
		return False, "Name is required"

	entity_dir = REGISTERED_FACES_DIR / folder_group / cleaned_name
	entity_dir.mkdir(parents=True, exist_ok=True)

	ok, message = connect_ssh_and_stream()
	if not ok:
		return False, f"Unable to start stream: {message}"

	ensure_stream_thread()

	with state_lock:
		registration_state["active"] = True
		registration_state["entity_type"] = normalized_type
		registration_state["name"] = cleaned_name
		registration_state["display_name"] = cleaned_name
		registration_state["captured_count"] = 0
		registration_state["target_count"] = TARGET_CAPTURE_COUNT
		registration_state["folder"] = str(entity_dir)
		registration_state["completed"] = False
		status_message = f"Registration started for {normalized_type}: {cleaned_name}"

	return True, "Registration started"


def capture_registration_photo():
	global status_message

	with state_lock:
		if not registration_state["active"]:
			return False, "No active registration", registration_state.copy()
		captured_count = registration_state["captured_count"]
		target_count = registration_state["target_count"]
		folder = registration_state["folder"]
		entity_type = registration_state["entity_type"]
		name = registration_state["name"]

	if captured_count >= target_count:
		return False, "Registration already complete", registration_state.copy()

	with frame_lock:
		frame = None if latest_frame_bgr is None else latest_frame_bgr.copy()

	if frame is None:
		return False, "No frame available yet", registration_state.copy()

	processed = yolo_letterbox(frame, YOLO_IMAGE_SIZE)
	next_index = captured_count + 1
	output_path = Path(folder) / f"img{next_index}.jpg"
	saved = cv2.imwrite(
		str(output_path),
		processed,
		[int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
	)

	if not saved:
		return False, "Failed to save image", registration_state.copy()

	with state_lock:
		registration_state["captured_count"] = next_index
		if next_index >= registration_state["target_count"]:
			registration_state["active"] = False
			registration_state["completed"] = True
			status_message = f"New {entity_type} registered: {name}"
		else:
			status_message = f"Captured image {next_index}/{target_count}"
		snapshot = registration_state.copy()

	return True, "Capture successful", snapshot


def cancel_registration():
	with state_lock:
		registration_state["active"] = False
		registration_state["completed"] = False
		registration_state["captured_count"] = 0
		registration_state["entity_type"] = None
		registration_state["name"] = None
		registration_state["display_name"] = None
		registration_state["folder"] = None


def initiate_shutdown():
	global running, status_message
	running = False
	cancel_registration()
	disconnect_ssh_cleanly()
	with state_lock:
		status_message = "Shutting down"


# ================= FASTAPI =================
@asynccontextmanager
async def lifespan(app: FastAPI):
	try:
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
				--bg: #0b1220;
				--panel: rgba(17, 24, 39, 0.9);
				--border: rgba(148, 163, 184, 0.2);
				--text: #e5e7eb;
				--muted: #94a3b8;
				--accent: #22c55e;
				--accent2: #38bdf8;
			}
			* { box-sizing: border-box; }
			body {
				margin: 0;
				min-height: 100vh;
				background:
					radial-gradient(circle at top right, rgba(56, 189, 248, 0.25), transparent 30%),
					radial-gradient(circle at bottom left, rgba(34, 197, 94, 0.2), transparent 28%),
					var(--bg);
				color: var(--text);
				font-family: "Segoe UI", Arial, sans-serif;
			}
			.shell {
				width: min(1100px, 94vw);
				margin: 24px auto 40px;
				display: grid;
				gap: 16px;
			}
			.panel {
				background: var(--panel);
				border: 1px solid var(--border);
				border-radius: 18px;
				padding: 16px;
			}
			h1 { margin: 0 0 8px; font-size: clamp(1.6rem, 4vw, 2.5rem); }
			.muted { color: var(--muted); }
			.row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
			button {
				border: 0;
				border-radius: 999px;
				padding: 10px 16px;
				font-weight: 700;
				cursor: pointer;
				color: #02110a;
				background: linear-gradient(135deg, var(--accent), #16a34a);
			}
			button.alt { background: linear-gradient(135deg, var(--accent2), #0284c7); color: #041420; }
			button.ghost { background: rgba(148, 163, 184, 0.2); color: var(--text); }
			button:disabled { opacity: 0.45; cursor: not-allowed; }
			input, select {
				border-radius: 10px;
				border: 1px solid var(--border);
				background: rgba(2, 6, 23, 0.8);
				color: var(--text);
				padding: 10px;
				min-width: 220px;
			}
			#scanPanel { display: none; }
			#streamWrap { display: none; margin-top: 12px; }
			#stream {
				width: min(900px, 100%);
				border-radius: 12px;
				border: 1px solid var(--border);
				display: block;
			}
			.counter { font-size: 1.2rem; font-weight: 700; }
			.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
			ul { margin: 8px 0 0; }
			@media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
		</style>
	</head>
	<body>
		<div class="shell">
			<div class="panel">
				<h1>Registration Console</h1>
				<p class="muted">Create new pet/human entries directly from the Pi camera stream. Each registration captures 5 optimized images.</p>
				<p id="statusText">Idle</p>
			</div>

			<div class="panel" id="homePanel">
				<div class="row">
					<button class="alt" onclick="selectType('human')">Register New Human</button>
					<button onclick="selectType('pet')">Register New Pet</button>
				</div>
				<div class="row" style="margin-top: 12px;">
					<select id="entityType">
						<option value="human">human</option>
						<option value="pet">pet</option>
					</select>
					<input id="entityName" placeholder="Enter name" />
					<button onclick="startScanning()">Start Scanning</button>
				</div>
			</div>

			<div class="panel" id="scanPanel">
				<div class="row">
					<div><strong id="activeLabel">Registration</strong></div>
					<div class="counter" id="captureCounter">0 / 5</div>
				</div>
				<div class="row" style="margin-top: 12px;">
					<button onclick="capturePhoto()">Capture Photo</button>
					<button class="ghost" onclick="cancelRegistration()">Cancel</button>
				</div>
				<div id="streamWrap">
					<img id="stream" />
				</div>
			</div>

			<div class="panel">
				<div class="grid">
					<div>
						<div class="muted">Registered Humans: <span id="humanCount">0</span></div>
						<ul id="humanList"></ul>
					</div>
					<div>
						<div class="muted">Registered Pets: <span id="petCount">0</span></div>
						<ul id="petList"></ul>
					</div>
				</div>
			</div>
		</div>

		<script>
		const homePanel = document.getElementById('homePanel');
		const scanPanel = document.getElementById('scanPanel');
		const entityTypeEl = document.getElementById('entityType');
		const entityNameEl = document.getElementById('entityName');
		const statusTextEl = document.getElementById('statusText');
		const activeLabelEl = document.getElementById('activeLabel');
		const captureCounterEl = document.getElementById('captureCounter');
		const streamWrapEl = document.getElementById('streamWrap');
		const streamEl = document.getElementById('stream');

		function selectType(type) {
			entityTypeEl.value = type;
		}

		function renderNameList(el, names) {
			el.innerHTML = '';
			if (!names || names.length === 0) {
				const li = document.createElement('li');
				li.className = 'muted';
				li.textContent = 'None';
				el.appendChild(li);
				return;
			}
			names.forEach((name) => {
				const li = document.createElement('li');
				li.textContent = name;
				el.appendChild(li);
			});
		}

		function switchToScanView() {
			homePanel.style.display = 'none';
			scanPanel.style.display = 'block';
			streamWrapEl.style.display = 'block';
			streamEl.src = '/register_feed?ts=' + Date.now();
		}

		function switchToHomeView() {
			scanPanel.style.display = 'none';
			homePanel.style.display = 'block';
			streamWrapEl.style.display = 'none';
			streamEl.removeAttribute('src');
		}

		async function startScanning() {
			const payload = {
				entity_type: entityTypeEl.value,
				name: entityNameEl.value,
			};

			const res = await fetch('/start_registration', {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(payload),
			});
			const data = await res.json();
			if (!res.ok || !data.ok) {
				alert(data.message || 'Failed to start registration');
				return;
			}
			switchToScanView();
		}

		async function capturePhoto() {
			const res = await fetch('/capture', { method: 'POST' });
			const data = await res.json();
			if (!res.ok || !data.ok) {
				alert(data.message || 'Capture failed');
				return;
			}
			if (data.state && data.state.completed) {
				alert('New ' + data.state.entity_type + ' registered: ' + data.state.name);
				entityNameEl.value = '';
				switchToHomeView();
			}
		}

		async function cancelRegistration() {
			await fetch('/cancel_registration', { method: 'POST' });
			switchToHomeView();
		}

		async function refreshState() {
			const res = await fetch('/state');
			const data = await res.json();
			statusTextEl.innerText = data.status;

			if (data.registration.active) {
				activeLabelEl.innerText = 'Registering ' + data.registration.entity_type + ': ' + data.registration.name;
				captureCounterEl.innerText = data.registration.captured_count + ' / ' + data.registration.target_count;
				if (scanPanel.style.display === 'none') {
					switchToScanView();
				}
			} else if (scanPanel.style.display !== 'none') {
				switchToHomeView();
			}
		}

		async function refreshRegistry() {
			const res = await fetch('/registry');
			const data = await res.json();
			document.getElementById('humanCount').innerText = data.human_count;
			document.getElementById('petCount').innerText = data.pet_count;
			renderNameList(document.getElementById('humanList'), data.human_names);
			renderNameList(document.getElementById('petList'), data.pet_names);
		}

		setInterval(refreshState, 700);
		setInterval(refreshRegistry, 2000);
		refreshState();
		refreshRegistry();
		</script>
	</body>
	</html>
	"""


@app.get("/state")
def state():
	with state_lock:
		snapshot = dict(registration_state)
		return {
			"status": status_message,
			"connected": connected,
			"registration": snapshot,
			"stream_ready": latest_frame_jpeg is not None,
		}


@app.get("/registry")
def registry():
	return get_registry_summary()


@app.post("/start_registration")
def start_registration_endpoint(payload: StartRegistrationRequest):
	ok, message = start_registration(payload.entity_type, payload.name)
	code = 200 if ok else 400
	return {
		"ok": ok,
		"message": message,
		"state": dict(registration_state),
		"status_code": code,
	}


@app.post("/capture")
def capture_endpoint():
	ok, message, snapshot = capture_registration_photo()
	return {
		"ok": ok,
		"message": message,
		"state": snapshot,
	}


@app.post("/cancel_registration")
def cancel_registration_endpoint():
	cancel_registration()
	return {"ok": True, "message": "Registration canceled"}


@app.get("/register_feed")
def register_feed():
	return StreamingResponse(
		mjpeg_stream(),
		media_type="multipart/x-mixed-replace; boundary=frame",
	)


def handle_shutdown_signal(signum, frame):
	global uvicorn_server, shutdown_started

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
		port=9100,
		timeout_graceful_shutdown=1,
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

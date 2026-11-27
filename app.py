#!/usr/bin/env python3

 
"""Pi Zero W buzzer service.

Expose:
  GET /beep?seconds=2

Hardware:
  - Physical pin 12 = BCM GPIO 18
  - Buzzer connected from GPIO 18 to GND (through a suitable resistor/transistor
    if your buzzer requires more current than the GPIO can safely supply).
"""

from __future__ import annotations

import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import RPi.GPIO as GPIO
    
HOST = "0.0.0.0"
PORT = 8000
BUZZER_PIN = 18  # physical pin 12
DEFAULT_SECONDS = 2
MAX_SECONDS = 10


class Buzzer:
    def __init__(self, pin: int) -> None:
        self.pin = pin
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(self.pin, GPIO.OUT, initial=GPIO.LOW)

    def on(self) -> None:
        GPIO.output(self.pin, GPIO.HIGH)

    def off(self) -> None:
        GPIO.output(self.pin, GPIO.LOW)

    def beep(self, seconds: float) -> None:
        seconds = max(0.05, min(seconds, MAX_SECONDS))
        self.on()
        time.sleep(seconds)
        self.off()

    def cleanup(self) -> None:
        self.off()
        GPIO.cleanup(self.pin)


buzzer = Buzzer(BUZZER_PIN)


class RequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: str) -> None:
        body = payload.encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/health":
            self._send_json(200, '{"status":"ok"}')
            return

        if parsed.path == "/beep":
            query = parse_qs(parsed.query)
            seconds_str = query.get("seconds", [str(DEFAULT_SECONDS)])[0]

            try:
                seconds = float(seconds_str)
            except ValueError:
                self._send_json(400, '{"status":"error","message":"invalid seconds"}')
                return

            try:
                buzzer.beep(seconds)
                self._send_json(200, '{"status":"triggered"}')
            except Exception as exc:
                self._send_json(500, f'{{"status":"error","message":"{str(exc)}"}}')
            return

        self._send_json(404, '{"status":"error","message":"not found"}')

    def log_message(self, format: str, *args) -> None:
        # Keep the console quiet and easy to read.
        return


def shutdown_handler(signum, frame) -> None:
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    server = ThreadingHTTPServer((HOST, PORT), RequestHandler)
    print(f"Buzzer server running on http://{HOST}:{PORT}")
    print(f"Buzzer pin: physical 12 (BCM {BUZZER_PIN})")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        buzzer.cleanup()
        print("Buzzer server stopped")


if __name__ == "__main__":
    main()

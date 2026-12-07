"""
Núcleo compartido de CCTV_YOLO (lo usan la CLI `cctv_multi_input.py` y la app Gradio `app.py`).

Conserva la técnica del repo original —inferir en baja resolución y dibujar en el frame
original de alta resolución— y añade:

* Entradas universales: webcam (0, 1...), RTSP/RTMP/HTTP/HLS (.m3u8) y archivos locales.
* Lector en hilo para fuentes en vivo que conserva SOLO el último frame (sin latencia acumulada)
  y reconecta automáticamente si se cae el stream.
* Tracking con IDs persistentes (ByteTrack/BoT-SORT de Ultralytics), estelas y conteo por línea.
"""

from __future__ import annotations

import math
import os
import platform
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np

Source = Union[int, str]

STREAM_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://", "srt://")


# =====================================================================================
# ENTRADAS
# =====================================================================================
def parse_source(source: Union[int, str]) -> Source:
    """'0' / 0 -> 0 (webcam). Cualquier otra cosa se devuelve como string (URL o ruta)."""
    if isinstance(source, (int, np.integer)):
        return int(source)
    if isinstance(source, float) and source.is_integer():  # gr.Number puede devolver float
        return int(source)
    s = str(source).strip().strip('"').strip("'")
    if s.isdigit():
        return int(s)
    return s


def source_kind(source: Source) -> str:
    """Devuelve 'webcam', 'stream' o 'file'."""
    if isinstance(source, int):
        return "webcam"
    if source.lower().startswith(STREAM_PREFIXES):
        return "stream"
    return "file"


def mask_credentials(source: Source) -> str:
    """Oculta la contraseña de una URL tipo rtsp://user:pass@host para los logs."""
    s = str(source)
    if "://" in s and "@" in s:
        scheme, rest = s.split("://", 1)
        creds, host = rest.split("@", 1)
        user = creds.split(":", 1)[0]
        return f"{scheme}://{user}:***@{host}"
    return s


def open_capture(source: Source, rtsp_transport: Optional[str] = None) -> cv2.VideoCapture:
    """Crea el VideoCapture adecuado para cada tipo de fuente."""
    kind = source_kind(source)

    if kind == "webcam":
        # En Windows DirectShow abre la webcam mucho más rápido que MSMF (backend por defecto).
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(source)
        return cap

    if kind == "stream":
        if rtsp_transport and source.lower().startswith("rtsp"):
            # Se lee al abrir cada captura. 'udp' suele ir mejor en cámaras chinas tipo /onvif1,
            # 'tcp' evita artefactos/frames grises en redes WiFi con pérdida de paquetes.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{rtsp_transport}"
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        # La mayoría de backends lo ignoran: el control real de latencia lo hace LiveReader.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    if not Path(source).exists():
        raise FileNotFoundError(f"No existe el archivo de video: {source}")
    return cv2.VideoCapture(source)


class VideoSource:
    """
    Abstracción de lectura de frames.

    * Fuentes en vivo (webcam/stream): un hilo lee continuamente y guarda solo el frame más
      reciente. Si la inferencia es más lenta que la cámara, los frames sobrantes se descartan
      solos -> flujo continuo y sin lag (reemplaza el rígido `frame_count % 30` original).
    * Archivos: lectura secuencial, se procesan TODOS los frames (necesario para un tracking fiable).
    """

    def __init__(
        self,
        source: Union[int, str],
        rtsp_transport: Optional[str] = None,
        reconnect: bool = True,
        max_retries: int = 10,
        read_timeout: float = 10.0,
    ):
        self.source = parse_source(source)
        self.kind = source_kind(self.source)
        self.is_live = self.kind in ("webcam", "stream")
        self.rtsp_transport = rtsp_transport
        self.reconnect = reconnect and self.kind == "stream"
        self.max_retries = max_retries
        self.read_timeout = read_timeout

        self.cap: Optional[cv2.VideoCapture] = None
        self.fps: float = 0.0
        self.width = self.height = 0

        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._last_seq = 0
        self._ended = False
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ apertura
    def open(self) -> "VideoSource":
        self.cap = open_capture(self.source, self.rtsp_transport)
        if not self.cap.isOpened():
            raise ConnectionError(f"No se pudo abrir la fuente: {mask_credentials(self.source)}")
        self._read_props()
        if self.is_live:
            self._thread = threading.Thread(target=self._reader_loop, name="LiveReader", daemon=True)
            self._thread.start()
        return self

    def _read_props(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 0 < fps < 240 else 0.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ------------------------------------------------------------------ hilo en vivo
    def _reader_loop(self):
        retries = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok and frame is not None:
                retries = 0
                with self._cond:
                    self._frame = frame
                    self._seq += 1
                    self._cond.notify_all()
                continue

            if self.reconnect and retries < self.max_retries and not self._stop.is_set():
                retries += 1
                wait = min(2 ** retries, 30)
                print(f"[VideoSource] Stream perdido. Reintento {retries}/{self.max_retries} en {wait}s...")
                self.cap.release()
                if self._stop.wait(wait):
                    break
                try:
                    self.cap = open_capture(self.source, self.rtsp_transport)
                    if self.cap.isOpened():
                        self._read_props()
                except Exception as exc:  # noqa: BLE001
                    print(f"[VideoSource] Error reconectando: {exc}")
                continue
            break

        with self._cond:
            self._ended = True
            self._cond.notify_all()

    # ------------------------------------------------------------------ lectura
    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self.cap is None:
            raise RuntimeError("Llama a open() antes de read().")

        if self._stop.is_set():
            return False, None
        if not self.is_live:
            return self.cap.read()

        deadline = time.monotonic() + self.read_timeout
        with self._cond:
            while self._seq == self._last_seq and not self._ended and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # Sin frames nuevos: si estamos reconectando, seguimos esperando.
                    if self.reconnect and not self._ended:
                        deadline = time.monotonic() + self.read_timeout
                        continue
                    return False, None
                self._cond.wait(timeout=min(remaining, 0.5))
            if self._seq == self._last_seq:
                return False, None
            self._last_seq = self._seq
            return True, self._frame

    def interrupt(self):
        """Despierta un read() bloqueado desde otro hilo (p. ej. botón Detener de Gradio)."""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def release(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.release()


# =====================================================================================
# DETECCIÓN EN BAJA RESOLUCIÓN
# =====================================================================================
@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls: int
    name: str
    track_id: Optional[int] = None

    @property
    def foot(self) -> tuple[int, int]:
        """Punto inferior-central (pies): mejor referencia para trayectorias y conteo."""
        return (self.x1 + self.x2) // 2, self.y2


def _ceil32(v: int) -> int:
    return int(math.ceil(v / 32) * 32)


def compute_low_res(orig_w: int, orig_h: int, imgsz: int) -> tuple[int, int]:
    """Tamaño de inferencia manteniendo la relación de aspecto (lado largo = imgsz, sin ampliar)."""
    long_side = max(orig_w, orig_h)
    if long_side <= imgsz:
        return orig_w, orig_h
    s = imgsz / long_side
    return max(1, round(orig_w * s)), max(1, round(orig_h * s))


class LowResDetector:
    """
    Envuelve un modelo Ultralytics aplicando la técnica del repo:

        frame alta-res --resize--> frame baja-res --YOLO--> cajas baja-res --x scale--> cajas alta-res

    IMPORTANTE: Ultralytics vuelve a redimensionar internamente la imagen a `imgsz` (640 por
    defecto). Si se le pasa un frame de 300x300 sin indicar `imgsz`, lo AMPLÍA a 640x640 y la
    optimización desaparece (además de deformar la imagen). Aquí `imgsz` se iguala al tamaño
    reducido, así la red trabaja realmente en baja resolución.
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        imgsz: int = 320,
        low_res: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 100,
        classes: Union[None, str, Sequence[int]] = None,  # [0], '0,2' o 'person,car'
        track: bool = False,
        tracker: str = "bytetrack.yaml",
        half: bool = False,
    ):
        import torch
        from ultralytics import YOLO

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_path)
        self.names = self.model.names
        self.imgsz = imgsz
        self.low_res = tuple(low_res) if low_res else None  # (w, h) fijo -> igual que el repo original
        self.track = track
        self.tracker = tracker
        self.last_infer_ms = 0.0
        self.last_low_res: tuple[int, int] = (0, 0)
        self._kwargs = dict(
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=parse_classes(classes, self.names),
            device=self.device,
            verbose=False,
        )
        if half and self.device != "cpu":
            # Solo se pasa si se pide: en Ultralytics >= 8.4 'half' está deprecado (avisa en cada frame)
            self._kwargs["half"] = True

    def reset(self):
        """Reinicia el tracker (p. ej. al cambiar de fuente)."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        orig_h, orig_w = frame.shape[:2]

        # 1) Reducir resolución
        if self.low_res:
            low_w, low_h = self.low_res  # resize exacto (puede deformar), como el original
        else:
            low_w, low_h = compute_low_res(orig_w, orig_h, self.imgsz)
        low = frame if (low_w, low_h) == (orig_w, orig_h) else cv2.resize(
            frame, (low_w, low_h), interpolation=cv2.INTER_AREA
        )
        self.last_low_res = (low_w, low_h)
        infer_size = _ceil32(max(low_w, low_h))  # evita que Ultralytics amplíe la imagen

        # 2) Inferencia (con o sin tracking)
        t0 = time.perf_counter()
        if self.track:
            results = self.model.track(low, imgsz=infer_size, persist=True, tracker=self.tracker, **self._kwargs)
        else:
            results = self.model.predict(low, imgsz=infer_size, **self._kwargs)
        self.last_infer_ms = (time.perf_counter() - t0) * 1000

        # 3) Proyectar cajas a alta resolución
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        scale_x, scale_y = orig_w / low_w, orig_h / low_h
        xyxy = boxes.xyxy.cpu().numpy() * np.array([scale_x, scale_y, scale_x, scale_y])
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int).tolist() if boxes.id is not None else [None] * len(clss)

        dets = []
        for (x1, y1, x2, y2), c, k, tid in zip(xyxy, confs, clss, ids):
            dets.append(Detection(int(x1), int(y1), int(x2), int(y2), float(c), int(k), self.names[int(k)], tid))
        return dets


# =====================================================================================
# ANALÍTICA: ESTELAS + CONTEO POR LÍNEA
# =====================================================================================
def _side(a, b, p) -> float:
    """>0 si p está a un lado de la recta AB, <0 al otro, 0 encima."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def segments_intersect(p1, p2, a, b) -> bool:
    d1, d2 = _side(a, b, p1), _side(a, b, p2)
    d3, d4 = _side(p1, p2, a), _side(p1, p2, b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def parse_line(spec: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    """'0,0.5,1,0.5' -> línea normalizada (x1,y1,x2,y2) en [0,1]. Vacío -> None."""
    if not spec or not str(spec).strip():
        return None
    parts = [float(v) for v in str(spec).replace(" ", "").split(",")]
    if len(parts) != 4 or not all(0.0 <= v <= 1.0 for v in parts):
        raise ValueError("La línea debe ser 'x1,y1,x2,y2' con valores normalizados entre 0 y 1.")
    return tuple(parts)  # type: ignore[return-value]


@dataclass
class TrackAnalytics:
    """Estelas por ID, IDs únicos vistos y conteo de cruces de una línea virtual (IN/OUT)."""

    line_norm: Optional[tuple[float, float, float, float]] = None
    trail_len: int = 30
    stale_frames: int = 60

    trails: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=30)))
    last_seen: dict = field(default_factory=dict)
    unique_ids: set = field(default_factory=set)
    last_off_line: dict = field(default_factory=dict)  # último punto (no sobre la línea) por ID
    count_in: int = 0
    count_out: int = 0
    _frame_idx: int = 0

    def __post_init__(self):
        n = self.trail_len
        self.trails = defaultdict(lambda: deque(maxlen=n))

    def line_px(self, w: int, h: int):
        if not self.line_norm:
            return None
        x1, y1, x2, y2 = self.line_norm
        return (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))

    def update(self, dets: list[Detection], frame_w: int, frame_h: int):
        self._frame_idx += 1
        line = self.line_px(frame_w, frame_h)
        for d in dets:
            if d.track_id is None:
                continue
            tid = d.track_id
            self.unique_ids.add(tid)
            trail = self.trails[tid]
            p = d.foot
            if line:
                s = _side(line[0], line[1], p)
                prev = self.last_off_line.get(tid)
                if s != 0:
                    # Compara con el último punto que NO estaba sobre la línea: así no se pierde
                    # un cruce aunque un frame caiga justo encima de ella.
                    if prev is not None and (s > 0) != (_side(line[0], line[1], prev) > 0) \
                            and _side(prev, p, line[0]) * _side(prev, p, line[1]) <= 0:
                        if s > 0:  # lado positivo -> "IN" (hacia donde apunta la flecha dibujada)
                            self.count_in += 1
                        else:
                            self.count_out += 1
                    self.last_off_line[tid] = p
            trail.append(p)
            self.last_seen[tid] = self._frame_idx
        # Limpieza de IDs que ya no aparecen
        for tid in [t for t, f in self.last_seen.items() if self._frame_idx - f > self.stale_frames]:
            self.trails.pop(tid, None)
            self.last_seen.pop(tid, None)
            self.last_off_line.pop(tid, None)


# =====================================================================================
# DIBUJO
# =====================================================================================
def color_for(key: int) -> tuple[int, int, int]:
    """Color estable por ID/clase (BGR)."""
    hue = (key * 47) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_detections(frame: np.ndarray, dets: list[Detection], analytics: Optional[TrackAnalytics] = None) -> np.ndarray:
    h, w = frame.shape[:2]
    thick = max(1, round(min(w, h) / 500))  # grosor proporcional a la resolución original
    font_scale = max(0.5, min(w, h) / 1200)

    if analytics is not None:
        for tid, trail in analytics.trails.items():
            if len(trail) > 1:
                pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], False, color_for(tid), thick)

        line = analytics.line_px(w, h)
        if line:
            (ax, ay), (bx, by) = line
            cv2.line(frame, (ax, ay), (bx, by), (0, 255, 255), thick + 1)
            # Flecha normal a la línea que apunta al lado "IN"
            mx, my = (ax + bx) // 2, (ay + by) // 2
            nx, ny = -(by - ay), (bx - ax)
            norm = math.hypot(nx, ny) or 1.0
            L = 40 * thick
            cv2.arrowedLine(frame, (mx, my), (int(mx + nx / norm * L), int(my + ny / norm * L)),
                            (0, 255, 255), thick + 1, tipLength=0.3)

    for d in dets:
        color = color_for(d.track_id if d.track_id is not None else d.cls + 1000)
        cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), color, thick + 1)
        label = f"{d.name} #{d.track_id} {d.conf:.2f}" if d.track_id is not None else f"{d.name} {d.conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        y_text = max(th + base, d.y1)
        cv2.rectangle(frame, (d.x1, y_text - th - base - 4), (d.x1 + tw + 4, y_text), color, -1)
        cv2.putText(frame, label, (d.x1 + 2, y_text - base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thick, cv2.LINE_AA)
    return frame


def draw_hud(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    h, w = frame.shape[:2]
    font_scale = max(0.5, min(w, h) / 1100)
    thick = max(1, round(min(w, h) / 600))
    y = 10
    for text in lines:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        y += th + base + 6
        cv2.rectangle(frame, (8, y - th - base - 4), (16 + tw, y + 2), (0, 0, 0), -1)
        cv2.putText(frame, text, (12, y - base), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)
    return frame


class FPSMeter:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.fps = 0.0
        self._t = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._t is not None:
            inst = 1.0 / max(now - self._t, 1e-6)
            self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._t = now
        return self.fps


def build_hud(fps: float, detector: LowResDetector, dets: list[Detection], analytics: Optional[TrackAnalytics]) -> list[str]:
    lw, lh = detector.last_low_res
    lines = [f"FPS {fps:5.1f} | infer {detector.last_infer_ms:5.1f} ms @ {lw}x{lh} | {detector.device}",
             f"Objetos: {len(dets)}"]
    if analytics is not None and detector.track:
        lines[-1] += f" | IDs unicos: {len(analytics.unique_ids)}"
        if analytics.line_norm:
            lines.append(f"IN: {analytics.count_in}  OUT: {analytics.count_out}")
    return lines


def parse_classes(spec: Union[None, str, Sequence[int]], names: Optional[dict] = None) -> Optional[list[int]]:
    """'0,2' o 'person,car' -> [0, 2]. Vacío / 'all' -> None (todas las clases)."""
    if spec is None:
        return None
    if isinstance(spec, (list, tuple)):
        items = [str(s) for s in spec]
    else:
        if not str(spec).strip() or str(spec).strip().lower() == "all":
            return None
        items = [s.strip() for s in str(spec).split(",") if s.strip()]
    lookup = {v.lower(): k for k, v in (names or {}).items()}
    out = []
    for it in items:
        if it.isdigit():
            out.append(int(it))
        elif it.lower() in lookup:
            out.append(lookup[it.lower()])
        else:
            raise ValueError(f"Clase desconocida: '{it}'")
    return out or None

"""
CCTV YOLO - Interfaz web Gradio multi-entrada.

Mantiene el estilo del repo original (Gradio + inferencia en baja resolución con dibujo en
alta resolución) pero permite elegir la fuente desde la UI: cámara IP/URL (RTSP, HLS, HTTP),
webcam local o archivo de video, además de tracking y conteo por línea.

    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # enlace público temporal de Gradio
    python app.py --host 0.0.0.0  # accesible desde otros equipos de la LAN

NOTA: la webcam y las cámaras RTSP se abren en el equipo donde corre el SERVIDOR
(no en el navegador). En Hugging Face Spaces solo funcionarán URLs públicas y archivos.
"""

import argparse
import threading
from pathlib import Path

import cv2
import gradio as gr

from cctv_core import (
    FPSMeter,
    LowResDetector,
    TrackAnalytics,
    VideoSource,
    WebhookSender,
    build_hud,
    draw_detections,
    draw_hud,
    mask_credentials,
    parse_line,
)

# Stream de demostración del repo original
DEMO_URL = ("https://www.youtube.com/watch?v=MsRyrYYGrRU")

IN_URL = "Cámara IP / URL / ruta"
IN_WEBCAM = "Webcam local"
IN_FILE = "Subir video"

MODELS = ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt", "yolov5nu.pt", "yolov5n6u.pt"]

CONFIG_PATH = Path(__file__).resolve().parent / "config.txt"
DEFAULT_CONFIG = {
    "input_type": IN_URL,
    "url": DEMO_URL,
    "webcam_index": 0,
    "model_name": MODELS[0],
    "imgsz": 320,
    "conf": 0.25,
    "classes": "",
    "track": False,
    "line": "",
    "send_webhook": False,
    "webhook_url": "http://luciano-dashboard-nine.vercel.app/api/events",
    "camera_name": "Puerta Principal",
    "rtsp_transport": "auto",
    "display_width": 1280,
}
_CFG_LOCK = threading.Lock()


def _parse_bool(val: str) -> bool:
    return str(val).strip().lower() in ("1", "true", "si", "sí", "yes", "on")


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Lee config.txt (clave = valor). Si no existe, lo crea con los valores por defecto."""
    cfg = dict(DEFAULT_CONFIG)
    with _CFG_LOCK:
        if not path.exists():
            _write_config_unlocked(cfg, path)
            return cfg
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return cfg

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key not in DEFAULT_CONFIG:
            continue
        default = DEFAULT_CONFIG[key]
        try:
            if isinstance(default, bool):
                cfg[key] = _parse_bool(val)
            elif isinstance(default, int):
                cfg[key] = int(float(val))
            elif isinstance(default, float):
                cfg[key] = float(val)
            else:
                cfg[key] = val
        except ValueError:
            pass
    if cfg["input_type"] not in (IN_URL, IN_WEBCAM, IN_FILE):
        cfg["input_type"] = IN_URL
    if cfg["rtsp_transport"] not in ("auto", "udp", "tcp"):
        cfg["rtsp_transport"] = "auto"
    return cfg


def _write_config_unlocked(cfg: dict, path: Path = CONFIG_PATH):
    lines = [
        "# Configuracion de CCTV YOLO (se guarda automaticamente desde la app Gradio)",
        "# Puedes editar este archivo manualmente y recargar la pagina.",
    ]
    for key, default in DEFAULT_CONFIG.items():
        val = cfg.get(key, default)
        if isinstance(default, bool):
            sval = "true" if val else "false"
        else:
            sval = str(val if val is not None else default)
        lines.append(f"{key} = {sval}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_config(cfg: dict, path: Path = CONFIG_PATH):
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    with _CFG_LOCK:
        _write_config_unlocked(merged, path)


def update_config_fields(path: Path = CONFIG_PATH, **updates):
    cfg = load_config(path)
    cfg.update(updates)
    save_config(cfg, path)


def save_ui_config(input_type, url, webcam_index, model_name, imgsz, conf, classes,
                   track, line, send_webhook, webhook_url, camera_name, rtsp_transport, display_width):
    save_config({
        "input_type": input_type or IN_URL,
        "url": url or "",
        "webcam_index": int(webcam_index or 0),
        "model_name": model_name or MODELS[0],
        "imgsz": int(imgsz or 320),
        "conf": float(conf if conf is not None else 0.25),
        "classes": classes or "",
        "track": bool(track),
        "line": line or "",
        "send_webhook": bool(send_webhook),
        "webhook_url": webhook_url or "",
        "camera_name": camera_name or "Puerta Principal",
        "rtsp_transport": rtsp_transport or "auto",
        "display_width": int(display_width or 1280),
    })


def load_ui_config():
    c = load_config()
    return (
        c["input_type"],
        c["url"],
        c["webcam_index"],
        c["model_name"],
        c["imgsz"],
        c["conf"],
        c["classes"],
        c["track"],
        c["line"],
        c["send_webhook"],
        c["webhook_url"],
        c["camera_name"],
        c["rtsp_transport"],
        c["display_width"],
        gr.update(visible=c["input_type"] == IN_URL),
        gr.update(visible=c["input_type"] == IN_WEBCAM),
        gr.update(visible=c["input_type"] == IN_FILE),
    )


_INIT_CFG = load_config()

# Una ejecución activa por sesión de navegador:
#   _SESSIONS[sid] = {"stop": Event, "src": VideoSource, "analytics": TrackAnalytics | None}
#   _FRAMES[sid]   = {"bgr": np.ndarray, "w": int, "h": int}  (último frame mostrado para dibujar línea)
#   _DRAW[sid]     = {"pt_a": tuple[float, float] | None}      (primer clic A normalizado)
_SESSIONS: dict = {}
_FRAMES: dict = {}
_DRAW: dict = {}
_LOCK = threading.Lock()


def _stop_session(sid: str):
    with _LOCK:
        entry = _SESSIONS.pop(sid, None)
    if entry:
        entry["stop"].set()
        if entry["src"] is not None:
            entry["src"].interrupt()


def _resolve_source(input_type, url, webcam_index, video_file):
    if input_type == IN_WEBCAM:
        return int(webcam_index or 0)
    if input_type == IN_FILE:
        if not video_file:
            raise gr.Error("Sube un archivo de video primero.")
        return video_file if isinstance(video_file, str) else video_file.name
    if not url or not str(url).strip():
        raise gr.Error("Ingresa una URL RTSP/HLS/HTTP o la ruta de un archivo.")
    return str(url).strip()


def _render_preview(bgr: "np.ndarray", line_str: str, pt_a=None):
    """Dibuja la línea actual (y/o el punto A) sobre una copia del frame y la devuelve en RGB."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    try:
        ln = parse_line(line_str)
    except ValueError:
        ln = None
    if ln:
        from cctv_core import TrackAnalytics
        draw_detections(vis, [], TrackAnalytics(line_norm=ln))
    if pt_a is not None:
        ax, ay = int(pt_a[0] * w), int(pt_a[1] * h)
        cv2.circle(vis, (ax, ay), 8, (0, 255, 255), -1)
        cv2.circle(vis, (ax, ay), 10, (0, 0, 0), 2)
        cv2.putText(vis, "A", (ax + 12, max(24, ay - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def capture_preview(input_type, url, webcam_index, video_file, line, rtsp_transport, display_width,
                    request: gr.Request):
    sid = getattr(request, "session_hash", None) or "default"
    with _LOCK:
        running = sid in _SESSIONS
        cached = _FRAMES.get(sid)
    if running and cached is not None:
        _DRAW[sid] = {"pt_a": None}
        return _render_preview(cached["bgr"], line), "Listo: haz **clic en el punto A** y luego **clic en el punto B** sobre la imagen."

    source = _resolve_source(input_type, url, webcam_index, video_file)
    src = VideoSource(source, rtsp_transport=None if rtsp_transport == "auto" else rtsp_transport)
    try:
        src.open()
        ok, frame = src.read()
    except (ConnectionError, FileNotFoundError) as exc:
        raise gr.Error(str(exc))
    finally:
        src.release()

    if not ok or frame is None:
        raise gr.Error("No se pudo capturar ningún frame de la fuente.")

    bgr = _fit_width(frame, int(display_width))
    with _LOCK:
        _FRAMES[sid] = {"bgr": bgr, "w": bgr.shape[1], "h": bgr.shape[0]}
        _DRAW[sid] = {"pt_a": None}
    return _render_preview(bgr, line), "Frame capturado. Haz **clic en el punto A** y luego **clic en el punto B** sobre la imagen."


def on_image_select(line, evt: gr.SelectData, request: gr.Request):
    sid = getattr(request, "session_hash", None) or "default"
    with _LOCK:
        cached = _FRAMES.get(sid)
        session = _SESSIONS.get(sid)
        draw_state = _DRAW.setdefault(sid, {"pt_a": None})

    if cached is None or not evt or evt.index is None:
        return gr.update(), gr.update(), gr.update(), "Primero captura un frame o inicia el video para dibujar la línea."

    x, y = evt.index[0], evt.index[1]
    w, h = cached["w"], cached["h"]
    nx = round(max(0.0, min(1.0, x / max(1, w))), 3)
    ny = round(max(0.0, min(1.0, y / max(1, h))), 3)

    if draw_state["pt_a"] is None:
        draw_state["pt_a"] = (nx, ny)
        hint = f"Punto **A** fijado en `({nx}, {ny})`. Ahora haz **clic en el punto B**."
        if session is not None:
            return gr.update(), gr.update(), gr.update(), hint
        return _render_preview(cached["bgr"], line, pt_a=(nx, ny)), gr.update(), gr.update(), hint

    ax, ay = draw_state["pt_a"]
    draw_state["pt_a"] = None
    new_line = f"{ax:.3f},{ay:.3f},{nx:.3f},{ny:.3f}"
    if session is not None and session.get("analytics") is not None:
        session["analytics"].line_norm = parse_line(new_line)
        hint = f"Línea dibujada: `{new_line}` (la flecha amarilla indica el lado **IN**)."
    elif session is not None:
        hint = f"Línea guardada: `{new_line}`. Pulsa **Detener** e **Iniciar** para activar el conteo."
    else:
        hint = f"Línea dibujada: `{new_line}` (la flecha amarilla indica el lado **IN**)."
    update_config_fields(line=new_line, track=True)
    if session is not None:
        return gr.update(), new_line, True, hint
    return _render_preview(cached["bgr"], new_line), new_line, True, hint


def flip_line(line, request: gr.Request):
    sid = getattr(request, "session_hash", None) or "default"
    try:
        ln = parse_line(line)
    except ValueError as exc:
        raise gr.Error(str(exc))
    if not ln:
        return gr.update(), gr.update(), "No hay línea para invertir."
    flipped = f"{ln[2]:.3f},{ln[3]:.3f},{ln[0]:.3f},{ln[1]:.3f}"
    with _LOCK:
        cached = _FRAMES.get(sid)
        session = _SESSIONS.get(sid)
    if session is not None and session.get("analytics") is not None:
        session["analytics"].line_norm = parse_line(flipped)
    update_config_fields(line=flipped)
    hint = f"Dirección IN/OUT invertida: `{flipped}`"
    if session is not None or cached is None:
        return gr.update(), flipped, hint
    return _render_preview(cached["bgr"], flipped), flipped, hint


def clear_line(request: gr.Request):
    sid = getattr(request, "session_hash", None) or "default"
    with _LOCK:
        cached = _FRAMES.get(sid)
        session = _SESSIONS.get(sid)
        _DRAW[sid] = {"pt_a": None}
    if session is not None and session.get("analytics") is not None:
        session["analytics"].line_norm = None
    update_config_fields(line="")
    if session is not None or cached is None:
        return gr.update(), "", "Línea borrada."
    return _render_preview(cached["bgr"], ""), "", "Línea borrada."


def _fit_width(frame, max_w: int):
    if max_w and frame.shape[1] > max_w:
        h = int(frame.shape[0] * max_w / frame.shape[1])
        return cv2.resize(frame, (int(max_w), h), interpolation=cv2.INTER_AREA)
    return frame


def run_stream(input_type, url, webcam_index, video_file, model_name, imgsz, conf, classes,
               track, line, send_webhook, webhook_url, camera_name, rtsp_transport, display_width,
               request: gr.Request):
    sid = getattr(request, "session_hash", None) or "default"
    _stop_session(sid)  # si ya había un stream en esta sesión, se detiene

    # ---------------------------------------------------------- resolver la fuente
    source = _resolve_source(input_type, url, webcam_index, video_file)

    if send_webhook and not str(line or "").strip():
        line = "0,0.5,1,0.5"
    try:
        line_norm = parse_line(line)
    except ValueError as exc:
        raise gr.Error(str(exc))
    track = bool(track or line_norm or send_webhook)

    try:
        detector = LowResDetector(model_path=model_name, imgsz=int(imgsz), conf=float(conf),
                                  classes=classes, track=track)
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(f"No se pudo cargar el modelo '{model_name}': {exc}")

    analytics = TrackAnalytics(line_norm=line_norm) if track else None
    src = VideoSource(source, rtsp_transport=None if rtsp_transport == "auto" else rtsp_transport)
    try:
        src.open()
    except (ConnectionError, FileNotFoundError) as exc:
        raise gr.Error(str(exc))

    webhook = (
        WebhookSender(webhook_url, camera=camera_name, source=mask_credentials(src.source))
        if (send_webhook and str(webhook_url or "").strip()) else None
    )

    stop = threading.Event()
    with _LOCK:
        _SESSIONS[sid] = {"stop": stop, "src": src, "analytics": analytics}

    fps_meter = FPSMeter()
    status = ""
    try:
        while not stop.is_set():
            ok, frame = src.read()
            if not ok:
                break
            dets = detector(frame)
            if analytics is not None:
                events = analytics.update(dets, frame.shape[1], frame.shape[0])
                if webhook is not None:
                    webhook.record_frame(analytics, events)
            draw_detections(frame, dets, analytics)
            hud = build_hud(fps_meter.tick(), detector, dets, analytics)
            draw_hud(frame, hud)

            with _LOCK:
                pt_a = _DRAW.get(sid, {}).get("pt_a")
            if pt_a is not None:
                fh, fw = frame.shape[:2]
                ax, ay = int(pt_a[0] * fw), int(pt_a[1] * fh)
                cv2.circle(frame, (ax, ay), 8, (0, 255, 255), -1)
                cv2.putText(frame, "A -> clic B", (ax + 12, max(24, ay - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

            wh_info = ""
            if webhook is not None:
                err = f" (último error: {webhook.last_error})" if webhook.last_error else ""
                wh_info = (f"  \n**Dashboard Astro (cada 3s):** {webhook.sent} paquetes "
                           f"({webhook.events_sent} cruces), {webhook.failed} fallidos{err}")
            status = (f"**Fuente ({src.kind}):** `{mask_credentials(src.source)}` — "
                      f"{frame.shape[1]}x{frame.shape[0]}  \n" + "  \n".join(hud) + wh_info)
            out = _fit_width(frame, int(display_width))
            with _LOCK:
                _FRAMES[sid] = {"bgr": out, "w": out.shape[1], "h": out.shape[0]}
            yield cv2.cvtColor(out, cv2.COLOR_BGR2RGB), status

        yield gr.update(), status + "  \n⏹️ **Detenido / fin de la fuente.**"
    finally:
        src.release()
        if webhook is not None:
            webhook.close()
        with _LOCK:
            if _SESSIONS.get(sid, {}).get("stop") is stop:
                _SESSIONS.pop(sid, None)


def stop_stream(request: gr.Request):
    _stop_session(getattr(request, "session_hash", None) or "default")


def _toggle_inputs(input_type):
    return (gr.update(visible=input_type == IN_URL),
            gr.update(visible=input_type == IN_WEBCAM),
            gr.update(visible=input_type == IN_FILE))


with gr.Blocks(title="CCTV YOLO - Multi-Input") as demo:
    gr.Markdown(
        "# CCTV YOLO - Multi-Input Streamer\n"
        "Inferencia YOLO en **baja resolución** y cajas dibujadas sobre el frame **original en alta "
        "resolución**. Elige la fuente, ajusta parámetros y pulsa **Iniciar**."
    )
    with gr.Row():
        with gr.Column(scale=1):
            input_type = gr.Radio([IN_URL, IN_WEBCAM, IN_FILE], value=_INIT_CFG["input_type"], label="Tipo de entrada")
            url = gr.Textbox(label="URL (RTSP, HLS .m3u8, HTTP) o ruta local", value=_INIT_CFG["url"],
                             info="Ej. cámara IP: rtsp://admin:@192.168.0.9:554/onvif1")
            webcam_index = gr.Number(label="Índice de webcam (en el servidor)", value=_INIT_CFG["webcam_index"],
                                     precision=0, visible=_INIT_CFG["input_type"] == IN_WEBCAM)
            video_file = gr.File(label="Video", file_types=["video"], type="filepath",
                                 visible=_INIT_CFG["input_type"] == IN_FILE)

            with gr.Accordion("Modelo e inferencia", open=True):
                model_name = gr.Dropdown(MODELS, value=_INIT_CFG["model_name"], allow_custom_value=True, label="Modelo")
                imgsz = gr.Slider(160, 1280, value=_INIT_CFG["imgsz"], step=32,
                                  label="Resolución de inferencia (lado largo, px)",
                                  info="Menor = más FPS, menos precisión en objetos pequeños")
                conf = gr.Slider(0.05, 0.95, value=_INIT_CFG["conf"], step=0.05, label="Confianza mínima")
                classes = gr.Textbox(label="Clases (vacío = todas)", value=_INIT_CFG["classes"],
                                     placeholder="person  |  person,car  |  0,2")
            with gr.Accordion("Tracking, conteo y Dashboard Astro", open=True):
                track = gr.Checkbox(label="Tracking con IDs persistentes", value=_INIT_CFG["track"])
                line = gr.Textbox(label="Línea de conteo x1,y1,x2,y2 (0-1)", value=_INIT_CFG["line"],
                                  placeholder="0,0.5,1,0.5  (o haz clic A → B en la imagen)")
                with gr.Row():
                    capture_btn = gr.Button("📸 Capturar frame", size="sm")
                    flip_btn = gr.Button("⇄ Invertir IN/OUT", size="sm")
                    clear_line_btn = gr.Button("🗑 Borrar línea", size="sm")
                draw_hint = gr.Markdown(
                    "Tip: pulsa **Capturar frame** (o inicia el video) y haz **clic en A** y **clic en B** sobre la imagen."
                )
                send_webhook = gr.Checkbox(label="Registrar entradas/salidas en Dashboard Astro",
                                           value=_INIT_CFG["send_webhook"])
                webhook_url = gr.Textbox(label="URL del endpoint Astro",
                                         value=_INIT_CFG["webhook_url"])
                camera_name = gr.Textbox(label="Nombre de cámara / tienda", value=_INIT_CFG["camera_name"])
            with gr.Accordion("Avanzado", open=False):
                rtsp_transport = gr.Radio(["auto", "udp", "tcp"], value=_INIT_CFG["rtsp_transport"],
                                          label="Transporte RTSP",
                                          info="Cámaras tipo /onvif1 suelen requerir UDP")
                display_width = gr.Slider(480, 1920, value=_INIT_CFG["display_width"], step=160,
                                          label="Ancho máx. de visualización",
                                          info="Solo afecta a lo que se envía al navegador")
            with gr.Row():
                start_btn = gr.Button("▶ Iniciar", variant="primary")
                stop_btn = gr.Button("⏹ Detener", variant="stop")
            gr.Markdown("💾 *Configuración guardada automáticamente en `config.txt`.*")
        with gr.Column(scale=2):
            output = gr.Image(label="Salida", type="numpy", format="jpeg")
            status = gr.Markdown()

    _cfg_inputs = [
        input_type, url, webcam_index, model_name, imgsz, conf, classes,
        track, line, send_webhook, webhook_url, camera_name, rtsp_transport, display_width,
    ]
    demo.load(load_ui_config, inputs=None, outputs=_cfg_inputs + [url, webcam_index, video_file], queue=False)
    for comp in _cfg_inputs:
        comp.change(save_ui_config, inputs=_cfg_inputs, outputs=None, queue=False)

    input_type.change(_toggle_inputs, input_type, [url, webcam_index, video_file], queue=False)
    capture_btn.click(
        capture_preview,
        inputs=[input_type, url, webcam_index, video_file, line, rtsp_transport, display_width],
        outputs=[output, draw_hint],
    )
    output.select(
        on_image_select,
        inputs=[line],
        outputs=[output, line, track, draw_hint],
        queue=False,
    )
    flip_btn.click(flip_line, inputs=[line], outputs=[output, line, draw_hint], queue=False)
    clear_line_btn.click(clear_line, inputs=None, outputs=[output, line, draw_hint], queue=False)
    start_btn.click(
        run_stream,
        inputs=[input_type, url, webcam_index, video_file, model_name, imgsz, conf, classes,
                track, line, send_webhook, webhook_url, camera_name, rtsp_transport, display_width],
        outputs=[output, status],
        concurrency_limit=4,  # varias sesiones/cámaras en paralelo
    )
    stop_btn.click(stop_stream, None, None, queue=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--inbrowser", action="store_true", help="Abrir el navegador al iniciar")
    a = ap.parse_args()
    demo.queue().launch(server_name=a.host, server_port=a.port, share=a.share, inbrowser=a.inbrowser)

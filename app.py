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

import cv2
import gradio as gr

from cctv_core import (
    FPSMeter,
    LowResDetector,
    TrackAnalytics,
    VideoSource,
    build_hud,
    draw_detections,
    draw_hud,
    mask_credentials,
    parse_line,
)

# Stream de demostración del repo original
DEMO_URL = ("https://edge01.london.nginx.hdontap.com/hosb5/"
            "ng_showcase-coke_bottle-street_fixed.stream/chunklist_w464099566.m3u8")

IN_URL = "Cámara IP / URL / ruta"
IN_WEBCAM = "Webcam local"
IN_FILE = "Subir video"

MODELS = ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt", "yolov5nu.pt", "yolov5n6u.pt"]

# Una ejecución activa por sesión de navegador: session_hash -> (stop_event, VideoSource)
_SESSIONS: dict = {}
_LOCK = threading.Lock()


def _stop_session(sid: str):
    with _LOCK:
        entry = _SESSIONS.pop(sid, None)
    if entry:
        stop, src = entry
        stop.set()
        if src is not None:
            src.interrupt()


def _fit_width(frame, max_w: int):
    if max_w and frame.shape[1] > max_w:
        h = int(frame.shape[0] * max_w / frame.shape[1])
        return cv2.resize(frame, (int(max_w), h), interpolation=cv2.INTER_AREA)
    return frame


def run_stream(input_type, url, webcam_index, video_file, model_name, imgsz, conf, classes,
               track, line, rtsp_transport, display_width, request: gr.Request):
    sid = getattr(request, "session_hash", None) or "default"
    _stop_session(sid)  # si ya había un stream en esta sesión, se detiene

    # ---------------------------------------------------------- resolver la fuente
    if input_type == IN_WEBCAM:
        source = int(webcam_index or 0)
    elif input_type == IN_FILE:
        if not video_file:
            raise gr.Error("Sube un archivo de video primero.")
        source = video_file if isinstance(video_file, str) else video_file.name
    else:
        if not url or not str(url).strip():
            raise gr.Error("Ingresa una URL RTSP/HLS/HTTP o la ruta de un archivo.")
        source = str(url).strip()

    try:
        line_norm = parse_line(line)
    except ValueError as exc:
        raise gr.Error(str(exc))
    track = bool(track or line_norm)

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

    stop = threading.Event()
    with _LOCK:
        _SESSIONS[sid] = (stop, src)

    fps_meter = FPSMeter()
    status = ""
    try:
        while not stop.is_set():
            ok, frame = src.read()
            if not ok:
                break
            dets = detector(frame)
            if analytics is not None:
                analytics.update(dets, frame.shape[1], frame.shape[0])
            draw_detections(frame, dets, analytics)
            hud = build_hud(fps_meter.tick(), detector, dets, analytics)
            draw_hud(frame, hud)

            status = (f"**Fuente ({src.kind}):** `{mask_credentials(src.source)}` — "
                      f"{frame.shape[1]}x{frame.shape[0]}  \n" + "  \n".join(hud))
            out = _fit_width(frame, int(display_width))
            yield cv2.cvtColor(out, cv2.COLOR_BGR2RGB), status

        yield gr.update(), status + "  \n⏹️ **Detenido / fin de la fuente.**"
    finally:
        src.release()
        with _LOCK:
            if _SESSIONS.get(sid, (None,))[0] is stop:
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
            input_type = gr.Radio([IN_URL, IN_WEBCAM, IN_FILE], value=IN_URL, label="Tipo de entrada")
            url = gr.Textbox(label="URL (RTSP, HLS .m3u8, HTTP) o ruta local", value=DEMO_URL,
                             info="Ej. cámara IP: rtsp://admin:@192.168.0.9:554/onvif1")
            webcam_index = gr.Number(label="Índice de webcam (en el servidor)", value=0, precision=0,
                                     visible=False)
            video_file = gr.File(label="Video", file_types=["video"], type="filepath", visible=False)

            with gr.Accordion("Modelo e inferencia", open=True):
                model_name = gr.Dropdown(MODELS, value=MODELS[0], allow_custom_value=True, label="Modelo")
                imgsz = gr.Slider(160, 1280, value=320, step=32, label="Resolución de inferencia (lado largo, px)",
                                  info="Menor = más FPS, menos precisión en objetos pequeños")
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confianza mínima")
                classes = gr.Textbox(label="Clases (vacío = todas)", value="",
                                     placeholder="person  |  person,car  |  0,2")
            with gr.Accordion("Tracking y conteo", open=False):
                track = gr.Checkbox(label="Tracking con IDs persistentes", value=False)
                line = gr.Textbox(label="Línea de conteo x1,y1,x2,y2 (0-1)", value="",
                                  placeholder="0,0.5,1,0.5  (horizontal al centro)")
            with gr.Accordion("Avanzado", open=False):
                rtsp_transport = gr.Radio(["auto", "udp", "tcp"], value="auto", label="Transporte RTSP",
                                          info="Cámaras tipo /onvif1 suelen requerir UDP")
                display_width = gr.Slider(480, 1920, value=1280, step=160, label="Ancho máx. de visualización",
                                          info="Solo afecta a lo que se envía al navegador")
            with gr.Row():
                start_btn = gr.Button("▶ Iniciar", variant="primary")
                stop_btn = gr.Button("⏹ Detener", variant="stop")
        with gr.Column(scale=2):
            output = gr.Image(label="Salida", type="numpy", format="jpeg")
            status = gr.Markdown()

    input_type.change(_toggle_inputs, input_type, [url, webcam_index, video_file])
    start_btn.click(
        run_stream,
        inputs=[input_type, url, webcam_index, video_file, model_name, imgsz, conf, classes,
                track, line, rtsp_transport, display_width],
        outputs=[output, status],
        concurrency_limit=4,  # varias sesiones/cámaras en paralelo
    )
    stop_btn.click(stop_stream, None, None, queue=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    demo.queue().launch(server_name=a.host, server_port=a.port, share=a.share)

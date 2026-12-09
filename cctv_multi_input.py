"""
CCTV YOLO Multi-Input (consola / ventana OpenCV).

Ejemplos:
    python cctv_multi_input.py --source 0 --track                                   # webcam
    python cctv_multi_input.py --source "rtsp://admin:@192.168.0.9:554/onvif1" --track --rtsp-transport udp
    python cctv_multi_input.py --source "https://.../chunklist.m3u8"                # HLS
    python cctv_multi_input.py --source test_video.mp4 --track --line 0,0.6,1,0.6 --save salida.mp4
"""

import argparse
import sys

import cv2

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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CCTV YOLO Multi-Input (inferencia baja-res, render alta-res)")
    p.add_argument("--source", default="0",
                   help="'0' (webcam), 'rtsp://...' (cámara IP), URL m3u8/http, o 'video.mp4'")
    p.add_argument("--model", default="yolo11n.pt",
                   help="Modelo Ultralytics: yolo11n.pt, yolov8n.pt, yolov5nu.pt...")
    p.add_argument("--imgsz", type=int, default=320,
                   help="Lado largo de la inferencia en baja resolución (mantiene aspecto). 320=rápido, 640=preciso")
    p.add_argument("--low-res", type=int, nargs=2, metavar=("W", "H"), default=None,
                   help="Resolución EXACTA de inferencia (como el repo original, p. ej. 320 180). Ignora --imgsz")
    p.add_argument("--classes", default="",
                   help="Clases a detectar: '0' o 'person,car'. Vacío = todas")
    p.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza")
    p.add_argument("--iou", type=float, default=0.45, help="Umbral IoU de NMS")
    p.add_argument("--max-det", type=int, default=100, help="Máximo de detecciones por frame")
    p.add_argument("--track", action="store_true", help="Tracking con IDs persistentes")
    p.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    p.add_argument("--line", default="",
                   help="Línea de conteo normalizada 'x1,y1,x2,y2' (0-1). Requiere --track. Ej: 0,0.5,1,0.5")
    p.add_argument("--webhook", default="",
                   help="URL POST para registrar entradas/salidas (ej: http://127.0.0.1:4321/api/events)")
    p.add_argument("--camera-name", default="Puerta Principal",
                   help="Nombre de la cámara enviado al dashboard")
    p.add_argument("--webhook-key", default="",
                   help="API key opcional (cabecera x-api-key) para el webhook")
    p.add_argument("--device", default=None, help="cuda:0 / cpu (auto por defecto)")
    p.add_argument("--half", action="store_true", help="FP16 en GPU (probar: en GTX 16xx a veces no acelera)")
    p.add_argument("--rtsp-transport", choices=["tcp", "udp"], default=None,
                   help="Transporte RTSP. Las cámaras tipo /onvif1 suelen requerir udp")
    p.add_argument("--save", default=None, help="Guardar el video anotado (ej: salida.mp4)")
    p.add_argument("--no-show", action="store_true", help="No abrir ventana (servidores / headless)")
    return p


def main() -> int:
    args = build_parser().parse_args()

    if args.webhook and not args.line:
        print("[AVISO] --webhook activo sin --line: usando línea horizontal al centro (0,0.5,1,0.5).")
        args.line = "0,0.5,1,0.5"
    if args.line and not args.track:
        print("[AVISO] --line requiere --track; activando tracking automáticamente.")
        args.track = True

    print(f"-> Cargando modelo: {args.model}")
    detector = LowResDetector(
        model_path=args.model,
        imgsz=args.imgsz,
        low_res=args.low_res,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        classes=args.classes,
        track=args.track,
        tracker=args.tracker,
        half=args.half,
    )
    print(f"-> Dispositivo: {detector.device.upper()}")

    analytics = TrackAnalytics(line_norm=parse_line(args.line)) if args.track else None
    webhook = (
        WebhookSender(args.webhook, camera=args.camera_name, source=mask_credentials(args.source),
                      api_key=args.webhook_key or None)
        if args.webhook else None
    )

    src = VideoSource(args.source, rtsp_transport=args.rtsp_transport)
    print(f"-> Conectando a la fuente ({src.kind}): {mask_credentials(src.source)}")
    try:
        src.open()
    except (ConnectionError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(f"-> Fuente abierta: {src.width}x{src.height} @ {src.fps or '?'} fps")
    mode = f"{args.low_res[0]}x{args.low_res[1]} (fijo)" if args.low_res else f"lado largo {args.imgsz}px"
    print(f"-> Inferencia en baja resolución: {mode}")
    draw_state = {"pt_a": None, "cursor": None, "size": (max(1, src.width), max(1, src.height))}

    if not args.no_show:
        print("Controles: clic izq A -> B para dibujar línea | 'f' invertir IN/OUT | 'r' o clic der borrar | 'q'/ESC salir.\n")
        cv2.namedWindow("CCTV YOLO Multi-Input", cv2.WINDOW_NORMAL)

        def _on_mouse(event, x, y, flags, param):
            nonlocal analytics
            fw, fh = draw_state["size"]
            nx = round(max(0.0, min(1.0, x / max(1, fw))), 3)
            ny = round(max(0.0, min(1.0, y / max(1, fh))), 3)
            if event == cv2.EVENT_MOUSEMOVE and draw_state["pt_a"] is not None:
                draw_state["cursor"] = (x, y)
            elif event == cv2.EVENT_LBUTTONDOWN:
                if draw_state["pt_a"] is None:
                    draw_state["pt_a"] = (nx, ny)
                    draw_state["cursor"] = (x, y)
                    print(f"-> Punto A: ({nx}, {ny}) — haz clic en el punto B...")
                else:
                    ax, ay = draw_state["pt_a"]
                    draw_state["pt_a"] = None
                    draw_state["cursor"] = None
                    ln = (ax, ay, nx, ny)
                    if not detector.track:
                        detector.track = True
                    if analytics is None:
                        analytics = TrackAnalytics(line_norm=ln)
                    else:
                        analytics.line_norm = ln
                    print(f"-> Línea fijada: --line {ax:.3f},{ay:.3f},{nx:.3f},{ny:.3f}")
            elif event == cv2.EVENT_RBUTTONDOWN:
                draw_state["pt_a"] = None
                draw_state["cursor"] = None
                if analytics is not None:
                    analytics.line_norm = None
                print("-> Línea borrada.")

        cv2.setMouseCallback("CCTV YOLO Multi-Input", _on_mouse)

    writer = None
    fps_meter = FPSMeter()
    try:
        while True:
            ok, frame = src.read()
            if not ok:
                print("Fin del video o pérdida de conexión con el stream.")
                break

            draw_state["size"] = (frame.shape[1], frame.shape[0])
            dets = detector(frame)
            if analytics is not None:
                events = analytics.update(dets, frame.shape[1], frame.shape[0])
                if webhook is not None:
                    webhook.record_frame(analytics, events)

            draw_detections(frame, dets, analytics)
            if draw_state["pt_a"] is not None:
                ax_px = int(draw_state["pt_a"][0] * frame.shape[1])
                ay_px = int(draw_state["pt_a"][1] * frame.shape[0])
                cv2.circle(frame, (ax_px, ay_px), 7, (0, 255, 255), -1)
                if draw_state["cursor"] is not None:
                    cv2.line(frame, (ax_px, ay_px), draw_state["cursor"], (0, 255, 255), 2)
                cv2.putText(frame, "A -> clic B", (ax_px + 10, max(24, ay_px - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
            draw_hud(frame, build_hud(fps_meter.tick(), detector, dets, analytics))

            if args.save:
                if writer is None:
                    out_fps = src.fps or 25.0
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)

            if not args.no_show:
                cv2.imshow("CCTV YOLO Multi-Input", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("f") and analytics is not None and analytics.line_norm:
                    x1, y1, x2, y2 = analytics.line_norm
                    analytics.line_norm = (x2, y2, x1, y1)
                    print(f"-> Dirección invertida: --line {x2:.3f},{y2:.3f},{x1:.3f},{y1:.3f}")
                elif key == ord("r"):
                    draw_state["pt_a"] = None
                    draw_state["cursor"] = None
                    if analytics is not None:
                        analytics.line_norm = None
                    print("-> Línea borrada.")
                if cv2.getWindowProperty("CCTV YOLO Multi-Input", cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
        if webhook is not None:
            webhook.close()
            print(f"-> Webhook: {webhook.sent} paquetes ({webhook.events_sent} cruces), {webhook.failed} fallidos")
        if writer is not None:
            writer.release()
            print(f"-> Video guardado en: {args.save}")
        cv2.destroyAllWindows()

    if analytics is not None:
        print(f"Resumen: IDs únicos={len(analytics.unique_ids)}  IN={analytics.count_in}  OUT={analytics.count_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

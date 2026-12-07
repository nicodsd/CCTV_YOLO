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
    p.add_argument("--device", default=None, help="cuda:0 / cpu (auto por defecto)")
    p.add_argument("--half", action="store_true", help="FP16 en GPU (probar: en GTX 16xx a veces no acelera)")
    p.add_argument("--rtsp-transport", choices=["tcp", "udp"], default=None,
                   help="Transporte RTSP. Las cámaras tipo /onvif1 suelen requerir udp")
    p.add_argument("--save", default=None, help="Guardar el video anotado (ej: salida.mp4)")
    p.add_argument("--no-show", action="store_true", help="No abrir ventana (servidores / headless)")
    return p


def main() -> int:
    args = build_parser().parse_args()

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
    if not args.no_show:
        print("Presiona 'q' o ESC en la ventana para salir.\n")
        cv2.namedWindow("CCTV YOLO Multi-Input", cv2.WINDOW_NORMAL)

    writer = None
    fps_meter = FPSMeter()
    try:
        while True:
            ok, frame = src.read()
            if not ok:
                print("Fin del video o pérdida de conexión con el stream.")
                break

            dets = detector(frame)
            if analytics is not None:
                analytics.update(dets, frame.shape[1], frame.shape[0])

            draw_detections(frame, dets, analytics)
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
                if cv2.getWindowProperty("CCTV YOLO Multi-Input", cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
        if writer is not None:
            writer.release()
            print(f"-> Video guardado en: {args.save}")
        cv2.destroyAllWindows()

    if analytics is not None:
        print(f"Resumen: IDs únicos={len(analytics.unique_ids)}  IN={analytics.count_in}  OUT={analytics.count_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

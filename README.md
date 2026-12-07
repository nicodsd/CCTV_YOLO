# Fast Real-time Object Detection with High-Res Output

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5n6-6.1-orange?style=for-the-badge&logo=YOLO&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-Enabled-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-3.4.2-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-3.1.4-blueviolet?style=for-the-badge&logo=gradio&logoColor=white)
[![Deployed on Hugging Face](<https://img.shields.io/badge/Deployed%20on-Hugging%20Face-yellow?style=for-the-badge&logo=huggingface&logoColor=white>)](https://huggingface.co/spaces/Sanshruth/CCTV_YOLO?embed=true)
![image](https://github.com/user-attachments/assets/2cbae46f-e9de-48db-96f8-d439536ad703)

## Overview

Live stream of Las Vegas sidewalk traffic cam, processed with YOLOv5n6 on low-resolution frames, with results drawn on high-resolution frames.

This project demonstrates **real-time object detection** using the YOLOv5n6 model with **low-resolution inference** for high-speed processing, while drawing the results on **high-resolution frames**. The object detection pipeline is deployed as a Gradio app and streams live data from an external camera feed.

### Features

- **YOLOv5n6 Model**: Pre-trained object detection model optimized for speed and accuracy.
- **Low-resolution Processing**: Efficiently processes frames in low resolution (320x180) while mapping results to high-res images.
- **Gradio Interface**: Interactive Gradio interface with real-time video stream processing.
- **CUDA Support**: Optimized for CUDA-enabled GPUs, ensuring fast inference times.

### Model Details

- **Model**: YOLOv5n6 (`yolov5n6.pt`)
- **Confidence Threshold**: 0.25
- **IOU Threshold**: 0.45
- **Max Detections**: 100 objects per frame

### How It Works

The pipeline processes a live video stream, detecting objects in each frame using YOLOv5n6. Bounding boxes are drawn on the high-resolution frames based on detections from the low-resolution inference.

---

## 🇪🇸 Versión Multi-Input (fork adaptado)

| Archivo                 | Rol                                                                                        |
| ----------------------- | ------------------------------------------------------------------------------------------ |
| `cctv_core.py`        | Núcleo compartido: entradas, lector sin lag, detector baja-res, tracking, conteo y dibujo |
| `cctv_multi_input.py` | CLI con ventana OpenCV (`--source`, `--track`, `--line`, `--save`...)              |
| `app.py`              | Interfaz Gradio con selector de entrada (URL/RTSP, webcam, subir video)                    |

**Mejoras respecto al original**

- **Entradas universales**: webcam (`0`, `1`), RTSP/RTMP, HLS `.m3u8`, HTTP y archivos locales.
- **Baja resolución real**: se pasa `imgsz` igual al tamaño reducido. Sin eso Ultralytics vuelve a
  ampliar el frame de 300x300 a 640x640 y la optimización no tiene efecto. Por defecto se conserva la
  relación de aspecto (lado largo = `--imgsz`); `--low-res W H` reproduce el resize fijo original.
- **Sin saltos ni lag**: en fuentes en vivo, un hilo guarda solo el último frame (se descartan los que no
  se alcanzan a procesar) y reconecta si se cae el stream. Reemplaza al `frame_count % 30` y a
  `CAP_PROP_BUFFERSIZE`, que FFmpeg suele ignorar.
- **Tracking** (`--track`, ByteTrack/BoT-SORT): IDs persistentes, estelas, IDs únicos y conteo IN/OUT
  con una línea virtual (`--line x1,y1,x2,y2` normalizada 0-1).
- Los umbrales `conf`/`iou`/`max_det` se pasan en cada llamada (en la API actual de Ultralytics,
  `model.conf = ...` no tiene efecto).

> **Modelo:** `yolov5n6.pt` es un checkpoint del repo antiguo `ultralytics/yolov5` y la librería
> `ultralytics` no lo carga: lo reemplaza sola por `yolov5n6u.pt` y lo descarga. Además, los modelos `*6`
> están pensados para 1280 px. Por defecto se usa `yolo11n.pt`, que es más preciso y rápido a 320 px.

### Instalación (GPU NVIDIA, p. ej. GTX 1650)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Uso CLI

```bash
# Cámara IP (las cámaras tipo /onvif1 suelen necesitar UDP)
python cctv_multi_input.py --source "rtsp://admin:@192.168.0.9:554/onvif1" --track --rtsp-transport udp
# Webcam, solo personas, con conteo en una línea horizontal al 60 % de la altura
python cctv_multi_input.py --source 0 --classes person --line 0,0.6,1,0.6
# Stream HLS de demostración
python cctv_multi_input.py --source "https://edge01.london.nginx.hdontap.com/hosb5/ng_showcase-coke_bottle-street_fixed.stream/chunklist_w464099566.m3u8"
# Archivo local, guardando el resultado sin abrir ventana
python cctv_multi_input.py --source test_video.mp4 --track --save salida.mp4 --no-show
```

Opciones útiles: `--imgsz 320|480|640`, `--conf`, `--model yolo11s.pt`, `--tracker botsort.yaml`,
`--half`, `--device cpu`. Ver `python cctv_multi_input.py -h`.

### Uso Gradio

```bash
python app.py                  # http://127.0.0.1:7860
python app.py --host 0.0.0.0   # accesible desde la LAN
```

La webcam y las cámaras RTSP se abren en el equipo que ejecuta el **servidor**, no en el navegador.

---

### Usage

1. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/SanshruthR/CCTV_YOLO.git
   cd cctv-yolo
   pip install -r requirements.txt
   ```
2. Run the script:

   ```Shell
   python app.py
   ```
3. Access the Gradio interface, choose an input source and press **Iniciar**.

### Deployment

This project is deployed on **Hugging Face Spaces**. You can interact with the app via the following link:

[Live Demo on Hugging Face](https://huggingface.co/spaces/Sanshruth/CCTV_YOLO?embed=true)

### License

This project is licensed under the MIT License.

import socket
import cv2
import time
import subprocess
import numpy as np

# ==============================
# CONFIGURACIÓN DEL DRON
# ==============================
DRON_IP = "192.168.28.1"
DRON_PORT = 7080
LOCAL_PORT = 7070
SIGNAL_TIMEOUT = 2.0
ROTATE_ANGLE = 180
TARGET_WIDTH = 640
TARGET_HEIGHT = 480

# Comando para iniciar el stream MJPEG del dron
START_CMD = bytes.fromhex("cc5a01820236b7")

# Ruta de FFmpeg (ya instalado por Chocolatey)
FFMPEG_PATH = r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"

# ==============================
# FUNCIONES
# ==============================
def enviar_comando_inicio():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(2)
            sock.sendto(START_CMD, (DRON_IP, DRON_PORT))
            print(f"Comando enviado a {DRON_IP}, iniciando flujo MJPEG...")
    except Exception as e:
        print(f"Error de red: {e}")

def es_frame_valido(frame):
    """Detecta si el frame no está corrupto (verde, negro o muy uniforme)"""
    if frame is None or frame.size == 0:
        return False
    mean_bgr = cv2.mean(frame)[:3]
    # Descarta frames demasiado verdes
    if mean_bgr[1] > 150 and mean_bgr[0] < 80 and mean_bgr[2] < 80:
        return False
    _, stddev = cv2.meanStdDev(frame)
    if stddev.mean() < 8:
        return False
    # Detectar si la mitad de la imagen es blanco puro (255)
    hist = cv2.calcHist([frame], [1], None, [256], [0,256])
    if hist[255] > frame.size * 0.5:
        return False
    return True

def procesar_frame(frame):
    """Rotación, redimensión y mejora de brillo/contraste"""
    if ROTATE_ANGLE == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif ROTATE_ANGLE == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif ROTATE_ANGLE == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    
    frame = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=5)
    return frame

# ==============================
# INICIO DEL STREAM UDP
# ==============================
enviar_comando_inicio()
time.sleep(2)  # Espera 2 segundos para estabilizar flujo UDP

print("Iniciando recepción UDP... Presiona ESC para salir.")

# Construimos el comando FFmpeg tolerante a paquetes incompletos
ffmpeg_cmd = [
    FFMPEG_PATH,
    "-loglevel", "quiet",
    "-fflags", "nobuffer",
    "-flags", "low_delay",
    "-probesize", "32",
    "-analyzeduration", "0",
    "-i", f"udp://0.0.0.0:{LOCAL_PORT}?fifo_size=5000000&overrun_nonfatal=1&buffer_size=65535",
    "-f", "rawvideo",
    "-pix_fmt", "bgr24",
    "-"
]

frame_size = TARGET_WIDTH * TARGET_HEIGHT * 3
last_good_frame = None
last_frame_time = time.time()

# Ejecutamos FFmpeg
process = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8)

try:
    while True:
        raw_frame = process.stdout.read(frame_size)
        if len(raw_frame) != frame_size:
            # Ignoramos frame incompleto y esperamos el siguiente
            print("Frame incompleto detectado, esperando próximo...")
            time.sleep(0.01)
            continue

        frame = np.frombuffer(raw_frame, np.uint8).reshape((TARGET_HEIGHT, TARGET_WIDTH, 3))
        current_time = time.time()

        if es_frame_valido(frame):
            last_good_frame = procesar_frame(frame)
            last_frame_time = current_time

        # Mostrar último frame válido
        if last_good_frame is not None:
            display_frame = last_good_frame.copy()
            if current_time - last_frame_time > SIGNAL_TIMEOUT:
                cv2.putText(display_frame, "SEÑAL DÉBIL / PAQUETES PERDIDOS",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("FPV Drone Estable", display_frame)

        # Salida limpia con ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

except KeyboardInterrupt:
    print("Interrumpido por el usuario.")

finally:
    process.kill()
    cv2.destroyAllWindows()
    print("Recursos liberados correctamente.")
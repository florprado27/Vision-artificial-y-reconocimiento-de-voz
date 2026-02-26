import cv2
import time
import sounddevice as sd
import numpy as np

class DroidCam:
    def __init__(self, ip, puerto):
        self.url_video = f"http://{ip}:{puerto}/video"
        self.cap = None
        self.fs = 22050
        self.dispositivo_mic = None
        self.audio_cliente = None
    
    def conectar_camara(self):
        print(f"Conectando camara a: {self.url_video}...")
        self.cap = cv2.VideoCapture(self.url_video)
        time.sleep(1)
        if not self.cap.isOpened():
            print(" ERROR: No se pudo conectar al video de DroidCam.")
            return False
        print(" Camara lista.")
        return True

    def leer_frame(self):
        """Entrega el frame actual para procesamiento en vivo en el main"""
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None

    def conectar_mic(self):
        print("\n--- Dispositivos de Audio Disponibles ---")
        devs = sd.query_devices()
        for i, d in enumerate(devs):
            if d['max_input_channels'] > 0:
                print(f"ID: {i} - {d['name']}")
        
        self.dispositivo_mic = int(input("\nSelecciona el ID del Micrófono DroidCam: "))
        print(f" Micrófono {self.dispositivo_mic} seleccionado.")

    def obtener_audio_cliente(self, duracion=2.5):
        input(f"\n[PRESIONA ENTER PARA GRABAR {duracion} seg]")
        print("Grabando...")
        grabacion = sd.rec(int(duracion * self.fs), samplerate=self.fs, 
                            channels=1, device=self.dispositivo_mic)
        sd.wait()
        return grabacion.flatten()

    def liberar(self):
        if self.cap: self.cap.release()
        cv2.destroyAllWindows()
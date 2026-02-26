import os
import pandas as pd
import librosa
from Procesamiento_Aud import EscucharAudio

class DB_Aud:
    def __init__(self, carpeta_base, procesador_audio=EscucharAudio):
        self.carpeta = carpeta_base
        self.escuchar = procesador_audio 
        self.datos_audios_seg = [] # Caracteristicas de los segmentos
        
        self.datos_dtw_x = []
        self.datos_dtw_y = []

    def procesar_carpeta_aud(self):
        clases = ["Banana", "Manzana", "Pera", "Naranja"]
        frecuencia_muestreo = 22050

        for clase in clases:
            ruta_clase = os.path.join(self.carpeta, clase)
            if not os.path.exists(ruta_clase): continue
            print(f"Procesando carpeta de audio: {clase}...")
            
            archivos = [f for f in os.listdir(ruta_clase) if f.lower().endswith('.wav')]
            for nombre_audio in archivos:
                ruta_completa = os.path.join(ruta_clase, nombre_audio)
                try:
                    #  Cargar audio
                    y, sr = librosa.load(ruta_completa, sr=frecuencia_muestreo)
                    
                    #  Euclidiano (CSV)
                    encontrado, datos_seg = self.escuchar.obtener_datos_seg(y) 
                    if datos_seg:
                        fila_csv = [clase] + datos_seg
                        self.datos_audios_seg.append(fila_csv)
                    
                    encontrado_dtw, sec_dtw = self.escuchar.obtener_datos_dtw(y)
                    if encontrado_dtw:
                        self.datos_dtw_x.append(sec_dtw)
                        self.datos_dtw_y.append(clase)
                        
                except Exception as e:
                    print(f" Error procesando {nombre_audio}: {e}")
                    continue
                          
                        
            

        print(f"Procesamiento de audios terminado. Total muestras: {len(self.datos_audios_seg)}")

    def guardar_csv(self, nombre_archivo):
        # 1. Definimos las 12 columnas de features + la clase
        columnas = ["Clase"] + [f"feat_{i+1}" for i in range(12)]
        
        try:
            # 2. Creamos el DataFrame
            df = pd.DataFrame(self.datos_audios_seg, columns=columnas)
            
            # 3. Guardamos en el disco
            df.to_csv(nombre_archivo, index=False)
            print(f" Archivo '{nombre_archivo}' guardado con éxito con {len(columnas)} columnas.")
            
        except ValueError as e:
            print(f" ERROR de Dimensiones: {e}")
            print(f"Revisa que tu Procesador_Aud devuelva exactamente 12 datos.")
        
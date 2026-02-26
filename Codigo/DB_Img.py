import os
import cv2
import pandas as pd
import numpy as np

class DB_Img:
    def __init__(self, carpeta_base):
        self.carpeta_base = carpeta_base
        self.datos = []
        self.clases = ["Banana", "Manzana", "Naranja", "Pera"]
        from Procesamiento_Img import VerImagen
        self.ver = VerImagen()

    def procesar_carpeta_img(self):
        for clase in self.clases:
            ruta_clase = os.path.join(self.carpeta_base, clase)
            if not os.path.exists(ruta_clase): continue
            archivos = [f for f in os.listdir(ruta_clase) if f.endswith(('.jpg', '.png', '.jpeg'))]
            for archivo in archivos:
                img = cv2.imread(os.path.join(ruta_clase, archivo))
                if img is None: continue
                res = self.ver.procesar_imagen(img)
                if res["SUAVE"]["exito"]:
                    self.datos.append([clase] + res["SUAVE"]["datos"])

    def guardar_csv(self, nombre_archivo):
        columnas = ["Clase", "Area", "H1", "H2", "H3", "H6", "R", "G", "B"]
        df = pd.DataFrame(self.datos, columns=columnas)
        df.to_csv(nombre_archivo, index=False)
        print(f"Base de datos guardada en {nombre_archivo}")
import cv2
import numpy as np

"""Esta clase se encarga de pre-procesar la imagen para luego extraer las caracterisitas (forma y color) que luego se guardaran en la base de datos.
   Usamos binarización adapatativa por la variante de iluminación, OTSU es muy rigida"""

class VerImagen:
    def _extraer_datos_base(self, bin_img, frame_original):
        
        cnts, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) #Localizamos contornos en la imagen binaria
        if not cnts: return False, None, None, bin_img 
        c = max(cnts, key=cv2.contourArea) #Seleccionamos el objeto más grande
        if cv2.contourArea(c) < 1500: return False, None, c, bin_img #Librarme del ruido

        mask = np.zeros((500, 500), np.uint8) #Aislamiento
        cv2.drawContours(mask, [c], -1, 255, -1)
        #Extracción de caracteristicas
        m = cv2.moments(mask) 
        hu = cv2.HuMoments(m).flatten()
        hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-15)
        col = cv2.mean(frame_original, mask=mask)[:3] #RGB
        
        datos = [cv2.contourArea(c), hu_log[0], hu_log[1], hu_log[2], hu_log[5], col[2], col[1], col[0]]
        return True, datos, c, mask

    def procesar_imagen(self, imagen):
        img_500 = cv2.resize(imagen, (500, 500)) #Reajuste
        img_azul = img_500[:, :, 0] #Fonodo azul
        img_blur = cv2.GaussianBlur(img_azul, (7, 7), 0) #Filtro
        bin_s = cv2.adaptiveThreshold(img_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 101, 10) #Binarización adaptativa
        exito_s, datos_s, cont_s, mask_s = self._extraer_datos_base(bin_s, img_500) 
        return {"SUAVE": {"exito": exito_s, "datos": datos_s, "contorno": cont_s}, "FRAME_ORIGINAL": img_500}
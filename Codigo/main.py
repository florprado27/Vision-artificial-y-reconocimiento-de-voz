import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import librosa

# Import Hardware y DBs2
from DroidCam import DroidCam
from DB_Img import DB_Img
from DB_Aud import DB_Aud

# Import Motores de Procesamiento
from Procesamiento_Img import VerImagen
from Procesamiento_Aud import EscucharAudio

# Import Algoritmos
from kmeans import K_Means, Normalizador
from knn import KNN

# ==========================================
# CONFIGURACION GLOBAL
# ==========================================
IP_DROIDCAM ="10.83.56.175" #"10.68.8.154"facu  #"10.83.56.175"celu   #192.168.100.65"casa
PORT_DROIDCAM="4747"
CARPETA_AUD = "D:/Users/Florencia/Desktop/UNI/Para rendir/8vo semestre/IA I/Proyecto-PRADO/Audios"
CARPETA_IMG = "D:/Users/Florencia/Desktop/UNI/Para rendir/8vo semestre/IA I/Proyecto-PRADO/Imagenes"
CSV_AUD = "datos_audios.csv"
CSV_IMG = "datos_imagenes.csv"
CSV_CENTROIDES = "centroides_kmeans.csv"

class SistemaCentral:
    def __init__(self):
        self.droid = DroidCam(IP_DROIDCAM,PORT_DROIDCAM)
        self.ojo = VerImagen()
        self.oido = EscucharAudio()
        
        # Inteligencia de Imagen
        self.motor_kmeans = K_Means(k=4)
        self.escalador_img = Normalizador()
        
        # Inteligencia de Audio
        self.motor_knn = KNN(k=7)
        
        self.listo_img = False
        self.listo_aud = False

    def menu_principal(self):
        while True:
            os.system('cls' if os.name == 'nt' else 'clear')
            print("=== MAQUINA EXPENDEDORA DE FRUTAS ===")
            print("1. Analisis DB_Imagenes")
            print("2. Analisis DB_Audios")
            print("3. Programa En Vivo")
            print("4. Salir")
            opc = input("\nSeleccione una opción: ")
            
            if opc == "1": self.analisis_db_fotos()
            elif opc == "2": self.analisis_db_audios()
            elif opc == "3": self.programa_en_vivo()
            elif opc == "4": break

    
    # OPCIÓN 1: ANALISIS DB IMAGENES 
    
    def analisis_db_fotos(self):
        db = DB_Img(CARPETA_IMG)
        db.procesar_carpeta_img()
        db.guardar_csv(CSV_IMG)
        df = pd.read_csv(CSV_IMG)
        
        caract = ["Area", "H1", "H2", "H3", "H6", "R", "G", "B"] #selección
        X_raw = df[caract].values #Caracteristicas crudo
        Y = df["Clase"].values #etiquedas
        
        
        PESOS = np.array([
            0.001,  # Area (Ignorado, depende de la cámara)
            20.0,   # H1 (para las Bananas y Naranjas)
            2.0,    # H2 (para evitar ruido)
            60.0,   # H3 ASIMETRÍA (Al máximo: Pera vs Manzana)
            1.0,    # H6 
            40.0,   # R (Rojo muy alto para Manzana)
            30.0,   # G (Subimos el Verde  Pera)
            5.0     # B (Le damos un poco de margen a la iluminación)
        ])
        
        # 1. Normalizar y Pesar 
        self.escalador_img.fit(X_raw)
        X_pesado = self.escalador_img.transform(X_raw) * PESOS
        
        mejor_pureza = 0
        print("--- Buscando la mejor configuración (semilla) ---")
        for _ in range(1000):
            etiquetas = self.motor_kmeans.fit(X_pesado)
            
            # Cálculo de pureza
            aciertos = 0
            for i in range(4):
                mask = (etiquetas == i)
                if np.any(mask):
                    aciertos += df[mask]["Clase"].value_counts().max()
            
            pureza = (aciertos / len(df)) * 100
            if pureza > mejor_pureza:
                mejor_pureza = pureza
                mejor_c = self.motor_kmeans.centroides.copy()
                mejor_e = etiquetas.copy()

        # Configurar modelo ganador
        self.motor_kmeans.centroides = mejor_c
        self.motor_kmeans.etiquetar_clusters(X_pesado, Y, mejor_e)
        
        # Guardar 
        df_save = pd.DataFrame(mejor_c, columns=caract)
        df_save.insert(0, "Identidad", [self.motor_kmeans.etiquetas_map[i] for i in range(4)])
        df_save.to_csv(CSV_CENTROIDES, index=False)
        
        print(f" Pureza alcanzada: {mejor_pureza:.2f}%!")
        # Llamar a la gráfica (usa los datos ya pesados)
        self.motor_kmeans.graficar_kmeans(X_pesado, Y, mejor_e)
        
        input("\nProceso de imagenes completado. Presiona Enter para volver...")
        self.listo_img=True

    # -------------------------------------------------------------------
    # OPCIÓN 2: ANALISIS DB AUDIOS (SIN CAMBIOS)
    # -------------------------------------------------------------------
    def analisis_db_audios(self):
        print("\n--- Procesando Base de Datos de Audios ---")
        
        # 1. Extracción y Guardado
        db = DB_Aud(CARPETA_AUD, self.oido)
        db.procesar_carpeta_aud()
        db.guardar_csv(CSV_AUD)
        
        # 2. Preparar datos desde el CSV para el KNN Euclidiano
        df = pd.read_csv(CSV_AUD)
        X_euclidiano = df.iloc[:, 1:].values # Todas las filas, desde la columna 1 en adelantes
        y_etiquetas = df["Clase"].values     
        
        # 3. Entrenamiento (Memorización en tu KNN Manual)
        self.motor_knn.entrenar_euclidiano(X_euclidiano, y_etiquetas)
        self.motor_knn.entrenar_dtw(db.datos_dtw_x, db.datos_dtw_y)
        
        self.listo_aud = True
        print(" Audios procesados y ambos motores (Euclidiano y DTW) entrenados.")
        
        # ==========================================
        # NUEVO: SECCIÓN DE VISUALIZACIÓN
        # ==========================================
        print("\n--- Generando Gráficos de Análisis ---")
        
        # A. Gráfico del Perfil Segmentado (ADN de 12 características)
        if len(X_euclidiano) > 0:
            print("1. Graficando perfil de características (Ejemplo del primer audio)...")
            # Le pasamos solo la primera fila (el primer audio) a la función
            self.motor_knn.graficar_perfil_segmentado(X_euclidiano[0])
            
        # B. Gráfico de Fronteras de Decisión
        if len(X_euclidiano) > 0:
            print("2. Graficando fronteras de decisión KNN (Proyección 2D)...")
            # Le pasamos todos los datos para que el algoritmo pinte el mapa
            self.motor_knn.graficar_fronteras_knn(X_euclidiano, y_etiquetas)
            
        # C. Gráfico de Alineación DTW
        """if len(db.datos_dtw_x) >= 2:
            print("3. Graficando alineación DTW (Comparando audio 1 vs audio 2)...")
            # Agarramos las primeras dos secuencias y sus nombres para compararlas
            seq1 = db.datos_dtw_x[0]
            seq2 = db.datos_dtw_x[1]
            clase1 = db.datos_dtw_y[0]
            clase2 = db.datos_dtw_y[1]
            self.motor_knn.graficar_alineacion_dtw(seq1, seq2, nombre1=clase1, nombre2=clase2)"""

        input("\nPresiona Enter para continuar con el menú principal...")

    # ----------------------------------------- -------------------------
    # OPCIÓN 3: PROGRAMA EN VIVO
    # -------------------------------------------------------------------
    def programa_en_vivo(self):
        # 1. VERIFICAR QUE LOS CEREBROS ESTÉN ENTRENADOS
        if not hasattr(self, 'listo_img') or not self.listo_img:
            print("\n ERROR: Primero debes analizar las Imágenes (Opción 1).")
            input("Enter para continuar...")
            return
        if not hasattr(self, 'listo_aud') or not self.listo_aud:
            print("\n ERROR: Primero debes analizar los Audios (Opción 2).")
            input("Enter para continuar...")
            return

        # 2. CONECTAR HARDWARE (Cámara)
        print("\n--- INICIANDO PROTOCOLO EN VIVO ---")
        while True:
            exito_cam = self.droid.conectar_camara()
            if exito_cam:
                break 
            else:
                print("\n TIPS: Revisá que DroidCam esté abierto en tu celu y conectado al WiFi.")
                reintentar = input("¿Querés intentar conectarte de nuevo? (s/n): ").lower()
                if reintentar != 's':
                    print("Cancelando conexión. Volviendo al menú principal...")
                    return 
        
        fotos_dict = {}
        # Los mismos súper pesos que usamos en el entrenamiento de la DB
        PESOS = np.array([0.001, 35.0, 5.0, 50.0, 1.0, 30.0, 10.0, 0.1])
        
        print("\n--- FASE 1: LLENANDO LA ESTANTERÍA ---")
        print(" > Muestra 4 frutas a la cámara.")
        print(" > Presiona 'ESPACIO' para guardar la fruta detectada.")
        print(" > Presiona 'q' para salir de emergencia.")

        # BUCLE DE FOTOS
        while len(fotos_dict) < 4:
            frame = self.droid.leer_frame()
            if frame is None: continue
            
            res = self.ojo.procesar_imagen(frame)
            frame_v = res["FRAME_ORIGINAL"].copy()
            pred = "Buscando..."
            
            if res["SUAVE"]["exito"]:
                datos_crudos = np.array([res["SUAVE"]["datos"]])
                d_norm = self.escalador_img.transform(datos_crudos)[0]
                d_pesado = d_norm * PESOS
                _, pred = self.motor_kmeans.predict(d_pesado)
                cv2.drawContours(frame_v, [res["SUAVE"]["contorno"]], -1, (0, 255, 0), 2)
            
            cv2.putText(frame_v, f"IA: {pred.upper()}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame_v, f"Estanteria: {len(fotos_dict)}/4", (220, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("ESCANEANDO STOCK", frame_v)
            
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord(' ') and pred != "Buscando...":
                cv2.putText(frame_v, "GUARDAR? (S/N)", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 3)
                cv2.imshow("ESCANEANDO STOCK", frame_v)
                
                while True:
                    k = cv2.waitKey(0) & 0xFF
                    if k == ord('s'):
                        fotos_dict[pred.lower()] = res["FRAME_ORIGINAL"].copy()
                        print(f" Se guardó: {pred.upper()}")
                        break
                    elif k == ord('n'): 
                        break
            elif tecla == ord('q'): 
                break

        cv2.destroyWindow("ESCANEANDO STOCK")
        
        # Validación: Si salieron con 'q' antes de llegar a 4 fotos
        if len(fotos_dict) == 0:
            print("\n ERROR: La estantería quedó vacía. Cancelando atención.")
            return

        # -------------------------------------------------------------------
        # FASE 2: ATENCIÓN AL CLIENTE CONTINUA
        # -------------------------------------------------------------------
        print("\n" + "="*50)
        print(" FASE 2: ATENCIÓN AL CLIENTE (EUCLIDIANO vs DTW)")
        print("="*50)
        
        fotos_dict_lower = {k.lower(): v for k, v in fotos_dict.items()}
        print(f"Stock disponible: {list(fotos_dict_lower.keys())}")
        
        # Conectamos el micrófono RECIÉN ACÁ, para que no estorbe mientras sacamos fotos
        self.droid.conectar_mic()
        
        # BUCLE DE ATENCIÓN (VOZ)
        while True:
            #r"D:\Users\Florencia\Desktop\UNI\Para rendir\8vo semestre\IA I\Proyecto-PRADO\Audios\Banana\nuevo_25.wav"
            audio_vivo=librosa.load(r"D:\Users\Florencia\Desktop\UNI\Para rendir\8vo semestre\IA I\Proyecto-PRADO\Audios\Pera\nuevo_3.wav", sr=22050)
            """audio_vivo = self.droid.obtener_audio_cliente(duracion=2.5)"""
            
            exito_dtw, secuencia_dtw = self.oido.obtener_datos_dtw(audio_vivo)
            exito_euc, datos_euc = self.oido.obtener_datos_seg(audio_vivo)
            
            if not exito_dtw or not exito_euc:
                print(" No te escuché bien o el audio fue muy corto. Intentá de nuevo.")
                continue
            
            
            pred_euc = self.motor_knn.clasificar_euclidiano(np.array(datos_euc)).lower()
            pred_dtw = self.motor_knn.clasificar_dtw(secuencia_dtw).lower()
            
            print("\n--- RESULTADOS DE LOS MOTORES ---")
            print(f"[1] Motor Euclidiano (12 características): {pred_euc.upper()}")
            print(f"[2] Motor DTW (Alineación temporal)    : {pred_dtw.upper()}")
            
            opcion = input("\n¿Qué modelo acertó? (1: Euclidiano | 2: DTW | 3: Ninguno): ")
            
            if opcion == "1":
                res_aud = pred_euc
                print(" ¡Punto para el modelo Euclidiano!")
            elif opcion == "2":
                res_aud = pred_dtw
                print(" ¡Punto para el modelo DTW!")
            else:
                print(" Lástima, ninguno acertó. Vamos a intentar de nuevo.")
                continue
            
            if res_aud in fotos_dict_lower:
                print(f" Entregando pedido: {res_aud.upper()}...")
                foto_gigante = cv2.resize(fotos_dict_lower[res_aud], (600, 600))
                cv2.putText(foto_gigante, f"AQUI TIENE: {res_aud.upper()}", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                
                nombre_ventana = f"ENTREGA: {res_aud.upper()}"
                cv2.imshow(nombre_ventana, foto_gigante)
                cv2.waitKey(3000) 
                cv2.destroyWindow(nombre_ventana)
            else:
                print(f" Lo siento, no hay {res_aud.upper()} en la estantería.")
            
            seguir = input("\n¿Recibir otro pedido? (s/n): ").lower()
            if seguir != 's': 
                break

        print("Cerrando el local... Volviendo al menú principal.")

if __name__ == "__main__":
    SistemaCentral().menu_principal()
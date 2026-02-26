import cv2
import os
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt # <--- Nueva importación

# ==========================================
# 1. PROCESAMIENTO (RECORTE Y ESTANDARIZACIÓN)
# ==========================================
os.system('cls' if os.name == 'nt' else 'clear')
print("--- PROCESANDO: ELIMINANDO TALLOS Y RUIDO ---")

carpeta = "Imagenes"
clases = ["Banana", "Manzana", "Pera", "Naranja"]
datos = []

# Kernel grande (15x15) para desintegrar el tallo de la pera
kernel_limpieza = np.ones((15, 15), np.uint8)

for clase in clases:
    ruta = os.path.join(carpeta, clase)
    if not os.path.exists(ruta): continue
    archivos = [f for f in os.listdir(ruta) if f.endswith(('jpg', 'jpeg', 'png'))]
    print(f" Procesando {clase}...")

    for archivo in archivos:
        img_raw = cv2.imread(os.path.join(ruta, archivo))
        if img_raw is None: continue
        img = cv2.resize(img_raw, (600, 600))
        

        # Usamos LAB para el color y B-Channel para el recorte
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
        cv2.imshow("gris",lab)
        cv2.waitKey(0)
        b_chan = lab[:, :, 2]
        
        # Máscara dinámica sobre el azul
        _, umbral = cv2.threshold(b_chan, 145, 255, cv2.THRESH_BINARY)
        
        # --- ELIMINACIÓN DE TALLO (OPENING AGRESIVO) ---
        umbral = cv2.morphologyEx(umbral, cv2.MORPH_OPEN, kernel_limpieza)
        cv2.imshow("umbral",umbral)
        cv2.waitKey(0)
        
        
        # Filtro de objeto más grande (Limpia reflejos)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(umbral)
        if num_labels > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            umbral = np.zeros_like(umbral)
            umbral[labels == largest] = 255

        contornos, _ = cv2.findContours(umbral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contornos: continue
        c = max(contornos, key=cv2.contourArea)
        
        # --- CARACTERÍSTICAS ---
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        circularidad = (4 * np.pi * area) / (perim**2) if perim > 0 else 0
        
        x, y, w, h = cv2.boundingRect(c)
        aspecto = max(w, h) / min(w, h)

        # Usamos los canales Rojo (R) y Verde (G) para entrenar
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mean_rgb = cv2.mean(rgb, mask=umbral)
        
        datos.append([clase, circularidad, aspecto, mean_rgb[0], mean_rgb[1]])

cv2.destroyAllWindows()

# ==========================================
# 2. ENTRENAMIENTO (PESOS CALIBRADOS)
# ==========================================
df = pd.DataFrame(datos, columns=["Clase", "Circ", "Asp", "R", "G"])
X = df[["Circ", "Asp", "R", "G"]].values
Y_reales = df["Clase"].values

# Normalización
X_mu = np.mean(X, axis=0)
X_sigma = np.std(X, axis=0) + 1e-8
X_norm = (X - X_mu) / X_sigma

# --- PONDERACIÓN DE ÉXITO ---
X_norm[:, 0] *= 5.0  # Circularidad
X_norm[:, 1] *= 5.0  # Aspecto
X_norm[:, 2] *= 3.0  # Rojo
X_norm[:, 3] *= 6.0  # Verde

# K-Means
np.random.seed(42)
k = 4
centroides = X_norm[np.random.choice(len(X_norm), k, replace=False)]

for _ in range(100):
    distancias = np.linalg.norm(X_norm[:, None] - centroides, axis=2)
    etiquetas = np.argmin(distancias, axis=1)
    nuevos_centroides = np.array([X_norm[etiquetas == i].mean(axis=0) if np.sum(etiquetas == i) > 0 else centroides[i] for i in range(k)])
    if np.allclose(centroides, nuevos_centroides): break
    centroides = nuevos_centroides

# ==========================================
# 3. RESULTADOS Y GRÁFICO
# ==========================================
print("\n--- RESULTADOS FINALES ---")
df_res = pd.DataFrame({'Real': Y_reales, 'Grupo': etiquetas})
for i in range(k):
    grupo = df_res[df_res['Grupo'] == i]
    if not grupo.empty:
        print(f"\n GRUPO {i} (Total: {len(grupo)})")
        print(grupo['Real'].value_counts().to_string())

# --- GENERACIÓN DEL GRÁFICO ---
plt.figure(figsize=(10, 7))

# Graficamos Circularidad (col 0) vs Verde (col 3)
# El color de los puntos (c) está determinado por las etiquetas de la IA
scatter = plt.scatter(X_norm[:, 0], X_norm[:, 3], c=etiquetas, cmap='viridis', s=100, alpha=0.8, edgecolors='k')

# Graficamos los centroides finales
plt.scatter(centroides[:, 0], centroides[:, 3], c='red', marker='X', s=250, label='Centroides')

plt.title("Mapa de Clusters: Circularidad vs Canal Verde", fontsize=14)
plt.xlabel("Forma (Circularidad Pesada)", fontsize=12)
plt.ylabel("Color (Verde Pesado)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

print("\n Generando gráfico de K-Means...")
plt.show()

input("\nPresiona Enter para finalizar...")
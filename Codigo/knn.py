import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import librosa.display
from sklearn.decomposition import PCA

class KNN:
    def __init__(self, k=3):
        self.k = k
        self.mu = None
        self.sigma = None
        
        # Datos en memoria para KNN Euclidiano (El modelo manual)
        self.X_entrenamiento = []
        self.y_entrenamiento = []
        
        # Datos en memoria para DTW
        self.entrenamiento_dtw_x = []
        self.entrenamiento_dtw_y = []

    # ==========================================
    # LÓGICA DE ENTRENAMIENTO Y CLASIFICACIÓN
    # ==========================================

    def entrenar_euclidiano(self, X, y):
        """Memoriza los 12 puntos del CSV normalizados para comparar después."""
        # Calculamos media y desviación estándar para normalizar
        self.mu = np.mean(X, axis=0)
        self.sigma = np.std(X, axis=0) + 1e-8
        
        # Guardamos los datos normalizados en la memoria de la clase
        self.X_entrenamiento = (X - self.mu) / self.sigma
        # Convertimos 'y' a un array de numpy por si acaso viene como lista o pandas series
        self.y_entrenamiento = np.array(y) 
        
        print(" KNN Euclidiano (Manual) entrenado y datos memorizados.")

    def clasificar_euclidiano(self, vector_12_puntos):
        """Calcula distancias a mano, busca los K vecinos y vota."""
        # 1. Normalizar el dato nuevo con la misma escala del entrenamiento
        vector_norm = (vector_12_puntos - self.mu) / self.sigma
        vector_norm = vector_norm.flatten() # Aseguramos que sea 1D

        # 2. Calcular distancias contra todos los datos memorizados
        distancias = []
        for i in range(len(self.X_entrenamiento)):
            # Distancia Euclidiana matemática clásica
            dist = np.linalg.norm(self.X_entrenamiento[i] - vector_norm)
            distancias.append((dist, self.y_entrenamiento[i]))
        
        # 3. Ordenar por distancia (el más cercano primero)
        distancias.sort(key=lambda x: x[0])
        
        # 4. Votación de los K vecinos más cercanos
        votos = {}
        for i in range(self.k):
            distancia = distancias[i][0]
            etiqueta = distancias[i][1]
    
            # El peso hace que la cercanía valga más que la cantidad
            peso = 1.0 / (distancia + 1e-8) 
            votos[etiqueta] = votos.get(etiqueta, 0) + peso
            
        return max(votos, key=votos.get)
        #for i in range(limite):
         #   etiqueta = distancias[i][1]
          #  votos[etiqueta] = votos.get(etiqueta, 0) + 1
            
        # Devolvemos la etiqueta con más votos
        

    def entrenar_dtw(self, lista_secuencias, lista_etiquetas):
        """Guarda las secuencias MFCC en RAM para el motor DTW."""
        self.entrenamiento_dtw_x = lista_secuencias
        self.entrenamiento_dtw_y = lista_etiquetas
        print(f" Motor DTW listo con {len(lista_etiquetas)} muestras.")

    def clasificar_dtw(self, secuencia_nueva):
        """Clasifica usando la 'banda elástica' de DTW."""
        distancias = []
        for x_entreno, etiqueta in zip(self.entrenamiento_dtw_x, self.entrenamiento_dtw_y):
            D, _ = librosa.sequence.dtw(secuencia_nueva, x_entreno, metric='euclidean')
            distancia_final = D[-1, -1]
            distancias.append((distancia_final, etiqueta))
        
        distancias.sort(key=lambda x: x[0])
        votos = {}
        
        limite = min(self.k, len(distancias))
        for i in range(limite):
            etiqueta = distancias[i][1]
            votos[etiqueta] = votos.get(etiqueta, 0) + 1
        return max(votos, key=votos.get)

    # ==========================================
    # FUNCIONES DE GRAFICACIÓN (VISUALIZACIÓN)
    # ==========================================

    def graficar_fronteras_knn(self, X, y):
        """Muestra cómo tu KNN manual divide las frutas (usando PCA a 2D)."""
        X_norm = (X - self.mu) / self.sigma
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_norm)
        
        # Crear malla de puntos para el fondo
        h = .02
        x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
        y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        malla_puntos = np.c_[xx.ravel(), yy.ravel()]
        
        # Clasificar cada punto de la malla usando nuestro propio razonamiento KNN
        Z = []
        y_array = np.array(y)
        # Creamos un mapeo de etiquetas a números para el gráfico
        etiquetas_unicas = sorted(list(set(y)))
        mapa_colores = {nombre: i for i, nombre in enumerate(etiquetas_unicas)}

        for punto in malla_puntos:
            distancias = np.linalg.norm(X_pca - punto, axis=1)
            indices_k = np.argsort(distancias)[:self.k]
            
            votos = {}
            for idx in indices_k:
                dist = distancias[idx]
                etiqueta = y_array[idx]
                # PESO DINÁMICO: El vecino más cercano manda más
                peso = 1.0 / (dist + 1e-8)
                votos[etiqueta] = votos.get(etiqueta, 0.0) + peso
            
            prediccion = max(votos, key=votos.get)
            Z.append(mapa_colores[prediccion]) # Guardamos el número de la clase
            
            # Dibujar
        Z = np.array(Z).reshape(xx.shape)
        plt.figure(figsize=(10, 6))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap='Paired') # Fondo de colores
        for fruta in etiquetas_unicas:
            indices = y_array == fruta
            plt.scatter(X_pca[indices, 0], X_pca[indices, 1], label=fruta, edgecolors='k')

        plt.title(f"Fronteras KNN con Pesos por Distancia (K={self.k})")
        plt.legend()
        plt.show()
        """
        #for punto in malla_puntos:
            # Distancias vectorizadas para hacerlo un poco más rápido
            #distancias = np.linalg.norm(X_pca - punto, axis=1)
            # np.argsort devuelve los índices de los elementos ordenados de menor a mayor
            #indices_k = np.argsort(distancias)[:self.k]
            #etiquetas_k = y_array[indices_k]
            
            # Contar votos
            #votos = {}
            #for etiqueta in etiquetas_k:
             #   votos[etiqueta] = votos.get(etiqueta, 0) + 1
            #Z.append(max(votos, key=votos.get))
            
        #Z = np.array(Z)
        
        # Convertir etiquetas de texto a números para el gráfico
        ##frutas_dict = {f: i for i, f in enumerate(np.unique(y))}
        #Z_num = np.array([frutas_dict[z] for z in Z]).reshape(xx.shape)
        
        #plt.figure(figsize=(10, 6))
        #plt.contourf(xx, yy, Z_num, alpha=0.3, cmap='Paired')
        #for fruta in frutas_dict:
        # indices = np.where(y_array == fruta)
            plt.scatter(X_pca[indices, 0], X_pca[indices, 1], label=fruta, edgecolors='k')
        
        plt.title(f"Fronteras de Decisión KNN Manual (K={self.k})")
        plt.legend()
        plt.show()"""

    """def graficar_alineacion_dtw(self, seq1, seq2, nombre1="Nuevo", nombre2="Base"):
        #Muestra la matriz de costos DTW y el camino óptimo entre dos secuencias MFCC.
        D, wp = librosa.sequence.dtw(seq1, seq2, metric='euclidean')
        
        plt.figure(figsize=(8, 8))
        plt.subplot(2, 1, 1)
        librosa.display.specshow(D, x_axis='frames', y_axis='frames', cmap='viridis')
        plt.plot(wp[:, 1], wp[:, 0], label='Camino óptimo', color='red', linewidth=3)
        plt.title(f"Matriz de Costos DTW y Alineación: {nombre1} vs {nombre2}")
        plt.legend()
        plt.show()"""

    def graficar_perfil_segmentado(self, vector_12):
        """Muestra las 12 características extraídas en un gráfico de barras."""
        nombres = [f"f{i+1}" for i in range(12)]
        plt.figure(figsize=(12, 4))
        plt.bar(nombres, vector_12, color='skyblue', edgecolor='navy')
        plt.title("Perfil del ADN de Audio (12 Características)")
        plt.ylabel("Valor escalado")
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.show()
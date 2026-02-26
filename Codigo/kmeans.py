import numpy as np
import pandas as pd

class Normalizador:
    def __init__(self):
        self.media = None
        self.desvio = None

    def fit(self, datos):
        datos_log = np.log1p(np.abs(datos))
        self.media = np.mean(datos_log, axis=0)
        self.desvio = np.std(datos_log, axis=0) + 1e-15 

    def transform(self, datos):
        datos_log = np.log1p(np.abs(datos))
        return (datos_log - self.media) / self.desvio

class K_Means:
    def __init__(self, k=4, max_iter=100):
        self.k = k
        self.max_iter = max_iter
        self.centroides = None
        self.etiquetas_map = {} 

    def fit(self, X):
        #Inicialización aleatoria k vectores filas a partir de los datos
        indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroides = X[indices].copy()
        
        for _ in range(self.max_iter):
            # Distancia euclidiana entre cada punto y los centroides
            distancias = np.linalg.norm(X[:, np.newaxis] - self.centroides, axis=2)
            etiquetas = np.argmin(distancias, axis=1)
            
            nuevos_centroides = np.array([
                X[etiquetas == i].mean(axis=0) if len(X[etiquetas == i]) > 0 
                else self.centroides[i] for i in range(self.k)
            ])
            
            if np.allclose(self.centroides, nuevos_centroides, atol=1e-4):
                break
            self.centroides = nuevos_centroides
        return etiquetas

    def predict(self, punto_pesado): #Esto hace que el punto nuevo se compare con el centroide más pesado, no con el original
        distancias = np.linalg.norm(punto_pesado - self.centroides, axis=1)
        idx = np.argmin(distancias)
        return idx, self.etiquetas_map.get(idx, "Desconocido")

    def etiquetar_clusters(self, datos_X_pesados, etiquetas_reales_Y, etiquetas_finales):
        df_temp = pd.DataFrame({'Real': etiquetas_reales_Y, 'Grupo': etiquetas_finales})
        for i in range(self.k):
            filas = df_temp[df_temp['Grupo'] == i]
            if not filas.empty:
                self.etiquetas_map[i] = filas['Real'].mode()[0]
                
    def graficar_kmeans(self, datos_X, etiquetas_reales_Y, etiquetas_finales):
        import matplotlib.pyplot as plt
        
        # 1. CÁLCULO DE PUREZA DETALLADA
        df_temp = pd.DataFrame({'Real': etiquetas_reales_Y, 'Grupo': etiquetas_finales})
        aciertos_totales = 0
        
        print("\n" + "="*60)
        print("REPORTE DETALLADO DE CLUSTERS ")
        print("="*60)
        
        for i in range(self.k):
            filas = df_temp[df_temp['Grupo'] == i]
            if not filas.empty:
                conteo = filas['Real'].value_counts()
                ganador = conteo.idxmax()
                aciertos_cluster = conteo.max()
                pureza_cluster = (aciertos_cluster / len(filas)) * 100
                aciertos_totales += aciertos_cluster
                desglose = " - ".join([f"{v} {k}s" for k, v in conteo.items()])
                
                print(f"Cluster {i} -> Predomina: {ganador.upper()}")
                print(f"      Pureza: {pureza_cluster:.2f}% | Total: {len(filas)}")
                print(f"      Composición: ({desglose})")
                print("-" * 30)

        pureza_total = (aciertos_totales / len(datos_X)) * 100
        print(f"\nPUREZA DEL SISTEMA: {pureza_total:.2f}%")
        print("="*60)

        # 2. VISUALIZACIÓN GRÁFICA
        
        plt.figure(figsize=(10, 6))
        
        # CORRECCIÓN: datos_X ya tiene los pesos, usamos las columnas directo
        x_vis = datos_X[:, 1] # H1 ya pesado
        y_vis = datos_X[:, 3] # H3 ya pesado
        centros_x = self.centroides[:, 1]
        centros_y = self.centroides[:, 3]

        scatter = plt.scatter(x_vis, y_vis, c=etiquetas_finales, cmap='viridis', alpha=0.6, edgecolors='k')
        plt.scatter(centros_x, centros_y, c='red', marker='X', s=250, label='Centroides (Pesados)')
        
        plt.title(f"Composición de Clusters ")
        plt.xlabel("H1 Elongación (Eje Pesado)")
        plt.ylabel("H3 Asimetría (Eje Pesado)")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()
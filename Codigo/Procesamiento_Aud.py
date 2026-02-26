import librosa
import numpy as np
from scipy.signal import butter, lfilter
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

class EscucharAudio:
    def __init__(self):
        self.frecuencia_muestreo = 22050
        self.umbral_silencio = 20

    def _aplicar_filtro_pasabanda(self, datos):
        """Limpia el audio de ruidos de baja y alta frecuencia."""
        nyquist = 0.5 * self.frecuencia_muestreo
        bajo, alto = 250 / nyquist, 5000 / nyquist
        b, a = butter(1, [bajo, alto], btype='band')
        return lfilter(b, a, datos)

    def obtener_datos_seg(self, audio_crudo):
        # 1. PRE-PROCESAMIENTO 
        y_l, _ = librosa.effects.trim(audio_crudo, top_db=self.umbral_silencio)
        y_norm = librosa.util.normalize(y_l)
        y_p = self._aplicar_filtro_pasabanda(y_norm)
        
        # IMPORTANTE: Definir el sr localmente o usar self.frecuencia_muestreo
        sr = self.frecuencia_muestreo 
        
        largo_seg = len(y_p) // 10
        segs = [y_p[i*largo_seg : (i+1)*largo_seg] for i in range(10)]
        
        # Tu función ganadora de calc_mfcc
        def calc_mfcc(s, r):
            n = 2**int(np.log2(len(s))) if len(s) > 0 else 512
            m = librosa.feature.mfcc(y=s, sr=r, n_mfcc=4, n_fft=n, hop_length=n//4)
            v = m[3].mean()
            return v * 80 * np.log(abs(v) + 1e-9)

        # Los 12 puntos EXACTOS de tu código ganador
        adn = [
            np.mean(librosa.feature.zero_crossing_rate(y=segs[0])) , #*1000000
            calc_mfcc(segs[0], sr),
            np.mean(librosa.feature.zero_crossing_rate(y=segs[6])) ,#*1000000
            np.mean(librosa.feature.zero_crossing_rate(y=segs[5]))  , #*1000000
            calc_mfcc(segs[1], sr),
            calc_mfcc(segs[5], sr),
            librosa.feature.spectral_centroid(y=segs[2], sr=sr).mean() ,#*10
            librosa.feature.spectral_centroid(y=segs[0], sr=sr).mean() ,#*10
            librosa.feature.spectral_centroid(y=segs[6], sr=sr).mean() ,#*10
            librosa.feature.spectral_bandwidth(y=segs[3], sr=sr).mean(),
            librosa.feature.spectral_bandwidth(y=segs[4], sr=sr).mean(),
            (len(y_p) / sr) * 100000
        ]
        return True, adn

    def obtener_datos_dtw(self, audio_crudo):
        # 1. PRE-PROCESAMIENTO: Recorte de silencio y Filtro
        y_l, _ = librosa.effects.trim(audio_crudo, top_db=self.umbral_silencio)
        if len(y_l) < 1000:
            return False, None
        y_norm = librosa.util.normalize(y_l)
            
        y_p = self._aplicar_filtro_pasabanda(y_norm)
        
        # 2. EXTRACCIÓN DE SECUENCIA (La "película" de 13 MFCCs)
        # No segmentamos aquí, el DTW necesita el tiempo continuo
        secuencia = librosa.feature.mfcc(y=y_p, sr=self.frecuencia_muestreo, n_mfcc=13)
        
        return True, secuencia
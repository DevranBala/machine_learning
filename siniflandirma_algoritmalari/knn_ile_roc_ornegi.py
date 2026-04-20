

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Örnek veri oluşturma (Rastgele değerler)
X = np.random.rand(200, 2)  # 200 örnek ve 2 özellik
y = np.random.randint(0, 2, 200)  # 0 ve 1 sınıfları

# Veriyi eğitim ve test setlerine ayırma
X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# K-NN modelini oluşturma ve eğitme
k_nn = KNeighborsClassifier(n_neighbors=5)  # 5 komşulu K-NN modeli
k_nn.fit(X_egitim, y_egitim)

# Olasılık tahminlerini alma
y_olasilik = k_nn.predict_proba(X_test)[:, 1]

# ROC eğrisini oluşturma
yanlis_pozitif_orani, dogru_pozitif_orani, _ = roc_curve(y_test, y_olasilik)
roc_alani = auc(yanlis_pozitif_orani, dogru_pozitif_orani)

# ROC eğrisini çizme
plt.figure()
plt.plot(yanlis_pozitif_orani, dogru_pozitif_orani, color='blue', lw=2, label=f'ROC Eğrisi (Alan = {roc_alani:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Rastgele tahmin çizgisi
plt.xlabel('Yanlış Pozitif Oranı')
plt.ylabel('Doğru Pozitif Oranı')
plt.title('K-NN Modeli İçin ROC Eğrisi')
plt.legend(loc='lower right')
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Örnek veri oluşturma (Rastgele sayılar kullanıyoruz)
X = np.random.rand(100, 2)  # 100 satır ve 2 özellik
y = np.random.randint(0, 2, 100)  # 0 ve 1 olmak üzere rastgele sınıflar

# Veriyi eğitim ve test setlerine ayırma
X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Lojistik regresyon modeli oluşturma ve eğitme
model = LogisticRegression()
model.fit(X_egitim, y_egitim)

# Tahmin olasılıklarını alma (1 sınıfına ait olasılık)
y_olasilik = model.predict_proba(X_test)[:, 1]

# ROC eğrisi hesaplama
yanlis_pozitif_orani, dogru_pozitif_orani, _ = roc_curve(y_test, y_olasilik)
roc_alani = auc(yanlis_pozitif_orani, dogru_pozitif_orani)

# ROC eğrisini çizme
plt.figure()
plt.plot(yanlis_pozitif_orani, dogru_pozitif_orani, color='blue', lw=2, label=f'ROC eğrisi (Alan = {roc_alani:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Rastgele tahmin çizgisi
plt.xlabel('Yanlış Pozitif Oranı')
plt.ylabel('Doğru Pozitif Oranı')
plt.title('ROC Eğrisi')
plt.legend(loc='lower right')
plt.show()
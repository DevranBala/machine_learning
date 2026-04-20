#Bu bölümde artık sınıflandırma algoritmalarına geçmiş bulunmaktayız.
#Regresyon modellerini anlatırken kullandığımız veri ön işleme şablonunu kullanacağız burada.

# Sınıflandırma (Classification)

#Gözetimli öğrenme (supervised learning): Model, eğitim aşamasında etiketli (label’lı) veri kullanır.
#Amaç: Yeni gelen verinin hangi sınıfa ait olduğunu tahmin etmek.
#Örnek: E-postanın spam mı değil mi olduğu, hastanın hasta mı sağlıklı mı olduğu.
#Veri setinde her örnek önceden bir sınıfa ait olarak işaretlenmiştir.
#Sonuç: Veriler önceden belirlenmiş sınıflardan birine atanır.



import numpy as np # Matematiksel veriler için kullanılır.
import pandas as pd #Veriler üzerinde işlem yapmak için kullanılır.

veriler = pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\veriler.csv.txt")

print(veriler)

x=veriler.iloc[:,1:4].values #Bağımsız Değişkenler
y=veriler.iloc[:,4:].values #Bağımlı Değişkenler


#Veri Kümelerinin Eğitim ve Test Olarak Bölünmesi(Bu sayede gerçeğe yakın tahminler oluşturup veriler üzerinde kullanabiliyoruz.)

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.33 ,random_state=0)


################################################

#Verilerin  Ölçeklendirme

from sklearn.preprocessing import StandardScaler

sc=StandardScaler() #(Verileri standart normal dağılıma (ortalama 0, standart sapma 1) ölçeklendirmek için kullanılır.)

X_train=sc.fit_transform(x_train)
X_test=sc.fit_transform(x_test)



###############################################


#Lojistik Regresyon(Sınıflandırma Modelleri)

from sklearn.linear_model import LogisticRegression

logr=LogisticRegression(random_state=0)
logr.fit(X_train,y_train)

y_pred =logr.predict(X_test)
print(y_pred)

#Lojistik regresyon, makine öğrenmesinde kullanılan sınıflandırma algoritmalarından biridir. 
#Temel amacı, bağımlı değişkenin iki veya daha fazla kategoriye ayrılmasını sağlamaktır.

###############################################


#Confusion Matrix(Karmaşıklık Matrisi)

#Karmaşıklık matrisi (confusion matrix), sınıflandırma algoritmalarının performansını değerlendirmek için kullanılan bir araçtır.
#Modelin yaptığı tahminlerle gerçekte olması gereken değerler arasındaki ilişkiyi gösterir.
#Örneğin 
#- TP (True Positive): Gerçek pozitif değerlerin doğru şekilde tahmin edilmesi.
#- FP (False Positive): Gerçek negatifken yanlışlıkla pozitif olarak tahmin edilmesi.
#- FN (False Negative): Gerçek pozitifken yanlışlıkla negatif olarak tahmin edilmesi.
#- TN (True Negative): Gerçek negatif değerlerin doğru şekilde tahmin edilmesi.

from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,y_pred)
print(cm)

# Karmaşıklık Matrisi Açıklaması:
# Bu matris, modelin tahminleri ile gerçek değerler arasındaki karşılaştırmayı gösterir.
# [ [0 1]
#   [6 1] ]
# Matrisin anlamı:
# - İlk satır:
#   [0 1] -> Tahmin E (Pozitif) sınıfını temsil eder.
#   0: Gerçek E olan ve doğru tahmin edilen kişi sayısı (TP).
#   1: Gerçek K olan ancak yanlışlıkla E olarak tahmin edilen kişi sayısı (FP).
# - İkinci satır:
#   [6 1] -> Tahmin K (Negatif) sınıfını temsil eder.
#   6: Gerçek E olan ancak yanlışlıkla K olarak tahmin edilen kişi sayısı (FN).
#   1: Gerçek K olan ve doğru tahmin edilen kişi sayısı (TN).
# Matrisin genel analizi:
# - Model 1 doğru pozitif tahmin, 6 yanlış negatif tahmin yapmıştır.
# - Modelin performansı düşük olduğundan, doğruluk oranını artırmak için veri ve model ayarlarının gözden geçirilmesi önerilir.








































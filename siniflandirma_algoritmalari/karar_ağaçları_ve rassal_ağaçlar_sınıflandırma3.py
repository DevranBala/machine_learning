#Bu bölümde artık sınıflandırma algoritmalarına geçmiş bulunmaktayız.
#Regresyon modellerini anlatırken kullandığımız veri ön işleme şablonunu kullanacağız burada.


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

#Lojistik regresyon, sınıflandırma problemleri için kullanılan bir makine öğrenimi algoritmasıdır.
#Özellikle bir olayın olasılığını tahmin ederek bir sınıfa (örneğin, evet/hayır, hasta/sağlıklı) atama yapar.
#Çıktılar, 0 ile 1 arasında bir olasılık değeridir. Kullanım alanları: spam tespiti, müşteri tahminleri, hastalık riski analizi gibi uygulamalardır.

from sklearn.linear_model import LogisticRegression

logr=LogisticRegression(random_state=0) #Rastgelelik kontrolü için random state kullanırız.Model her çalıştığında aynı sonucu üretir bu sayede.
logr.fit(X_train,y_train) #Model ,eğitim verileri olan X_train ve y_train  üzerinde eğitiliyor.

y_pred =logr.predict(X_test) #Eğitilen model X_test (test veri seti) üzerinde tahmin ediliyor.

print(y_pred)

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

##################################################################################################################################

#Karar Ağaçları(Decision Tree) ile Sınıflandırma Problemleri

from sklearn.tree import DecisionTreeClassifier

dtc=DecisionTreeClassifier(criterion='entropy') #(criterion='entropy)'→ Bölme işlemlerinde bilgi kazancı (entropy) kullanılıyor.


dtc.fit(X_train,y_train)
y_pred=dtc.predict(X_test)

cm=confusion_matrix(y_test,y_pred)
print("DTC")
print(cm)
#✔ Karar Ağacı, veriyi dallara ayırarak sınıflandırma yapar.
#✔ Entropy, veri bölme işlemi için kullanılır.
#✔ Model eğitildikten sonra, test verileri üzerinde tahmin yapılır.
#✔ Karmaşıklık matrisi ile modelin doğruluk oranı ölçülür.

##############################################################################

#Rassal Ağaçlar(Random Forest) ile Sınıflandırma Problemleri

#Veriyi değişik parçalara bölüp bu parçalar üzerinde farklı frarklı decision tree ' ler oluşturuyor.
#Daha sonra bu decision treelerin ortak kararıyla çoğunluğun oyuyla sınıflandırma işlemini yapıyor.

from sklearn.ensemble import RandomForestClassifier

rfc=RandomForestClassifier(n_estimators=10,criterion='entropy')
# Model de 10 adet karar ağacı kullanılacak 
# Ağaçların dallanma kriteri olarak entropi kullanılıyor.
# Entropi, verinin heterojenlik derecesine göre dallanmalar yapmaya yardımcı olur.

rfc.fit(X_train,y_train)
y_pred=rfc.predict(X_test)

cm=confusion_matrix(y_test,y_pred)
print("RFC")
print(cm)

#Bu kod, RandomForestClassifier ile bir sınıflandırma modeli oluşturuyor. Model, 10 karar ağacından oluşuyor ve dallanma kriteri olarak entropi kullanılıyor.
#Adımlar;
    
#Model oluşturuluyor.

# Eğitim verisi (X_train, y_train) ile model eğitiliyor.
# Test verisi (X_test) ile tahminler yapılıyor.
# Tahmin sonuçları, gerçek değerlerle karşılaştırılarak karmaşıklık matrisi hesaplanıyor.
# Matris ekrana yazdırılıyor.
#Amaç modelindoğruluğunuve hata oranlarını değerlendirmek.












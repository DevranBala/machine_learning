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
#K_NN (En Yakın Komşu)Algoritması

#K-NN bir sınıflandırma algoritmasıdır.Yeni bir veri noktasının hangi sınıfa ait olduğunu anlamak için  verinin komşularına bakar.

from sklearn.neighbors import KNeighborsClassifier

knn=KNeighborsClassifier(n_neighbors=5,metric='minkowski')


# n_neighbors=5 : Algoritma ,her veri noktası için en yakın 5 komşuya bakarak tahmin yapar.
# Eğer komşular arasında bir sınıf üstünlük kurarsa (örneğin 3'e karşı 2 oy) bu sınıf tahmin olarak seçilir.
# Mesafe ölçümü yöntemi olarak da Minkowski metriği kullandık.
# Başka ölçüm yöntemlerinide kullanabiliriz,hepsi aynı sonucu verecektir(eğer veri yapısı gereği çok karmaşık değilse :) .(Manhattan,Öklid,Chebyshev vs.)
knn.fit(X_train, y_train) 

#K-NN modeli,eğitim verileri (X_train,y_train) üzerinde eğitiliyor.
#Ancak dikkat:K-NN algoritamsı ,veriyi ezberler.Yani bir formül öğrenmez.
#Tahmin yaparken komşulara bakarak karar verir.

y_pred=knn.predict(X_test)
#K-NN modeli, test verileri (X_test) için tahminler yapar.
#1.olarak her test verisi için en yakın 5 komşu bulunur
#2.olarak bu komşuların sınıfları incelenir ve hangi sınıf çoğunlukta ise tahmin olarak seçilir.

cm=confusion_matrix(y_test,y_pred)
print(cm)

###############################################

#Support Vector Classsification(Destek Vektör Sınıflandırılması) 
#SVC (Support Vector Classification), Destek Vektör Makineleri (SVM) algoritmasının sınıflandırma problemleri için kullanılan versiyonudur.
#Verileri iki veya daha fazla sınıfa ayırmak için optimal bir ayrım hiper düzlemi oluşturur.
#Yani, verileri mümkün olduğunca net bir şekilde ayıran bir çizgi veya düzlem bulmaya çalışır.

from sklearn.svm  import SVC

svc=SVC(kernel='rbf') # Rbf çekirdekli  destek vektör makineleri burada kullanılıyor.(rbf,sigmoid,poly,linear,precomputed da kullanılabilir.)
svc.fit(X_train,y_train) # Eğitim verileri üzerinde bağlantı kur.
y_pred=svc.predict(X_test) #Eğittimiz verileri predict ile tahminde bulunur.

cm=confusion_matrix(y_test,y_pred) #Sonuç confusion matrix ile sonuçlandırıldı.

print("SVC")
print(cm)


#Kernel Trick(Çekirdek Hilesi)

#Çekirdek hilesi (Kernel Trick), Destek Vektör Makineleri (SVM) gibi algoritmalarda kullanılan akıllı bir teknik olup, verileri daha yüksek boyutlu bir uzaya taşıyarak lineer olmayan problemlerin lineer bir şekilde çözülebilmesini sağlar.
# Yaygın olarak kullanılan çekirdek fonksiyonları;
#- Lineer Çekirdek – Veriler zaten lineer olarak ayrılabiliyorsa kullanılır.
#- RBF (Radial Basis Function) Çekirdeği – Verileri dairesel/gradyan şekilde ayırmaya yardımcı olur.
#- Polynomial Çekirdek – Daha karmaşık ayrımlar için kullanılır.
#- Sigmoid Çekirdek – Sinir ağlarına benzer etki gösterebilir.
# Bu sayede yukarıdaki svc=SVC(kernel='rbf') ''da rbf yerine poly kullandığımızda karmaşıklık matrisndeki değişimi görebiliyoruz.

####################################################################

#Naive Bayes(Koşullu Olasılık)
#Bir sınıflandırma algoritmasıdır.
#Dengesiz veri kümelerinde çalışabilme özelliğini sağlar.

#Gaussian Naive Bayes=Sürekli veriler üzeirnde çalışır.(Sayısal özelliklere sahip verilerde genellikle kullanılır.)
#Multinomial Naive Bayes= Kelime sıklığı gibi ayrık(discrete) veriler ile çalılırç
#Bernoulli Naive Bayes=İkili (binary) veriler ile çalışır.Multinomial ' a benzer ama iki veri kullanılır!!

from sklearn.naive_bayes import GaussianNB

gnb=GaussianNB()
gnb.fit(X_train,y_train)

y_pred=gnb.predict(X_test)

cm=confusion_matrix(y_test,y_pred) 

print("GNB")
print(cm)

#######################################################





















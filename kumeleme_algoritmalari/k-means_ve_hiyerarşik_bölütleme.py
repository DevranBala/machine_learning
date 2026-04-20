#Artık yeni bir konuya geçtik.Bölütleme(Kümeleme)
#Makine öğrenmesinde kümeleme (clustering), etiketlenmemiş verileri benzer özelliklerine göre gruplara ayırma işlemidir. 
#Yani elimizde önceden hangi veri hangi sınıfa ait diye bilgi yoktur, ama algoritma veriler arasındaki benzerliklere bakarak onları kümelere ayırır.
#Regresyon ve Sınıflandırma algoritmalarına göre çok daha iyi çıkarımlar elde edebiliriz.
#Kümeleme nedir, detaylar:

#Amaç: Veriler arasında gizli yapıyı keşfetmek, benzer olanları aynı gruba (küme) koymak.
#Gözetimsiz(Denetimsiz) Öğrenme: Çünkü verinin hangi sınıfa ait olduğu önceden bilinmez, algoritma bu yapıyı kendisi çıkarır.
#Kullanım alanları: Müşteri segmentasyonu, görüntü işleme, anomali tespiti, pazarlama analizleri vb.

#Müşteri Segmentasyonu(K-Means algoritması kullanılır genellikle.)
#-Collaboration Filtering(Müşteri Memnuniyeti)
#-Özel Kampanyalar
#-Tehdit ve Sahtekarlık Yakalama(Fraud Detection)
#-Eksik Verilerin Tamamlanması vb.

#Pazarlık Segmentasyonu
#-Davranışsal Segmentasyon
#-Demografik Segmenetasyon
#-Psikolojik Segmentasyon
#-Coğrafi Segmentasyon

###############################################################

#K-MEANS(K-ORTALAMA)
#K-Means, verileri benzer özelliklerine göre gruplara (kümelere) ayıran, en yaygın kullanılan kümeleme (clustering) algoritmalarından biridir.

#📌 Temel Amacı:
#Verileri “K” adet benzerlik grubuna (küme) ayırmak.

#Kaç parametre olacağı kullanıcıdan parametre olarak seçilir.
#Rastgele olarak K merkez noktası seçilir..
#Her veri örneği en yakın merkez noktasına göre ilgili kümeye atanır.
#Her küme için yeni merkez noktaları hesaplanarak merkez noktaları kaydırılır.

###################################################################


#📌 K-Means ile İlgili Bilmen Gereken Bazı Şeyler

#❗ K değeri (kaç küme olacağını) sen belirlemelisin. Bunu bulmak için:
#Elbow Method (dirsek yöntemi)
#Silhouette Score gibi yöntemler kullanılır.
#K-Means karmaşık şekilli kümeleri ayırt edemez(örneğin iç içe geçmiş kümeler)
#⚡ Çok hızlı ve verimli çalışır, büyük veri setlerinde bile kullanılabilir.

###############################################################

#K-Means Başlangıç Noktası Tuzağı

#🔥 K-Means Başlangıç Noktası Tuzağı Nedir?
#K-Means algoritması çalışırken:
#Başlangıçta rastgele k tane merkez (centroid) seçer.
#Sonra bu merkezlere göre kümeler oluşturur.
#Merkezleri günceller ve tekrar kümelemeyi yapar...
#Bu işlem merkezler sabit kalana kadar sürer.

#🧨 Problem:
#Eğer bu başlangıç merkezleri kötü seçilirse, algoritma:
#Yanlış kümeler bulabilir.
#Yerel minimumda sıkışıp kalabilir.
#Farklı çalıştırmalarda farklı sonuçlar verebilir.

#✅ Çözüm: K-Means++

#K-Means++: Başlangıç merkezlerini akıllıca seçer.
#Rastgele değil; daha dağıtılmış ve mantıklı noktalar seçer.
#Böylece daha istikrarlı, daha doğru kümeler elde edilir.


#BAŞLIYORUZ🔥🔥🔥🔥🔥🔥
# Gerekli kütüphaneleri içe aktarıyoruz
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CSV dosyasından veriyi okuyoruz
veriler = pd.read_csv(r"C:\Users\DEVRAN\Desktop\Yeni Klasör\müsteriler.csv.txt")

# Sadece işimize yarayan sütunları alıyoruz (3. sütundan itibaren)
X = veriler.iloc[:, 3:].values

# KMeans modelini oluşturuyoruz (3 küme, k-means++ ile başlatılıyor)
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, init='k-means++')
kmeans.fit(X)

#n_clusters=3: Verileri 3 kümeye ayır diyoruz. Bu değeri biz veriyoruz.
#init='k-means++': Başlangıç merkezlerini akıllıca seç. Daha doğru sonuç verir.
#.fit(X): Modeli veriye göre eğit. Yani kümeleri oluştur.

# Küme merkezlerini yazdırıyoruz
print(kmeans.cluster_centers_)

# En uygun küme sayısını bulmak için Elbow yöntemi kullanıyoruz
sonuclar = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=123)
    kmeans.fit(X)
    sonuclar.append(kmeans.inertia_)  # inertia: toplam hata

#Bu döngü 1’den 10’a kadar farklı küme sayılarıyla deneme yapar.
#Her seferinde model eğitilir ve inertia_ değeri alınır.
#inertia_: Veriler ile küme merkezleri arasındaki toplam mesafe.
#Ne kadar düşükse, o kadar iyi gruplanmış demektir.

# K değerine karşılık gelen inertia değerlerini çiziyoruz
plt.plot(range(1, 11), sonuclar)
plt.xlabel('Küme Sayısı')
plt.ylabel('Toplam Hata (Inertia)')
plt.title('Elbow Yöntemi ile En Uygun K Değeri')
plt.show()

#Kodumuzun çıktısı
#[[109905.55555556   7325.69444444]
#[ 63915.27777778   6140.625     ]
#[ 23539.13043478   5272.01086957]]

#Peki kod ne anlama gelir.

#Küme No	Ortalama Gelir (TL)	Ortalama Yaş
#1	        109.905 TL	        73 yaş civarı
#2	        63.915 TL	        61 yaş civarı
#3	        23.539 TL	        52 yaş civarı

kmeans = KMeans(n_clusters=4, init='k-means++', random_state=123)
Y_tahmin=kmeans.fit_predict(X)

plt.scatter(X[Y_tahmin==0,0],X[Y_tahmin==0,1],s=100,c='red')
plt.scatter(X[Y_tahmin==1,0],X[Y_tahmin==1,1],s=100,c='blue')
plt.scatter(X[Y_tahmin==2,0],X[Y_tahmin==2,1],s=100,c='green')
plt.scatter(X[Y_tahmin==3,0],X[Y_tahmin==3,1],s=100,c='yellow')
plt.title('K-MEANS')
plt.show()

###############################################################################

#HİYERARŞİK KÜMELEME(HİERARCHİAL CLUSTERİNG)

#Hiyerarşik Kümeleme, veriler arasında ağaç yapısı kurarak kümeleme yapan bir algoritmadır.
#Kümeleme süreci boyunca, verilerin birbirine olan benzerlikleri göz önünde bulundurularak küçük kümeler büyük kümelere dönüştürülür ya da tersi yapılır.

#Bu kümeleme algoritmasında bilmemiz gereken kavramlar;

#Yöntem	          Tanım
#Agglomerative	: En çok kullanılan yöntemdir. Her veri tek başına bir küme olarak başlar. En benzer iki küme birleştirilerek devam eder.
#Divisive	    : Tersidir. Tüm veriler tek bir büyük küme olarak başlar. En uzak olanlar birbirinden ayrılarak küçük kümelere bölünür.


#ALGORİTMA ADIMLARI
#Her veri tek bir küme ile başlar
#En yakın ikişer komşuyu alıp ikişerli küme oluşturulur.
#En yakın iki kümeyi alıp yeni bir küme oluşturulur.
#Bir önceki adım ,tek bir küme olana kadar devam eder.

#🌳 Dendrogram Nedir?
#Dendrogram, verileri birbirine benzerliklerine göre gruplandırma sürecini gösteren bir ağaç diyagramıdır.
#Hiyerarşik Kümeleme algoritmalarında kullanılır.
#Kaç tane küme (grup) olması gerektiğine görerek karar vermeni sağlar.
 

#(Gerekli kütüphaneleri içe aktarıyoruz.) 
from sklearn.cluster import AgglomerativeClustering

ac=AgglomerativeClustering(n_clusters=4,affinity='euclidean',linkage='ward')
Y_tahmin=ac.fit_predict(X)
print(Y_tahmin)

#- n_clusters=4 → Veri 4 farklı küme oluşturacak şekilde bölünecek.
#- affinity='euclidean' → Kümeleme işlemi Öklidyen mesafeye dayalı olarak yapılacak.
#- linkage='ward' → Kümeleme sırasında, Ward yöntemi kullanılacak (bu yöntem, toplam varyansı en aza indirmek için en uygun kümelemeyi seçer).
#- fit_predict(X) → X veri seti üzerinde kümeleme modeli çalıştırılır ve hangi veri noktasının hangi kümeye ait olduğu Y_tahmin değişkeninde tutulur.
# Burada, her veri noktasına bir küme atanıyor ve sonuç Y_tahmin dizisinde tutuluyor.



#Bu bölüm hangi veri noktalarının hangi kümede olduğunun görselleştirmek için kullanılır.
plt.scatter(X[Y_tahmin==0,0],X[Y_tahmin==0,1],s=100,c='red')
plt.scatter(X[Y_tahmin==1,0],X[Y_tahmin==1,1],s=100,c='blue')
plt.scatter(X[Y_tahmin==2,0],X[Y_tahmin==2,1],s=100,c='green')
plt.scatter(X[Y_tahmin==3,0],X[Y_tahmin==3,1],s=100,c='yellow')
plt.title('Agglomerative Clustering')
plt.show()
#Buradaki s noktaların büyüklüğünü berlirler.

#Dendrogram grafiği oluşturma aşaması.
import scipy.cluster.hierarchy as sch

dendrogram=sch.dendrogram(sch.linkage(X,method='ward'))
plt.title('Dendrogram Grafiği')
plt.show()









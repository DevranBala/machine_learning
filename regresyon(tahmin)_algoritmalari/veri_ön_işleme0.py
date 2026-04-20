#Veri Yükleme Nasıl Yapılır

import numpy as np # Matematiksel veriler için kullanılır.
import pandas as pd #Veriler üzerinde işlem yapmak için kullanılır.

veriler = pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\veriler.csv.txt") #Burada amacımız veri setini pandası kullanarak spyderda açmak.


print(veriler)


#################################################            


#Eksik Veriler

eksik_veriler=pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\eksikveriler.csv.txt")

print(eksik_veriler)

#Eksik Değerleri Tespit Edip Yerini Doldurma(ortalamayı eksik veriye ekledik)
from sklearn.impute  import SimpleImputer 
#Eksik verileri doldurmak için kullanılan bir kütüphanedir.
#Makine öğrenmelerinde bazen boş(null) değerler olabilir.
#Makine öğrenmesi algoritmaları işte bu boşluklarla çalışamaz.
#Bizimde görevimiz bu boşlukalrı doldurmak olacaktır.

imputer=SimpleImputer(missing_values=np.nan,strategy='mean') #Bu satırda imputer adında bir SimpleImputer nesnesi oluşturulur. Burada missing_values parametresi eksik değerlerin np.nan (not a number) olduğunu belirtir.

Yas=eksik_veriler.iloc[:,1:4].values # Burada 1 ile 4. sütunlar arasındaki veriler seçilir.

print(Yas)

imputer=imputer.fit(Yas[:,1:4])
Yas[:,1:4]=imputer.transform(Yas[:,1:4])
print(Yas)

#Burada fit() fonksiyonu verinin ortalamsını bulur , transform() ise bu öğrenilen değeri boşluklara basar.



#################################################


#Kategorik Verileri Sayısal Verilere Çevirme
import numpy as np
import pandas as pd
veriler=pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\veriler.csv.txt")

ulke=veriler.iloc[:,0:1].values
print(ulke)
#Verileri İşleyeceğimiz Kütüphaneleri Eklemek
from sklearn import preprocessing

#Kategorik İfadeleri Sayıya Çevirme
le=preprocessing.LabelEncoder()  #(Biz preprocessing metodu ile gerekli işlem dönüşümleri ve hazırlıkları yaparız. )
ulke[:,0]=le.fit_transform(veriler.iloc[:,0]) #(Veri kümesi üzerinde hesaplamalar yapıp ardından bu hesaplamaları kullanarak veri kümesini dönüştürür.)

#Sayılara Çevrilen Kategorik İfadeleri 0-1 Formatında Sütunlara Çevirme
ohe=preprocessing.OneHotEncoder()
ulke=ohe.fit_transform(ulke).toarray()
print(ulke)


################################################


#DataFreme İle Verileri İndex ve Kolonlar Halinde Gösterme

sonuc=pd.DataFrame(data=ulke,index=range(22),columns=['fr','tr','us'])
print(sonuc)

sonuc2=pd.DataFrame(data=Yas, index=range(22),columns=['boy','kilo','yaş'])
print(sonuc2)

cinsiyet=veriler.iloc[:,-1].values
print(cinsiyet)

sonuc3=pd.DataFrame(data=cinsiyet,index=range(22),columns=['cinsiyet'])
print(sonuc3)

#DataFREME ile Elde Edilen Verileri Birleştirme(axis kullanarak)

s=pd.concat([sonuc,sonuc2],axis=1)
print(s)

s2=pd.concat([s,sonuc3],axis=1)
print(s2)



################################################


#Veri Kümelerinin Eğitim ve Test Olarak Bölünmesi(Bu sayede gerçeğe yakın tahminler oluşturup veriler üzerinde kullanabiliyoruz.)

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(s,sonuc3,test_size=0.33 ,random_state=0)


################################################

#Verilerin  Ölçeklendirİlmesi

#Ölçeklendirme veri setindeki farklı birimlere ve aralıklara sahip sayısal sütunları, bilgisayarın hepsini aynı "terazide" tartabileceği ortak bir standart aralığa getirme işlemidir.

from sklearn.preprocessing import StandardScaler

sc=StandardScaler() 
#(Verileri standart normal dağılıma (ortalama 0, standart sapma 1) ölçeklendirmek için kullanılır.)

X_train=sc.fit_transform(x_train)
X_test=sc.fit_transform(x_test)

print(x_train)

###############################################


#Kategorik Verileri Sayısal Verilere Çevirme
#Aynı İşlemi Diğer Faktörler İçinde Yapmalıyız.

cinsiyet=veriler.iloc[:,-1:].values

print(cinsiyet)

from sklearn import preprocessing

le=preprocessing.LabelEncoder()
cinsiyet[:,-1]=le.fit_transform(veriler.iloc[:,-1])

print(cinsiyet)

ohe=preprocessing.OneHotEncoder()
c=ohe.fit_transform(cinsiyet).toarray()

print(c)

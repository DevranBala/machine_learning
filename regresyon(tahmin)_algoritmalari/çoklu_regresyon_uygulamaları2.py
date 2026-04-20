#Veri Yükleme Nasıl Yapılır
#Önceki Eğitimlerde Gördüğümüz Konulara Ekstra Bilgiller Ekliyoruz 


import numpy as np # Matematiksel veriler için kullanılır.
import pandas as pd #Veriler üzerinde işlem yapmak için kullanılır.

veriler = pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\veriler.csv.txt")


print(veriler)


#################################################            


#Eksik Veriler

eksik_veriler=pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\eksikveriler.csv.txt")

print(eksik_veriler)

#Eksik Değerleri Tespit Edip Yerini Doldurma(ortalamayı eksik veriye ekledik)
from sklearn.impute  import SimpleImputer #Eksik verileri doldurmak için kullanılan bir kütüphanedir.

imputer=SimpleImputer(missing_values=np.nan,strategy='mean') #Bu satırda imputer adında bir SimpleImputer nesnesi oluşturulur. Burada missing_values parametresi eksik değerlerin np.nan (not a number) olduğunu belirtir.

Yas=eksik_veriler.iloc[:,1:4].values # Burada 1 ile 4. sütunlar arasındaki veriler seçilir.

print(Yas)

imputer=imputer.fit(Yas[:,1:4])
Yas[:,1:4]=imputer.transform(Yas[:,1:4])
print(Yas)


#################################################


ulke=veriler.iloc[:,0:1].values #veriler.iloc[:,0:1]: iloc kullanılarak DataFrame'deki satır ve sütunların indeksi ile seçim yapılır.(.values) ise  seçilen sütunun değerlerini bir NumPy array olarak döndürür.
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




#Aynı İşlemi Başka Bir Faktör İçinde Yapıyoruz.

cinsiyet=veriler.iloc[:,-1:].values

print(cinsiyet)

from sklearn import preprocessing

le=preprocessing.LabelEncoder()
cinsiyet[:,-1]=le.fit_transform(veriler.iloc[:,-1])

print(cinsiyet)

ohe=preprocessing.OneHotEncoder()
c=ohe.fit_transform(cinsiyet).toarray()

print(c)

################################################


#DataFreme İle Verileri İndex ve Kolonlar Halinde Gösterme

sonuc=pd.DataFrame(data=ulke,index=range(22),columns=['fr','tr','us'])
print(sonuc)

sonuc2=pd.DataFrame(data=Yas, index=range(22),columns=['boy','kilo','yaş'])
print(sonuc2)

cinsiyet=veriler.iloc[:,-1].values
print(cinsiyet)

sonuc3=pd.DataFrame(data=c[:,:1],index=range(22),columns=['cinsiyet'])
print(sonuc3) # Elimizde 2 tane kolon var cinsiyetle karışıklık olmasın diye c datasının ilk sütununu aldık burada. 
#Sağ taraftaki sonuc3 kolonuna baktığımız zaman tek bir sütunu aldı.



#DataFREME ile Elde Edilen Verileri Birleştirme(axis kullanarak)

s=pd.concat([sonuc,sonuc2],axis=1)
print(s)

s2=pd.concat([s,sonuc3],axis=1)
print(s2) #s2 ye baktığımızda cinsiyet kolonunu da numeric bir şekilde eklendiğini gördük.

################################################


#Veri Kümelerinin Eğitim ve Test Olarak Bölünmesi(Bu sayede gerçeğe yakın tahminler oluşturup veriler üzerinde kullanabiliyoruz.)

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(s,sonuc3,test_size=0.33 ,random_state=0)


################################################



from sklearn.linear_model import LinearRegression

regressor=LinearRegression()
regressor.fit(x_train,y_train)


y_pred=regressor.predict(x_test)


boy=s2.iloc[:,3:4].values
print(boy)


sol=s2.iloc[:,:3] #Burada numeric yaptığımız veriyi sağ ve sol diye ikiye ayırdık.(Boy ortanca terim onun sağı ve solu(s2 tablosuna bak.))
sag=s2.iloc[:,4:]

#Şimdi sağ ve soldaki verileri birileştirip bir eğitim verisi oluşturmamız gerekiyor.

veri= pd.concat([sol,sag],axis=1) # Burada birleştireceğimi verileri []  içine almazsak kod  hata verir. Çünkü concat() tek bir argüman alır.


#Bağımsız Değişkenlere Göre Bağımlı Değişken Olan Boy'a Göre Veriyi İkiye Böl.
x_train,x_test,y_train,y_test=train_test_split(veri,boy,test_size=0.33 ,random_state=0)



r2=LinearRegression()
r2.fit(x_train,y_train)


y_pred=r2.predict(x_test)

# Aslında Burada Yaptığımız İşlem Ülke Yaş vs. Kolonlarına Bakarak Boy Tahmininde Bulunan Kod Dizisi Yazmak

#########################################################

#backward eliminationa başladığımız yer

import statsmodels.api as sm

#Amacımız bir dizi oluşturup bütün değişkenleri bunun içine koymak
#Ve sonrasında değişkenleri eleyerek gideceğiz.
#Bu sayede hangi değişkenin  sistemi daha fazla bozuyorsa(p-value yüksekse) onu sistemden çıkartmalıyız.

X=np.append(arr = np.ones((22,1)).astype(int), values=veri , axis=1)
#Aslında bu yöntemle belirli değişkenlerin(future selection ) sisteme etkisini analiz etmektir.
X_liste=veri.iloc[:,[0,1,2,3,4,5]].values
X_liste=np.array(X_liste, dtype=float)


model=sm.OLS(boy, X_liste).fit()

print(model.summary())

# Amacımız en yüksek p değerini sahip olanı elemek.(x5 yani 4.eleman)
# p değerimiz ne kadar küçük olursa o kadar iyi sonuçlar alacağız demektir.


X=np.append(arr = np.ones((22,1)).astype(int), values=veri , axis=1)

X_liste=veri.iloc[:,[0,1,2,3,5]].values
X_liste=np.array(X_liste, dtype=float)


model=sm.OLS(boy, X_liste).fit()

print(model.summary())

# summary() fonksiyonu, hem model performansını detaylı bir şekilde analiz etmek hem de hangi bağımsız değişkenlerin modelde kalıp hangilerinin çıkarılabileceğini belirlemek için en önemli araçlardan biridir.


##########################################################




















































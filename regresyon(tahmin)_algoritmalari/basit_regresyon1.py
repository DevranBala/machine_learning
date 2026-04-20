#Basit Regresyon İşlemi

import pandas as pd
import matplotlib.pyplot as plt #Çizim,grafik göstermek için genellikle kullanılır.
import numpy as np

#Verileri Yükleme ve Ayırma

satıs_verileri=pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\aylara_göre_satış_verileri.txt")
print(satıs_verileri)

aylar=satıs_verileri[['Aylar']]
print(aylar)

satisler=satıs_verileri[['Satislar']]
print(satisler)

satisler2=satıs_verileri.iloc[:,:1].values
print(satisler2)

#Önceki Eğitimde Öğrendiklerimizi Kullanma 

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(aylar,satisler,test_size=0.33,random_state=0)



from sklearn.preprocessing import StandardScaler

sc=StandardScaler()

X_train=sc.fit_transform(x_train)
X_test=sc.fit_transform(x_test)


Y_train=sc.fit_transform(y_train)
Y_test=sc.fit_transform(y_test)

print(x_train)
print(x_test)
print(y_train)
print(y_test)

#Model İnşası(Lineer Regression)

from sklearn.linear_model import LinearRegression

lr=LinearRegression()
lr.fit(x_train,y_train) 
# Normal şartlarda ölçeklendirme işlemi yaptığımız X_train,Y_train 'ları lr.fit in içine yazardık ama verimiz basit bir veri.
# [[0.97169884]] ve şöyle bir çıktı verecekti (en altta yaptığımız 1.ay için tahmin kısmındaki sonuç).
#O yüzden ölçeklendirilmeden önceki halini verdik burada konu anlaşılsın diye. 

tahmin=lr.predict(x_test)
#İçine y_test yazmamızın sebebi zaten sorunun cevabının bu olmasıdır. Yani bir nevi bilgisayara cevap anahtarını vermiş oluruz.
#Bizim istediğimiz bilgisayarın ezberlemesi değil ,verilere bakarak uygun tahminler yürüütmesidir.

print(tahmin)




#İndekse Göre Sıralama(Değerler karışık olduğundan dolayı böyle yapmak gerekir.)
x_train=x_train.sort_index()
y_train=y_train.sort_index()

#Veeri Görselleştirme
plt.plot(x_train,y_train)
plt.plot(x_test,lr.predict(x_test))
plt.title("Aylara Göre Satış")
plt.xlabel("Aylar")
plt.ylabel("Satışlar")
plt.show()



df=satıs_verileri.head(3)
print(df)


accuracy = lr.score(x_test, y_test)
print(f"Model Doğruluk (R^2 Katsayısı): {accuracy}") # modelin doğruluğunu hesaplama



abc=lr.predict([[1]]) #1.ay için tahmin yapma
print(abc)
#predict fonksiyonu her zaman bir liste veya tablo (2 boyutlu dizi) bekler. 
#Sadece 1 yazarsan hata verir. [[1]] yazarak ona "tek satır ve tek sütundan oluşan bir veri paketi" sunmuş oluyorsun.


#Veri Yükleme Nasıl Yapılır
# Veri işleme dersindeki bazı örnek kodları burada da kullanacağız.

import numpy as np # Matematiksel veriler için kullanılır.
import pandas as pd #Veriler üzerinde işlem yapmak için kullanılır.
import matplotlib.pyplot as plt

veriler = pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\maas_verisi.csv.txt")


print(veriler)

# Veriyi iki gruba ayırdık.
x=veriler.iloc[:,1:2]  # Eğitim Seviyeleri (bağımsız değişken görevi alır.)
y=veriler.iloc[:,2:]   # Maaşlar(bağımlı değişken görevi alır.)

# Numpy dizi(array) oluşturma
X=x.values
Y=y.values
# DataFreme 'i Numpy dizisine dönüştürürler.


#Lineer Regresyon
#Duğrusal Model Oluşturma
from sklearn.linear_model import LinearRegression

lin_reg=LinearRegression() # Burada bir obje oluşturuyoruz.
lin_reg.fit(X,Y) #Model veriye(x ve y 'ye göre) göre eğitilir.


plt.scatter(x.values,y.values, color='red') # Verideki gerçek noktaları gösterir.
plt.plot(x,lin_reg.predict(x.values), color= 'blue') #Modelin tahminlerini gösterir (Eğitim seviyesine göre tahmin edilen maaşlar).
plt.show()

#Polinomal Regresyon
#Doğrusal Olmayan (nonlinear model) oluşturma
#2.Dereceden Polinom

from sklearn.preprocessing import PolynomialFeatures

pol_reg=PolynomialFeatures(degree=2) #2. dereceden poinom terimleri oluşturur.                       
x_poly=pol_reg.fit_transform(X) #Burada X'i polinom formuna dönüştürüyoruz. 

print(x_poly)

lin_reg2=LinearRegression()
lin_reg2.fit(x_poly, y)
plt.scatter(X,Y,color='red')
plt.plot(X,lin_reg2.predict(pol_reg.fit_transform(X)),color='blue')
plt.show()



from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree = 4) #4. dereceden polinom terimleri oluşturur.                       
x_poly = poly_reg.fit_transform(X) #Burada X'i polinom formuna dönüştürüyoruz. 

print(x_poly)

lin_reg2 = LinearRegression()
lin_reg2.fit(x_poly,y)
plt.scatter(X,Y,color = 'red')
plt.plot(X,lin_reg2.predict(poly_reg.fit_transform(X)), color = 'blue')
plt.show()

#Tahminler

print(lin_reg.predict([[11]])) # Lineer regresyon modeline göre 11 yıl eğitim alan bir kişinin maaşını tahmin eder.
print(lin_reg.predict([[6.6]]))

print(lin_reg2.predict(pol_reg.fit_transform([[11]]))) #Polinom regresyonuna göre 11 yıl eğitim alan birinin aldığı maaşı tahmin etme.
print(lin_reg2.predict(pol_reg.fit_transform([[6.6]])))

#Son olarak yukarıda yaptığımız işlemlerle eğer maaşlar gerçekten doğrusal bir şekilde artıyorsa lineer model daha iyidir.
#Ama eğer maaşlar karmaşık bir eğriye sahipse polinomm model daha iyi sonuç verecektir.çünkü daha gerçekçi tahminler yapar.

###################################################################################################################################################


#Destek Vektör İle Tahmin (Support Vector Regression(SVR))
#Destek Vektör Regresyonu verileri içine alabilecek ve minimum marjin değerine sahip olucak bir örnek olarak karşımıza çıkacaktır. 
#SVR kullanmamızın sebebi aslında verilerin doğrusal olmayan bir ilişki gösterdiği durumlarda daha doğru tahminler yapmak için.


#Veri ön işleme şablonundan aldığımız veri ölçeklendirme kodu.

from sklearn.preprocessing import StandardScaler

sc1=StandardScaler() #(Verileri standart normal dağılıma (ortalama 0, standart sapma 1) ölçeklendirmek için kullanılır.)
x_olcekli=sc1.fit_transform(X) #X (eğitim seviyesi) değerlerini ölçekler ve yeni bir dizi döndürür.(x_olcekli)
sc2=StandardScaler()
y_olcekli=np.ravel(sc2.fit_transform(Y.reshape(-1,1))) #Y (maaş) değerlerini ölçekler ve yeni bir dizi döndürür.(y_olcekli)


from sklearn.svm import SVR

svr_reg=SVR(kernel='rbf') # RBF çekirdeği ile SVR modelini oluşturur.
svr_reg.fit(x_olcekli,y_olcekli) # Modeli eğitim verileri ile eğitir.

plt.scatter(x_olcekli,y_olcekli,color='red')
plt.plot(x_olcekli,svr_reg.predict(x_olcekli),color='blue')

print(svr_reg.predict([[11]]))
print(svr_reg.predict([[6.6]]))





####################################################################################################################################################



















